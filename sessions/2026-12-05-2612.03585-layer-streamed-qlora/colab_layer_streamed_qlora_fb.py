#!/usr/bin/env python3
"""Layer-Streamed QLoRA vs Standard QLoRA — arXiv 2612.03585.

Paper claims (12 configs, Phi-3/Qwen3/Qwen3.5 0.6B-32B, Dolly-15k):
streaming layers CPU<->GPU (only a subset resident) vs standard QLoRA —
benchmark scores closely matched (largest gaps 0.0099 GSM8K, 0.0026 MMLU,
no consistent direction), final eval-loss relative differences < 0.003,
logits/checkpoints not numerically identical, peak GPU memory lower in
EVERY configuration, training 1.05x-4.99x longer on the same GPU.

Test (bounded scale, shrink the EXPERIMENT never the model):
Qwen3.5-9B NF4 QLoRA r=16/a=32 (proven T4 stack 2026-12-01/04;
fallback Qwen3-8B), two arms in ONE session, identical LoRA init seed,
identical data order, identical optimizer/LR/steps:
  A standard : whole model resident on GPU (device_map="cuda").
  B streamed : embed + first K decoder layers + norm/lm_head resident;
               remaining decoder layers CPU-resident via accelerate
               offload hooks (moved to GPU for their forward/backward,
               evicted after) — the paper's layer-streaming pattern.
Data: deterministic synthetic instruction SFT (arithmetic + format tasks,
generated in-driver, no download), seq<=96, batch 4, 40 steps/arm.
Measured per arm: pre/post held-out eval loss, greedy exact-match (20),
peak VRAM (reset_peak_memory_stats per arm), train wall time + s/step,
last-token logits on 8 fixed prompts (cross-arm cosine / max-abs diff).

Verdict criteria (pre-registered in driver):
  SUPPORTED if streamed peak VRAM < standard AND post-train eval-loss
  relative diff <= 0.01 (paper: <0.003 at full scale; bounded run allows
  0.01) AND exact-match gap <= 0.10. Time ratio reported vs paper range.

Stack: transformers==5.20.2, peft==0.22.0, bitsandbytes, accelerate;
`pip uninstall -y torchao` after installs (Colab ships torchao 0.10).
Writes /content/stream_metrics.csv, /content/stream_results.json,
/content/stream_progress.json incrementally. Prints TRAIN_DONE last.
"""

import csv
import json
import math
import os
import random
import subprocess
import sys
import time

START = time.time()
METRICS_CSV = "/content/stream_metrics.csv"
RESULTS_JSON = "/content/stream_results.json"
PROGRESS_JSON = "/content/stream_progress.json"

SEED = 20261205
STEPS = 40
BATCH = 4
LR = 1e-4
LORA_R = 16
LORA_ALPHA = 32
MAX_LEN = 96
RESIDENT_LAYERS = 8        # streamed arm: first K decoder layers on GPU
EVAL_N = 64
GEN_N = 20
LOGIT_N = 8
ARM_BUDGET_S = 50 * 60

HEADER = ["kind", "arm", "model", "step", "loss", "eval_loss", "exact_match",
          "peak_vram_gb", "step_time_s", "wall_s", "notes"]


def log(msg):
    print(f"[{time.time()-START:7.1f}s] {msg}", flush=True)


def append_metric(row):
    new = not os.path.exists(METRICS_CSV)
    with open(METRICS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in HEADER})


def write_progress(obj):
    with open(PROGRESS_JSON, "w") as f:
        json.dump(obj, f, indent=1, default=str)


# ------------------------------------------------------------- synthetic data
def gen_examples(rng, n):
    """Deterministic instruction examples: arithmetic + format tasks."""
    out = []
    names = ["Ana", "Ben", "Cora", "Dan", "Eli", "Fay", "Gil", "Hana"]
    items = ["apples", "books", "coins", "pens", "cards", "seeds"]
    for _ in range(n):
        kind = rng.randrange(4)
        if kind == 0:
            a, b, c = rng.randrange(12, 400), rng.randrange(12, 400), rng.randrange(3, 40)
            q = f"What is ({a} + {b}) * {c}?"
            a_txt = f"{a} + {b} = {a+b}. {a+b} * {c} = {(a+b)*c}."
        elif kind == 1:
            a, b, c = rng.randrange(12, 90), rng.randrange(12, 60), rng.randrange(12, 400)
            q = f"What is {a} * {b} + {c}?"
            a_txt = f"{a} * {b} = {a*b}. {a*b} + {c} = {a*b+c}."
        elif kind == 2:
            name, item = rng.choice(names), rng.choice(items)
            a, b = rng.randrange(5, 90), rng.randrange(2, 40)
            c = rng.randrange(2, 30)
            q = (f"{name} has {a} {item}, buys {b} more, then gives away {c}. "
                 f"How many {item} does {name} have now?")
            a_txt = f"{a} + {b} = {a+b}. {a+b} - {c} = {a+b-c}. {name} has {a+b-c} {item}."
        else:
            a, b, c = rng.randrange(50, 500), rng.randrange(10, 49), rng.randrange(3, 30)
            q = f"What is ({a} - {b}) * {c}?"
            a_txt = f"{a} - {b} = {a-b}. {a-b} * {c} = {(a-b)*c}."
        out.append((f"Q: {q}\nA:", f" {a_txt}"))
    return out


def main():
    log("installing deps...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "peft==0.22.0",
                    "bitsandbytes", "accelerate", "hf_transfer"],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
                   check=False)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    assert torch.cuda.is_available(), "no CUDA"
    log(f"GPU {torch.cuda.get_device_name(0)} "
        f"{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GB")

    rng = random.Random(SEED)
    train_ex = gen_examples(rng, STEPS * BATCH)
    eval_ex = gen_examples(rng, EVAL_N)
    gen_ex = gen_examples(rng, GEN_N)
    logit_ex = gen_examples(rng, LOGIT_N)
    batches = [train_ex[i*BATCH:(i+1)*BATCH] for i in range(STEPS)]

    # FALLBACK attempt (2026-12-05): first attempt BLOCKED on Qwen3.5-9B
    # streamed load (bnb 4bit CPU-dispatch refusal). Automatic fallback
    # rule: different model (Qwen3-8B) + fix (fp32 CPU offload flag).
    TIERS = [
        {"name": "qwen3-8b", "id": "Qwen/Qwen3-8B",
         "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                     "up_proj", "down_proj"]},
    ]

    def encode(tok, examples):
        rows = []
        for prompt, answer in examples:
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            ids = (p_ids + a_ids)[:MAX_LEN]
            labels = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]
            rows.append((ids, labels))
        return rows

    def collate(rows, pad_id):
        maxlen = max(len(r[0]) for r in rows)
        input_ids, labels, attn = [], [], []
        for ids, lab in rows:
            pad = maxlen - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            labels.append(lab + [-100] * pad)
            attn.append([1] * len(ids) + [0] * pad)
        return (torch.tensor(input_ids), torch.tensor(labels),
                torch.tensor(attn))

    def eval_loss(model, tok):
        model.eval()
        rows = encode(tok, eval_ex)
        total, count = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(rows), BATCH):
                ids, lab, attn = collate(rows[i:i+BATCH], tok.pad_token_id)
                out = model(input_ids=ids.to("cuda"), labels=lab.to("cuda"),
                            attention_mask=attn.to("cuda"))
                n_tok = int((lab != -100).sum())
                total += float(out.loss) * n_tok
                count += n_tok
        return total / max(count, 1)

    def greedy_exact(model, tok):
        model.eval()
        old = model.config.use_cache
        model.config.use_cache = True
        correct = 0
        try:
            with torch.no_grad():
                for prompt, answer in gen_ex:
                    enc = tok(prompt, return_tensors="pt").to("cuda")
                    gen = model.generate(**enc, max_new_tokens=24,
                                         do_sample=False,
                                         pad_token_id=tok.pad_token_id)
                    text = tok.decode(gen[0][enc["input_ids"].shape[1]:],
                                      skip_special_tokens=True)
                    first = text.strip().split("\n")[0].strip()
                    if first.rstrip(".") == answer.strip().rstrip("."):
                        correct += 1
        finally:
            model.config.use_cache = old
        return correct / len(gen_ex)

    def last_logits(model, tok):
        model.eval()
        vecs = []
        with torch.no_grad():
            for prompt, _ in logit_ex:
                enc = tok(prompt, return_tensors="pt").to("cuda")
                out = model(**enc)
                vecs.append(out.logits[0, -1].float().cpu())
        return torch.stack(vecs)

    def find_layer_prefix(model):
        """Longest ModuleList of decoder layers -> (prefix, count)."""
        best = (None, 0)
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.ModuleList) and len(mod) > best[1]:
                best = (name, len(mod))
        return best

    def load_arm(tier, arm, layer_prefix=None, n_layers=None):
        tok = AutoTokenizer.from_pretrained(tier["id"])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16,
                                 llm_int8_enable_fp32_cpu_offload=(arm == "streamed"))
        if arm == "standard":
            model = AutoModelForCausalLM.from_pretrained(
                tier["id"], quantization_config=bnb, device_map="cuda",
                torch_dtype=torch.bfloat16)
        else:
            # streamed: everything GPU except decoder layers >= K on CPU.
            # Build device_map from the standard arm's discovered prefix;
            # top-level modules enumerated from config-known names via a
            # meta load is fragile, so use "" root default + layer overrides:
            # accelerate accepts {"": "cuda", "<prefix>.i": "cpu", ...} only
            # if every submodule is covered by prefix matching.
            device_map = {"": "cuda"}
            for i in range(RESIDENT_LAYERS, n_layers):
                device_map[f"{layer_prefix}.{i}"] = "cpu"
            log(f"streamed device_map: root cuda, {layer_prefix}."
                f"{RESIDENT_LAYERS}..{n_layers-1} cpu")
            model = AutoModelForCausalLM.from_pretrained(
                tier["id"], quantization_config=bnb, device_map=device_map,
                torch_dtype=torch.bfloat16)
        for p in model.parameters():
            p.requires_grad_(False)
        model.config.use_cache = False
        return model, tok

    def run_arm(tier, arm, layer_prefix=None, n_layers=None):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_load = time.time()
        model, tok = load_arm(tier, arm, layer_prefix, n_layers)
        prefix, count = find_layer_prefix(model)
        log(f"[{arm}] loaded {tier['id']}: layers {prefix} x{count}, "
            f"VRAM alloc {torch.cuda.memory_allocated()/2**30:.2f} GB, "
            f"load {time.time()-t_load:.0f}s")
        res = {"arm": arm, "model": tier["id"], "layer_prefix": prefix,
               "n_layers": count,
               "vram_after_load_gb": round(torch.cuda.memory_allocated()/2**30, 3)}

        # identical LoRA init across arms
        torch.manual_seed(SEED)
        random.seed(SEED)
        lora_cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA,
                              lora_dropout=0.0,
                              target_modules=tier["targets"],
                              task_type="CAUSAL_LM")
        model = get_peft_model(model, lora_cfg)
        model.enable_input_require_grads()
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception as e:
            log(f"[{arm}] grad ckpt failed: {e}")
        trainable = [p for p in model.parameters() if p.requires_grad]
        res["trainable_params"] = sum(p.numel() for p in trainable)
        log(f"[{arm}] trainable {res['trainable_params']/1e6:.1f}M")

        res["eval_loss_pre"] = eval_loss(model, tok)
        res["exact_pre"] = greedy_exact(model, tok)
        log(f"[{arm}] pre eval_loss {res['eval_loss_pre']:.4f} "
            f"exact {res['exact_pre']:.3f}")
        append_metric({"kind": "pre", "arm": arm, "model": tier["id"],
                       "eval_loss": round(res["eval_loss_pre"], 4),
                       "exact_match": res["exact_pre"]})

        opt = torch.optim.AdamW(trainable, lr=LR)
        rows_all = [encode(tok, b) for b in batches]
        model.train()
        losses, step_times = [], []
        t0 = time.time()
        for step, rows in enumerate(rows_all):
            ts = time.time()
            ids, lab, attn = collate(rows, tok.pad_token_id)
            out = model(input_ids=ids.to("cuda"), labels=lab.to("cuda"),
                        attention_mask=attn.to("cuda"))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = time.time() - ts
            losses.append(float(out.loss))
            step_times.append(dt)
            append_metric({"kind": "step", "arm": arm, "model": tier["id"],
                           "step": step + 1, "loss": round(losses[-1], 4),
                           "step_time_s": round(dt, 2)})
            if (step + 1) % 10 == 0 or step == 0:
                log(f"[{arm}] step {step+1}/{STEPS} loss {losses[-1]:.4f} "
                    f"{dt:.1f}s/step peak "
                    f"{torch.cuda.max_memory_allocated()/2**30:.2f} GB")
            if time.time() - t0 > ARM_BUDGET_S:
                res["stopped_early"] = f"arm budget {ARM_BUDGET_S}s at step {step+1}"
                log(f"[{arm}] {res['stopped_early']}")
                break
        res["train_wall_s"] = round(time.time() - t0, 1)
        res["steps_done"] = len(losses)
        res["loss_first5"] = round(sum(losses[:5]) / max(len(losses[:5]), 1), 4)
        res["loss_last5"] = round(sum(losses[-5:]) / max(len(losses[-5:]), 1), 4)
        res["mean_step_s"] = round(sum(step_times) / max(len(step_times), 1), 2)
        res["median_step_s"] = round(sorted(step_times)[len(step_times)//2], 2) if step_times else None

        res["eval_loss_post"] = eval_loss(model, tok)
        res["exact_post"] = greedy_exact(model, tok)
        logits = last_logits(model, tok)
        res["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        log(f"[{arm}] post eval_loss {res['eval_loss_post']:.4f} "
            f"exact {res['exact_post']:.3f} peak {res['peak_vram_gb']} GB "
            f"train {res['train_wall_s']}s")
        append_metric({"kind": "post", "arm": arm, "model": tier["id"],
                       "eval_loss": round(res["eval_loss_post"], 4),
                       "exact_match": res["exact_post"],
                       "peak_vram_gb": res["peak_vram_gb"],
                       "wall_s": res["train_wall_s"]})
        del model, opt
        torch.cuda.empty_cache()
        return res, logits, prefix, count

    results = {"seed": SEED, "steps": STEPS, "batch": BATCH, "lr": LR,
               "resident_layers": RESIDENT_LAYERS, "arms": {}}
    write_progress({"stage": "start", "results": results})

    tier = TIERS[0]
    try:
        std, std_logits, prefix, n_layers = run_arm(tier, "standard")
    except Exception as e:
        log(f"standard arm on {tier['id']} FAILED: {type(e).__name__}: {e}")
        results["standard_error"] = f"{type(e).__name__}: {e}"
        raise
    results["arms"]["standard"] = std
    results["model_used"] = tier["id"]
    write_progress({"stage": "standard_done", "results": results})

    try:
        streamed, str_logits, _, _ = run_arm(tier, "streamed", prefix, n_layers)
        results["arms"]["streamed"] = streamed
        cos = torch.nn.functional.cosine_similarity(
            std_logits.flatten(), str_logits.flatten(), dim=0).item()
        results["logit_cosine"] = round(cos, 6)
        results["logit_max_abs_diff"] = round(
            float((std_logits - str_logits).abs().max()), 4)
        results["logit_mean_abs_diff"] = round(
            float((std_logits - str_logits).abs().mean()), 6)
    except Exception as e:
        log(f"streamed arm FAILED: {type(e).__name__}: {e}")
        import traceback; traceback.print_exc()
        results["streamed_error"] = f"{type(e).__name__}: {e}"
    write_progress({"stage": "arms_done", "results": results})

    # ---------------------------------------------------------- verdict
    if "streamed" in results["arms"]:
        s, t = results["arms"]["standard"], results["arms"]["streamed"]
        rel = abs(t["eval_loss_post"] - s["eval_loss_post"]) / max(s["eval_loss_post"], 1e-9)
        results["eval_loss_rel_diff"] = round(rel, 6)
        results["peak_vram_delta_gb"] = round(t["peak_vram_gb"] - s["peak_vram_gb"], 3)
        results["time_ratio"] = round(t["train_wall_s"] / max(s["train_wall_s"], 1e-9), 3)
        results["exact_gap"] = round(abs(t["exact_post"] - s["exact_post"]), 4)
        checks = {
            "peak_vram_lower": t["peak_vram_gb"] < s["peak_vram_gb"],
            "eval_loss_rel_diff_le_0.01": rel <= 0.01,
            "exact_gap_le_0.10": results["exact_gap"] <= 0.10,
            "both_learned": (s["eval_loss_post"] < s["eval_loss_pre"]
                             and t["eval_loss_post"] < t["eval_loss_pre"]),
        }
        results["checks"] = checks
        results["verdict"] = ("SUPPORTED" if all(checks.values())
                              else "PARTIAL" if checks["peak_vram_lower"]
                              else "NEGATIVE")
    else:
        results["verdict"] = "BLOCKED"
    results["total_wall_s"] = round(time.time() - START, 1)
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=1)
    log(f"VERDICT {results['verdict']} {json.dumps(results.get('checks', {}))}")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
