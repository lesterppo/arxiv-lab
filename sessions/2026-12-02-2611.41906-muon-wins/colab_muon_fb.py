#!/usr/bin/env python3
"""When and Why Muon Wins — arXiv 2611.41906 (training track, 2026-12-02).

FALLBACK DRIVER (attempt 2 of 2): the first driver (colab_muon.py, Qwen3.5-9B)
DIED with a hard CUDA OOM in the B-adamw arm backward (step 5/24; 1.43 GiB
logits allocation, 1.21 GiB free) after the allocator had warned repeatedly.
Per the standing automatic-fallback rule this run switches to the next
smaller proven model (Qwen3-8B) PLUS the experiment-shrink fixes for the
failure cause: batch 4->2, seq 512->256 (logits tensor 1.3 GiB -> 0.31 GiB),
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, and empty_cache between
phases. Arm A (synthetic) is NOT re-run — it completed in attempt 1 and its
numbers live in muon_metrics.csv; this driver runs Arm B only on Qwen3-8B
with the same data seeds, so the two attempts combine into one session.

Core claim tested: matrix-sign optimizers (Muon) show a strict complexity
separation from SGD/SGDM once optimization aligns with matrix structure
(operator-norm smoothness, nuclear-norm stationarity, PSD-bounded noise
covariance Sigma^2). Muon has matching upper/lower bounds with NO dimension
factors, while SGD/SGDM incur an order-m slowdown in the deterministic term
and order-m*chi(Sigma) in the stochastic term, where m is the smaller matrix
dimension and chi(Sigma) = m*||Sigma||_F^2 / ||Sigma||_*^2 in [1, m] measures
spectral concentration of gradient noise. So Muon beats SGD/SGDM by Theta(m)
under isotropic noise up to Theta(m^2) under spectrally concentrated noise.
Experiments in the paper: LLM layers exhibit strong spectral noise
concentration where Muon substantially accelerates pretraining; CNN layers
are nearly isotropic where the gap vanishes.

Test design (two arms, both on the same Colab T4):

Arm A (synthetic, direct test of the separation claim): minimize
f(W) = 0.5*||W - W*||_F^2, W in R^{64x128} (m=64), with stochastic gradients
g = (W - W*) + N, N = Sigma^{1/2} Z, Sigma in R^{64x64} with controlled
spectrum: isotropic (chi=1), top-4 concentrated (chi~12.1), rank-1
concentrated (chi~56.6). Compare Muon (Newton-Schulz orthogonalization,
5 steps, standard coefficients) vs SGD vs SGDM(0.9), each at its best lr
from a small grid, 2 seeds. Metrics: final loss at 1000 steps, steps to
loss < 0.5, speedup ratio (SGD final loss / Muon final loss).
Expectation from the paper: Muon ~= SGD under isotropic noise; Muon clearly
faster under concentrated noise, speedup growing with chi.

Arm B (LM arm): Qwen3.5-9B NF4 QLoRA (r=16/alpha=32, bf16) SFT on GSM8K,
Muon applied to the LoRA matrices vs an AdamW baseline, equal steps,
same data order, fresh adapter per arm (same seeded init). Plus a direct
measurement of the gradient-noise spectral concentration chi of the LM
layers from per-example gradients (K=16), to connect to the paper's
mechanism claim (LLM layers concentrated -> Muon should win).

Muon implementation note (verified numerically on the VM before launch):
the standard 5-step Newton-Schulz quintic (3.4445, -4.7750, 2.0315) does
NOT converge to exact orthogonality — singular values land in a ~[0.68,
1.13] band and oscillate there. That is the production Muon behaviour
(modded-nanogpt), and this driver uses it as-is (bf16 NS iteration), not
an exact SVD polar factor. So Arm A tests Muon-as-practiced, which is the
paper's empirical object, not the exact matrix-sign oracle of its theory.

Scale shrink (standing rule: shrink the EXPERIMENT, never the model):
24 SFT steps/arm, batch 4, seq 512, TRAIN_N=200, EVAL_N=50 greedy.
Stack (proven 2026-12-01): Qwen3.5-9B base (public, ungated; -Instruct is
gated), transformers==5.20.2, peft==0.22.0, `pip uninstall -y torchao`
right after pip installs; plain "Q:/A:" few-shot prompt (base model does
NOT follow ChatML). Fallback tier Qwen3-8B if Qwen3.5-9B fails to load/probe.

Self-contained Colab driver. Writes /content/muon_metrics.csv,
/content/muon_results.json, /content/muon_progress.json. Prints TRAIN_DONE last.
"""

import csv
import json
import math
import os
import random
import re
import subprocess
import sys
import time

START = time.time()
METRICS_CSV = "/content/muon_fb_metrics.csv"
RESULTS_JSON = "/content/muon_fb_results.json"
PROGRESS_JSON = "/content/muon_fb_progress.json"

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

SEED_DATA = 20261130      # data split seed — SAME held-out split family as 2026-11-30/12-01
SEED_TRAIN = 20261202
TRAIN_N = 200
EVAL_N = 50
SFT_STEPS = 24
PROBE_STEPS = 4
PER_DEVICE_BATCH = 2
MAX_LEN = 256
LORA_R = 16
LORA_ALPHA = 32
ARM_BUDGET_S = 45 * 60
CHI_K = 16
CHI_LAYERS = [0, 9, 18, 27]

# ---------------------------------------------------------------- pure logic (no torch)
NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def parse_number(s):
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace("$", "").replace(" ", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def extract_answer(text):
    if not text:
        return None
    boxes = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxes:
        return parse_number(boxes[-1])
    nums = NUM_RE.findall(text)
    if nums:
        return parse_number(nums[-1])
    return None


def answers_equal(pred_text, gold_text):
    p = extract_answer(pred_text)
    g = parse_number(gold_text) if gold_text is not None else None
    if p is None or g is None:
        return False
    return abs(p - g) <= 1e-6 * max(1.0, abs(g))


def gold_from_solution(solution):
    if "####" in solution:
        return solution.split("####")[-1].strip()
    return str(solution).strip()


def completion_from_solution(solution):
    """GSM8K solution -> completion text in the few-shot style: reasoning + \boxed{gold}."""
    gold = gold_from_solution(solution)
    if "####" in solution:
        reasoning = solution.split("####")[0].strip()
    else:
        reasoning = str(solution).strip()
    return reasoning + "\n\\boxed{" + gold + "}"


FEWSHOT_Q = "A baker makes 5 trays of 12 muffins each. He sells 47 muffins. How many muffins are left?"
FEWSHOT_A = "The baker makes 5 * 12 = 60 muffins. After selling 47, 60 - 47 = 13 muffins are left.\n\\boxed{13}"


def build_prompt_text(question, tok=None):
    """One few-shot example + target question as a PLAIN completion prompt (base model,
    no ChatML — ChatML scored 0/50 on 2026-11-30). `tok` accepted for signature parity."""
    return ("Solve the problem step by step. Put the final answer in \\boxed{}.\n\n"
            f"Example:\nQ: {FEWSHOT_Q}\nA: {FEWSHOT_A}\n\nQ: {question}\nA:")


def log(msg):
    print(f"[{time.time() - START:7.1f}s] {msg}", flush=True)


def write_progress(state):
    try:
        with open(PROGRESS_JSON, "w") as f:
            json.dump(state, f, indent=2, default=str)
    except Exception as e:
        log(f"progress write failed: {e}")


METRICS_HEADER = ["kind", "regime", "chi", "optimizer", "lr", "step", "arm", "model",
                  "loss", "step_time_s", "eval_n", "eval_correct", "eval_acc",
                  "final_loss", "steps_to_target", "speedup_vs_sgd", "notes"]


def append_metric(row):
    exists = os.path.exists(METRICS_CSV)
    with open(METRICS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METRICS_HEADER)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in METRICS_HEADER})


def chi_of_eigenvalues(lam, m):
    """chi(Sigma) = m * ||Sigma||_F^2 / ||Sigma||_*^2 from eigenvalues lam of Sigma (PSD)."""
    lam = [float(x) for x in lam if float(x) > 0]
    if not lam:
        return 1.0
    return m * sum(x * x for x in lam) / (sum(lam) ** 2)


# ---------------------------------------------------------------- torch-only helpers (defined after import in main)
def build_torch_helpers(torch):
    """Newton-Schulz orthogonalization + Muon optimizer (standard 5-step quintic)."""

    def newton_schulz(G, steps=5):
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.to(torch.bfloat16)
        transposed = False
        if X.size(0) > X.size(1):
            X = X.T
            transposed = True
        X = X / (X.norm() + 1e-7)
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X.to(G.dtype)

    class Muon(torch.optim.Optimizer):
        """Muon: momentum + Newton-Schulz orthogonalization of the (momentum) gradient,
        scaled by sqrt(max(1, rows/cols)) — the standard Keller-Jordan form."""

        def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5):
            defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
            super().__init__(params, defaults)

        @torch.no_grad()
        def step(self, closure=None):
            for group in self.param_groups:
                lr = group["lr"]
                mom = group["momentum"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    g_eff = g.add(buf, alpha=mom) if group["nesterov"] else buf
                    X = newton_schulz(g_eff, group["ns_steps"])
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    p.add_(X, alpha=-lr * scale)
            return None

    def run_synthetic(device):
        """Arm A: quadratic with matrix parameter, controlled noise spectrum."""
        m, n = 64, 128
        sigma = 0.02
        steps = 1000
        target = 0.5
        lam_iso = torch.ones(m)
        lam_top4 = torch.tensor([1.0] * 4 + [0.01] * 60)
        lam_rank1 = torch.tensor([1.0] + [0.001] * 63)
        regimes = {"isotropic": lam_iso, "top4": lam_top4, "rank1": lam_rank1}
        grids = {"sgd": [0.05, 0.1, 0.2, 0.5],
                 "sgdm": [0.05, 0.1, 0.2, 0.5],
                 "muon": [0.02, 0.05, 0.1, 0.2]}
        seeds = [0, 1]
        out = {"m": m, "n": n, "sigma": sigma, "steps": steps, "target_loss": target,
               "regimes": {}}
        for rname, lam in regimes.items():
            chi = chi_of_eigenvalues(lam.tolist(), m)
            sqrt_lam = torch.sqrt(lam).to(device) * sigma
            log(f"[synthetic] regime {rname}: chi={chi:.2f}")
            reg = {"chi": chi, "optimizers": {}}
            for oname, lrs in grids.items():
                best = None
                for lr in lrs:
                    finals, to_targets = [], []
                    for seed in seeds:
                        g = torch.Generator(device=device).manual_seed(1000 + seed)
                        Wstar = torch.randn(m, n, generator=g, device=device) * 0.1
                        W = torch.zeros(m, n, device=device)
                        vel = torch.zeros(m, n, device=device)
                        buf = torch.zeros(m, n, device=device)
                        loss = 0.5 * float(((W - Wstar) ** 2).sum())
                        to_target = None
                        for step in range(1, steps + 1):
                            noise = sqrt_lam[:, None] * torch.randn(
                                m, n, generator=g, device=device)
                            grad = (W - Wstar) + noise
                            if oname == "sgd":
                                W = W - lr * grad
                            elif oname == "sgdm":
                                vel = 0.9 * vel + grad
                                W = W - lr * vel
                            else:  # muon
                                buf = 0.95 * buf + grad
                                g_eff = grad + 0.95 * buf
                                X = newton_schulz(g_eff, 5)
                                W = W - lr * X  # scale sqrt(max(1,64/128))=1
                            loss = 0.5 * float(((W - Wstar) ** 2).sum())
                            if to_target is None and loss < target:
                                to_target = step
                        finals.append(loss)
                        to_targets.append(to_target)
                    mean_final = sum(finals) / len(finals)
                    mean_tt = (sum(t for t in to_targets if t is not None) /
                               max(sum(1 for t in to_targets if t is not None), 1)
                               if any(t is not None for t in to_targets) else None)
                    log(f"[synthetic] {rname} {oname} lr={lr}: final_loss={mean_final:.4f} "
                        f"(seeds {['%.4f' % f for f in finals]}), steps_to_target={mean_tt}")
                    append_metric({"kind": "synthetic", "regime": rname, "chi": round(chi, 3),
                                   "optimizer": oname, "lr": lr, "final_loss": round(mean_final, 4),
                                   "steps_to_target": mean_tt if mean_tt else "",
                                   "notes": f"seeds={seeds} steps={steps}"})
                    if best is None or mean_final < best["final_loss"]:
                        best = {"lr": lr, "final_loss": mean_final,
                                "steps_to_target": mean_tt, "seed_finals": finals}
                reg["optimizers"][oname] = best
            sgd_final = reg["optimizers"]["sgd"]["final_loss"]
            muon_final = reg["optimizers"]["muon"]["final_loss"]
            reg["speedup_muon_vs_sgd"] = sgd_final / muon_final if muon_final > 0 else None
            sgdm_final = reg["optimizers"]["sgdm"]["final_loss"]
            reg["speedup_muon_vs_sgdm"] = sgdm_final / muon_final if muon_final > 0 else None
            log(f"[synthetic] {rname} SUMMARY chi={chi:.2f}: best SGD {sgd_final:.4f} "
                f"SGDM {sgdm_final:.4f} Muon {muon_final:.4f} "
                f"speedup vs SGD {reg['speedup_muon_vs_sgd']:.2f}x, vs SGDM "
                f"{reg['speedup_muon_vs_sgdm']:.2f}x")
            out["regimes"][rname] = reg
        return out

    return newton_schulz, Muon, run_synthetic


# ---------------------------------------------------------------- main
def main():
    import torch

    log("installing deps (transformers 5.20.2 / peft 0.22.0, as proven 2026-12-01)...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "peft==0.22.0",
                    "bitsandbytes", "accelerate", "datasets>=4.7.0", "hf_transfer",
                    "requests", "pandas"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    newton_schulz, Muon, run_synthetic = build_torch_helpers(torch)

    assert torch.cuda.is_available(), "no CUDA on this VM"
    log(f"GPU: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)")
    device = "cuda"

    # ---------------------------------------------------------------- Arm A SKIPPED in fallback (completed in attempt 1)
    synth = {"note": "synthetic arm completed in attempt 1 (Qwen3.5-9B run); see muon_metrics.csv"}
    log("=== ARM A skipped (completed in attempt 1) ===")

    # ---------------------------------------------------------------- data
    log("loading GSM8K...")
    gsm = load_dataset("openai/gsm8k", "main")
    rng = random.Random(SEED_DATA)
    train_idx = list(range(len(gsm["train"])))
    rng.shuffle(train_idx)
    train_rows = [gsm["train"][i] for i in train_idx[:TRAIN_N]]
    rng2 = random.Random(777)
    test_idx = list(range(len(gsm["test"])))
    rng2.shuffle(test_idx)
    eval_rows = [gsm["test"][i] for i in test_idx[:EVAL_N]]
    log(f"train rows: {len(train_rows)}, held-out eval: {len(eval_rows)}")

    # ---------------------------------------------------------------- helpers
    def greedy_eval(model, tok, prompts, golds, batch_size=8, max_new=128):
        was_training = model.training
        model.eval()
        old_cache = model.config.use_cache
        model.config.use_cache = True
        outs = []
        try:
            with torch.no_grad():
                for i in range(0, len(prompts), batch_size):
                    chunk = prompts[i:i + batch_size]
                    enc = tok(chunk, return_tensors="pt", padding=True,
                              padding_side="left").to(device)
                    gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                         pad_token_id=tok.pad_token_id)
                    new = gen[:, enc["input_ids"].shape[1]:]
                    outs.extend(tok.batch_decode(new, skip_special_tokens=True))
        finally:
            model.config.use_cache = old_cache
            if was_training:
                model.train()
        correct = sum(1 for o, g in zip(outs, golds) if answers_equal(o, g))
        return correct / max(len(golds), 1), correct, len(golds), outs[:2]

    def probe_tier(model):
        for p in model.parameters():
            p.requires_grad_(False)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.train()
        text = "The quick brown fox jumps over the lazy dog. " * 6
        tok_probe = tok
        ids = tok_probe(text, return_tensors="pt").input_ids[:, :48].to(device)
        labels = ids.clone()
        attn = torch.ones_like(ids)
        try:
            t0 = time.time()
            out = model(input_ids=ids, attention_mask=attn, labels=labels, use_cache=False)
            out.loss.backward()
            torch.cuda.synchronize()
            dt = time.time() - t0
            model.zero_grad(set_to_none=True)
            log(f"probe forward+backward: {dt:.1f}s (loss {float(out.loss.item()):.4f})")
            return dt <= 45, dt
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log("probe OOM")
            return False, -1.0
        except Exception as e:
            log(f"probe FAILED: {type(e).__name__}: {e}")
            return False, -1.0

    TIERS = [
        {"name": "qwen3-8b", "ids": ["Qwen/Qwen3-8B"], "quant": "nf4",
         "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
    ]

    def load_base(tier, model_id):
        log(f"loading {model_id} (quant={tier['quant']})...")
        tok_l = AutoTokenizer.from_pretrained(model_id)
        if tok_l.pad_token is None:
            tok_l.pad_token = tok_l.eos_token
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model_l = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb, device_map="auto",
            torch_dtype=torch.bfloat16)
        for p in model_l.parameters():
            p.requires_grad_(False)
        model_l.config.use_cache = False
        n_params = sum(p.numel() for p in model_l.parameters())
        log(f"loaded {model_id}: {n_params / 1e9:.2f}B params, "
            f"VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GB allocated")
        return model_l, tok_l

    # ---------------------------------------------------------------- tier loop (Qwen3.5-9B first, Qwen3-8B fallback)
    base_model = None
    tok = None
    tier_used = None
    model_id_used = None
    tiers_tried = []
    for tier in TIERS:
        for mid in tier["ids"]:
            try:
                m_try, t_try = load_base(tier, mid)
                tok = t_try
                ok, dt = probe_tier(m_try)
                tiers_tried.append({"tier": tier["name"], "model": mid,
                                    "probe_ok": bool(ok), "probe_secs": dt})
                if ok:
                    base_model, tier_used, model_id_used = m_try, tier, mid
                    break
                else:
                    del m_try
                    torch.cuda.empty_cache()
                    log(f"tier {tier['name']} {mid} probe failed; trying next")
            except Exception as e:
                tiers_tried.append({"tier": tier["name"], "model": mid,
                                    "probe_ok": False, "error": f"{type(e).__name__}: {e}"})
                log(f"tier {tier['name']} {mid} FAILED: {type(e).__name__}: {e}")
                torch.cuda.empty_cache()
        if base_model is not None:
            break
    if base_model is None:
        log("ALL TIERS FAILED — writing partial results and exiting")
        with open(RESULTS_JSON, "w") as f:
            json.dump({"paper": "2611.41906", "synthetic": synth,
                       "tiers_tried": tiers_tried, "arm_b": None,
                       "error": "all model tiers failed to load/probe"}, f, indent=2, default=str)
        write_progress({"phase": "all_tiers_failed", "tiers_tried": tiers_tried})
        print("TRAIN_DONE", flush=True)
        return

    log(f"=== ARM B: {model_id_used} NF4 QLoRA, Muon vs AdamW ===")
    write_progress({"phase": "arm_b_model_loaded", "model": model_id_used,
                    "tiers_tried": tiers_tried, "elapsed_s": round(time.time() - START, 1)})

    # tokenize train data once
    train_prompts = [build_prompt_text(r["question"]) for r in train_rows]
    train_completions = [completion_from_solution(r["answer"]) for r in train_rows]
    eval_prompts = [build_prompt_text(r["question"]) for r in eval_rows]
    eval_golds = [gold_from_solution(r["answer"]) for r in eval_rows]

    def encode_example(prompt, completion):
        full = prompt + " " + completion
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        f_ids = tok(full, add_special_tokens=False).input_ids
        f_ids = f_ids[:MAX_LEN]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
        labels = labels[:MAX_LEN]
        return f_ids, labels

    train_enc = [encode_example(p, c) for p, c in zip(train_prompts, train_completions)]
    max_train_len = max(len(ids) for ids, _ in train_enc)
    log(f"train tokenized: max len {max_train_len} (cap {MAX_LEN})")

    def make_batch(idxs):
        batch = [train_enc[i] for i in idxs]
        maxlen = max(len(ids) for ids, _ in batch)
        pad_id = tok.pad_token_id
        input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for j, (ids, lab) in enumerate(batch):
            input_ids[j, :len(ids)] = torch.tensor(ids)
            labels[j, :len(lab)] = torch.tensor(lab)
            attn[j, :len(ids)] = 1
        return input_ids.to(device), labels.to(device), attn.to(device)

    # wrap base with LoRA
    lora_cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                          target_modules=tier_used["targets"], task_type="CAUSAL_LM")
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable LoRA params: {n_lora / 1e6:.1f}M")

    def reset_lora():
        """Fresh adapter with the same seeded init (peft default: A kaiming-uniform, B zeros)."""
        torch.manual_seed(SEED_TRAIN)
        n_reset = 0
        for _name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                for k in list(mod.lora_A.keys()):
                    torch.nn.init.kaiming_uniform_(mod.lora_A[k].weight, a=math.sqrt(5))
                    torch.nn.init.zeros_(mod.lora_B[k].weight)
                    n_reset += 1
        log(f"LoRA reset: {n_reset} adapter matrices re-initialized (seed {SEED_TRAIN})")

    # ---------------------------------------------------------------- chi measurement (per-example grads, K=16)
    log("=== chi measurement: per-example gradient noise spectrum ===")
    write_progress({"phase": "chi", "elapsed_s": round(time.time() - START, 1)})
    reset_lora()
    model.train()
    model.config.use_cache = False
    chi_examples = train_enc[:CHI_K]
    chi_single = []
    for ids, lab in chi_examples:
        ii = torch.tensor([ids], device=device)
        ll = torch.tensor([lab], device=device)
        aa = torch.ones_like(ii)
        chi_single.append((ii, ll, aa))

    # discover target params: LoRA B of selected layers + base q_proj of layer 18
    all_params = dict(model.named_parameters())
    chi_targets = []
    n_layers = getattr(model.config, "num_hidden_layers", None) or 36
    log(f"model layers: {n_layers}")
    for L in CHI_LAYERS:
        if L >= n_layers:
            continue
        hit = None
        for pname in all_params:
            if f"layers.{L}." in pname and "lora_B" in pname and "q_proj" in pname:
                hit = (f"loraB_qproj_L{L}", pname)
                break
        if hit is None:
            for pname in all_params:
                if f"layers.{L}." in pname and "lora_B" in pname:
                    hit = (f"loraB_L{L}", pname)
                    break
        if hit is not None:
            chi_targets.append(hit)
    for pname in all_params:
        if "layers.18." in pname and "base_layer" in pname:
            chi_targets.append(("base_L18", pname))
            break
    log(f"chi targets: {[t[0] for t in chi_targets]}")

    chi_results = {}
    for label, pname in chi_targets:
        try:
            param = all_params[pname]
            was_req = param.requires_grad
            param.requires_grad_(True)
            grads = []
            for ii, ll, aa in chi_single:
                model.zero_grad(set_to_none=True)
                out = model(input_ids=ii, attention_mask=aa, labels=ll, use_cache=False)
                out.loss.backward()
                grads.append(param.grad.detach().to("cpu", torch.float32).flatten().clone())
                model.zero_grad(set_to_none=True)
            param.requires_grad_(was_req)
            X = torch.stack(grads)  # K x D
            X = X - X.mean(0, keepdim=True)
            G = X @ X.T / (CHI_K - 1)  # K x K Gram; nonzero eigvals = sample-cov eigvals
            lam = torch.linalg.eigvalsh(G).clamp(min=0)
            m_dim = min(param.shape)
            chi = chi_of_eigenvalues(lam.tolist(), m_dim)
            top_frac = float(lam[-1] / lam.sum()) if float(lam.sum()) > 0 else 0.0
            eff_rank = float((lam.sum() ** 2) / (lam ** 2).sum()) if float((lam ** 2).sum()) > 0 else 0.0
            chi_results[label] = {"param": pname, "shape": list(param.shape),
                                  "chi": chi, "m": m_dim,
                                  "top_eig_frac": top_frac,
                                  "effective_rank": eff_rank, "K": CHI_K}
            log(f"[chi] {label}: chi={chi:.2f} (m={m_dim}), top eig {top_frac:.2f} of "
                f"noise variance, eff rank {eff_rank:.1f}")
            append_metric({"kind": "chi", "arm": "B", "model": model_id_used,
                           "loss": "", "notes": f"{label} chi={chi:.2f} m={m_dim} "
                           f"top_frac={top_frac:.2f} eff_rank={eff_rank:.1f} K={CHI_K}"})
        except Exception as e:
            log(f"[chi] {label} FAILED: {type(e).__name__}: {e}")
            chi_results[label] = {"param": pname, "error": f"{type(e).__name__}: {e}"}
            torch.cuda.empty_cache()
    torch.cuda.empty_cache()

    # ---------------------------------------------------------------- baseline eval (fresh adapter, B=0 == base)
    reset_lora()
    base_acc, base_correct, base_n, base_ex = greedy_eval(model, tok, eval_prompts, eval_golds)
    log(f"[eval] baseline (fresh adapter): acc {base_acc:.3f} ({base_correct}/{base_n})")
    append_metric({"kind": "eval", "arm": "baseline", "model": model_id_used,
                   "eval_n": base_n, "eval_correct": base_correct, "eval_acc": round(base_acc, 4)})

    # ---------------------------------------------------------------- SFT arm runner
    def run_sft_arm(arm_name, optimizer_name, lr, steps):
        reset_lora()
        torch.manual_seed(SEED_TRAIN)
        random.seed(SEED_TRAIN)
        trainable = [p for p in model.parameters() if p.requires_grad]
        if optimizer_name == "muon":
            opt = Muon(trainable, lr=lr, momentum=0.95, nesterov=True, ns_steps=5)
        else:
            opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        order = list(range(TRAIN_N))
        random.Random(SEED_TRAIN).shuffle(order)
        model.train()
        model.config.use_cache = False
        losses, step_times = [], []
        t_arm0 = time.time()
        for step in range(steps):
            if time.time() - t_arm0 > ARM_BUDGET_S:
                log(f"[{arm_name}] arm time budget hit at step {step}")
                break
            idxs = order[(step * PER_DEVICE_BATCH) % TRAIN_N:
                         (step * PER_DEVICE_BATCH) % TRAIN_N + PER_DEVICE_BATCH]
            if len(idxs) < PER_DEVICE_BATCH:
                idxs = idxs + order[:PER_DEVICE_BATCH - len(idxs)]
            ii, ll, aa = make_batch(idxs)
            t0 = time.time()
            out = model(input_ids=ii, attention_mask=aa, labels=ll, use_cache=False)
            out.loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1e9)  # measure only, no clip
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = time.time() - t0
            loss_v = float(out.loss.item())
            losses.append(loss_v)
            step_times.append(dt)
            log(f"[{arm_name}] step {step + 1}/{steps}: loss {loss_v:.4f} "
                f"grad_norm {float(gnorm):.2f} ({dt:.1f}s)")
            append_metric({"kind": "step", "arm": arm_name, "model": model_id_used,
                           "optimizer": optimizer_name, "lr": lr, "step": step + 1,
                           "loss": round(loss_v, 4), "step_time_s": round(dt, 1)})
        return {"arm": arm_name, "optimizer": optimizer_name, "lr": lr,
                "steps_done": len(losses), "losses": losses,
                "mean_loss": sum(losses) / max(len(losses), 1),
                "mean_step_time_s": sum(step_times) / max(len(step_times), 1)}

    # ---------------------------------------------------------------- LR probes (4 steps each, same 16 examples)
    log("=== LR probes (4 steps each) ===")
    probe_results = {}
    for opt_name, lrs in [("adamw", [1e-4, 2e-4, 5e-4]),
                          ("muon", [0.005, 0.02, 0.05])]:
        for lr in lrs:
            res = run_sft_arm(f"probe-{opt_name}-{lr}", opt_name, lr, PROBE_STEPS)
            probe_results[f"{opt_name}:{lr}"] = res
            log(f"[probe] {opt_name} lr={lr}: mean loss {res['mean_loss']:.4f}")
    best_adamw_lr = min([1e-4, 2e-4, 5e-4],
                        key=lambda lr: probe_results[f"adamw:{lr}"]["mean_loss"])
    best_muon_lr = min([0.005, 0.02, 0.05],
                       key=lambda lr: probe_results[f"muon:{lr}"]["mean_loss"])
    log(f"best probe LRs: AdamW {best_adamw_lr}, Muon {best_muon_lr}")

    # ---------------------------------------------------------------- full arms
    log("=== full SFT arms (24 steps each) ===")
    write_progress({"phase": "arm_b_full", "best_lrs": {"adamw": best_adamw_lr, "muon": best_muon_lr},
                    "elapsed_s": round(time.time() - START, 1)})
    arm_adamw = run_sft_arm("B-adamw", "adamw", best_adamw_lr, SFT_STEPS)
    acc_a, corr_a, n_a, ex_a = greedy_eval(model, tok, eval_prompts, eval_golds)
    arm_adamw["eval_acc"] = acc_a
    arm_adamw["eval_correct"] = corr_a
    arm_adamw["eval_n"] = n_a
    log(f"[eval] B-adamw (lr {best_adamw_lr}): acc {acc_a:.3f} ({corr_a}/{n_a}), "
        f"mean train loss {arm_adamw['mean_loss']:.4f}")
    append_metric({"kind": "eval", "arm": "B-adamw", "model": model_id_used,
                   "optimizer": "adamw", "lr": best_adamw_lr,
                   "loss": round(arm_adamw["mean_loss"], 4),
                   "eval_n": n_a, "eval_correct": corr_a, "eval_acc": round(acc_a, 4)})

    arm_muon = run_sft_arm("B-muon", "muon", best_muon_lr, SFT_STEPS)
    acc_m, corr_m, n_m, ex_m = greedy_eval(model, tok, eval_prompts, eval_golds)
    arm_muon["eval_acc"] = acc_m
    arm_muon["eval_correct"] = corr_m
    arm_muon["eval_n"] = n_m
    log(f"[eval] B-muon (lr {best_muon_lr}): acc {acc_m:.3f} ({corr_m}/{n_m}), "
        f"mean train loss {arm_muon['mean_loss']:.4f}")
    append_metric({"kind": "eval", "arm": "B-muon", "model": model_id_used,
                   "optimizer": "muon", "lr": best_muon_lr,
                   "loss": round(arm_muon["mean_loss"], 4),
                   "eval_n": n_m, "eval_correct": corr_m, "eval_acc": round(acc_m, 4)})

    # ---------------------------------------------------------------- write results
    results = {
        "paper": "2611.41906",
        "seed_data": SEED_DATA,
        "seed_train": SEED_TRAIN,
        "model": model_id_used,
        "tiers_tried": tiers_tried,
        "synthetic": synth,
        "chi": chi_results,
        "baseline_eval": {"acc": base_acc, "correct": base_correct, "n": base_n},
        "lr_probes": {k: {"mean_loss": v["mean_loss"], "losses": v["losses"]}
                      for k, v in probe_results.items()},
        "best_lrs": {"adamw": best_adamw_lr, "muon": best_muon_lr},
        "arms": {"B-adamw": arm_adamw, "B-muon": arm_muon},
        "sft_config": {"train_n": TRAIN_N, "eval_n": EVAL_N, "steps": SFT_STEPS,
                       "batch": PER_DEVICE_BATCH, "max_len": MAX_LEN,
                       "lora_r": LORA_R, "lora_alpha": LORA_ALPHA},
        "elapsed_s": round(time.time() - START, 1),
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2, default=str)
    write_progress({"phase": "done", "model": model_id_used,
                    "elapsed_s": round(time.time() - START, 1)})
    log(f"ALL DONE in {(time.time() - START) / 60:.1f} min")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
