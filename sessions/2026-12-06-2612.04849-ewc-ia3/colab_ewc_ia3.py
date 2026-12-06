#!/usr/bin/env python3
"""EWC-IA3 vs Seq-IA3 vs Seq-LoRA — arXiv 2612.04849.

Paper claims (vision/VL continual PEFT, ViT-B/16 + CLIP):
- Pretrained activations have diagonal-dominant Fisher; IA3's coordinate-wise
  log-scale rescaling h_tilde = exp(a) * h preserves it (diagonal Jacobian),
  LoRA's factorized update BA introduces cross-factor coupling / off-diagonal
  Fisher mass -> more cross-task interference when one shared adapter is
  trained sequentially.
- Seq-IA3 (no regularization) already competitive: ImageNet-R 100 tasks
  65.21% final avg acc (strongest continual baseline 66.62%).
- Online diagonal EWC on the IA3 vector (Eq. 21: L = l_t + lambda/2 *
  sum_i F_tilde_i (a_i - a*_i)^2, F_tilde accumulating per-task diagonal
  Fisher, anchor = previous task's a) lifts it to 72.02%; EWC improves
  Seq-IA3 by +4.77..9.28 acc points / -9.78..15.42 forgetting points over
  six streams. lambda=30 (ImageNet-R/A) / 100 (CIFAR-100) with the exact
  per-example Fisher estimator (Eq. 26: per-example IA3 grad from one
  backward pass via activation grads); batch-gradient Fisher underestimates
  by cancellation and needs lambda ~1000-10000.

Test (bounded scale, shrink the EXPERIMENT never the model):
Qwen3.5-9B NF4, backbone frozen, ONE shared adapter trained sequentially on
3 tasks (fallback Qwen3-8B if load fails). Task = arbitrary entity->group
memorization: 192 fake entities, each task an independent balanced random
A/B labelling of the SAME entities, prompt carries the task tag, loss/eval
on the single answer token. Retention of earlier labellings after later
tasks = forgetting (memorization-retention proxy for class-incremental
drift; no held-out generalization is claimed for random labels).
Arms (same data order per task, train in 40-step blocks until current-task
acc >= 0.92 or 200 steps/task, batch 16):
  seq_ia3    IA3 log-scale vectors at k/v/o-proj outputs (full-attn layers)
             + FFN hidden (down_proj input) + down_proj output, all layers.
             Adam lr 2e-3.
  ewc_ia3    same + online diagonal EWC, lambda=30 (paper value),
             per-example Fisher via activation-grad capture (Eq. 26),
             verified against a per-example backward loop on 16 examples;
             batch-gradient Fisher computed from the same passes for the
             cancellation ratio.
  seq_lora   manual LoRA r=4/alpha=8 on q/v/gate/down proj (paper LoRA
             baselines carry ~4.6x IA3 params; here ~8x, reported), lr 2e-4.
  optional (time-gated, pre-registered): ewc_ia3_l300 (lambda=300) if
             lambda=30 shows <=1pp final-acc gain over seq_ia3.
Geometry probe after task 1 (seq arms): per-example adapter grads on 64
examples, 1024 subsampled coordinates -> parameter-space Fisher off-diagonal
mass ratio for IA3 vs LoRA (+ LoRA A/B cross-block mass).
Measured per arm: acc matrix a[t][i] (acc on task i after stage t), final
avg acc A_T, avg forgetting F_T, steps/task, train wall, peak VRAM,
adapter params. Fisher stats + penalty scale for EWC arm.

Pre-registered verdict (driver-suggested):
  SUPPORTED    immediate acc >=0.85 avg all core arms AND seq_ia3 forgetting
               < seq_lora forgetting AND ewc_ia3 final avg > seq_ia3 final avg
  PARTIAL      exactly one of the two directional claims holds
  NEGATIVE     both reverse
  INCONCLUSIVE immediate acc <0.70 (underfit) or all forgetting <2pp

Stack: transformers==5.20.2, bitsandbytes, accelerate; pip uninstall torchao.
Writes /content/ewc_metrics.csv, /content/ewc_results.json,
/content/ewc_progress.json incrementally. Prints TRAIN_DONE last.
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
METRICS_CSV = "/content/ewc_metrics.csv"
RESULTS_JSON = "/content/ewc_results.json"
PROGRESS_JSON = "/content/ewc_progress.json"

SEED = 20261206
N_ENT = 192
N_TASKS = 3
BATCH = 16
BLOCK_STEPS = 40
MAX_STEPS_TASK = 200
TARGET_ACC = 0.92
IA3_LR = 2e-3
LORA_LR = 2e-4
LORA_R = 4
LORA_ALPHA = 8
EWC_LAMBDA = 30.0
OPTIONAL_DEADLINE_S = 95 * 60   # start optional arm only before this
HEADER = ["kind", "arm", "stage", "task", "step", "loss", "acc",
          "peak_vram_gb", "wall_s", "notes"]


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


# ------------------------------------------------------------------- data
def gen_entities(rng, n):
    cons, vow = "bcdfgklmnprstvz", "aeiou"
    names = set()
    while len(names) < n:
        syl = rng.choice([3, 3, 4])
        name = "".join(rng.choice(cons) + rng.choice(vow) for _ in range(syl))
        names.add(name.capitalize())
    return sorted(names)


def gen_labels(rng, n_ent, n_tasks):
    labels = []
    for _ in range(n_tasks):
        lab = [0] * (n_ent // 2) + [1] * (n_ent - n_ent // 2)
        rng.shuffle(lab)
        labels.append(lab)
    return labels


def prompt(name, task):
    return f"{name} | task {task + 1} | group:"


def main():
    log("installing deps...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "bitsandbytes", "accelerate",
                    "hf_transfer"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
                   check=False)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    import torch
    import torch.nn.functional as F
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)

    assert torch.cuda.is_available(), "no CUDA"
    log(f"GPU {torch.cuda.get_device_name(0)} "
        f"{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GB")

    rng = random.Random(SEED)
    entities = gen_entities(rng, N_ENT)
    labels = gen_labels(rng, N_ENT, N_TASKS)
    # label correlation across tasks (should be ~0)
    corr = []
    for a in range(N_TASKS):
        for b in range(a + 1, N_TASKS):
            agree = sum(x == y for x, y in zip(labels[a], labels[b])) / N_ENT
            corr.append(round(agree, 3))
    log(f"entities {entities[:5]}... label agreement across tasks {corr}")
    # fixed train order per task, identical across arms
    orders = []
    for t in range(N_TASKS):
        idx = list(range(N_ENT))
        random.Random(SEED + 100 + t).shuffle(idx)
        orders.append(idx)

    # ------------------------------------------------------------ load model
    model = tok = None
    model_id = None
    for cand in ["Qwen/Qwen3.5-9B", "Qwen/Qwen3-8B"]:
        try:
            tok = AutoTokenizer.from_pretrained(cand)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            bnb = BitsAndBytesConfig(load_in_4bit=True,
                                     bnb_4bit_quant_type="nf4",
                                     bnb_4bit_use_double_quant=True,
                                     bnb_4bit_compute_dtype=torch.bfloat16)
            model = AutoModelForCausalLM.from_pretrained(
                cand, quantization_config=bnb, device_map="cuda",
                torch_dtype=torch.bfloat16)
            model_id = cand
            break
        except Exception as e:
            log(f"load {cand} FAILED {type(e).__name__}: {e}")
            model = None
    assert model is not None, "both model tiers failed to load"
    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    log(f"loaded {model_id}, VRAM alloc "
        f"{torch.cuda.memory_allocated()/2**30:.2f} GB")

    # answer tokens: single-token " A"/" B" preferred
    ans_ids = []
    for s in [" A", " B"]:
        ids = tok(s, add_special_tokens=False)["input_ids"]
        ans_ids.append(ids[-1] if len(ids) == 1 else
                       tok(s.strip(), add_special_tokens=False)["input_ids"][-1])
    log(f"answer token ids {ans_ids} "
        f"{[tok.decode([i]) for i in ans_ids]}")

    # tokenized prompts per task: list of id lists
    prompt_ids = [[tok(prompt(name, t), add_special_tokens=False)["input_ids"]
                   for name in entities] for t in range(N_TASKS)]
    log(f"prompt len min/max {min(len(x) for t in prompt_ids for x in t)}/"
        f"{max(len(x) for t in prompt_ids for x in t)}")

    FIXED_LEN = max(len(x) for t in prompt_ids for x in t)

    def collate(task, idxs):
        rows = [prompt_ids[task][i] for i in idxs]
        maxlen = FIXED_LEN   # fixed: deterministic position offset per entity
        pad = tok.pad_token_id
        input_ids, attn = [], []
        for r in rows:
            p = maxlen - len(r)          # left pad: last pos = prompt end
            input_ids.append([pad] * p + r)
            attn.append([0] * p + [1] * len(r))
        return (torch.tensor(input_ids, device="cuda"),
                torch.tensor(attn, device="cuda"))

    def forward_logits(task, idxs):
        ids, attn = collate(task, idxs)
        out = model(input_ids=ids, attention_mask=attn)
        return out.logits[:, -1, :]      # [B, vocab]

    @torch.no_grad()
    def eval_task(task):
        model.eval()
        correct, loss_sum = 0, 0.0
        for i in range(0, N_ENT, 32):
            idxs = list(range(i, min(i + 32, N_ENT)))
            logits = forward_logits(task, idxs).float()
            pair = logits[:, ans_ids]                    # [B,2]
            tgt = torch.tensor([labels[task][j] for j in idxs], device="cuda")
            correct += int((pair.argmax(-1) == tgt).sum())
            loss_sum += float(F.cross_entropy(pair, tgt, reduction="sum"))
        return correct / N_ENT, loss_sum / N_ENT

    def eval_all():
        return [round(eval_task(t)[0], 4) for t in range(N_TASKS)]

    # ------------------------------------------------------- adapter manager
    # Discover sites by module-name suffix (works for Qwen3.5 hybrid and
    # Qwen3 dense): IA3 out-scaling on k/v/o/down proj, in-scaling on
    # down_proj input (= FFN hidden activation). LoRA on q/v/gate/down.
    ia3_sites, lora_sites = [], []   # (name, module, kind)
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("k_proj", "v_proj", "o_proj", "down_proj") \
                and hasattr(mod, "out_features"):
            ia3_sites.append((name, mod, "out", mod.out_features))
        if leaf == "down_proj" and hasattr(mod, "in_features"):
            ia3_sites.append((name, mod, "in", mod.in_features))
        if leaf in ("q_proj", "v_proj", "gate_proj", "down_proj") \
                and hasattr(mod, "in_features"):
            lora_sites.append((name, mod, mod.in_features, mod.out_features))
    log(f"IA3 sites {len(ia3_sites)} "
        f"({sum(d for *_, d in ia3_sites)/1e6:.3f}M params), "
        f"LoRA sites {len(lora_sites)}")

    class Adapter:
        def __init__(self):
            self.mode = "none"       # none | ia3 | lora
            self.capture = False     # Fisher activation capture
            self.captured = {}       # site idx -> scaled tensor (retain_grad)
            self.ia3 = [torch.zeros(d, device="cuda", dtype=torch.float32,
                                    requires_grad=True)
                        for _, _, _, d in ia3_sites]
            self.lora_A, self.lora_B = [], []
            self.reset_lora()
            self.handles = []
            for i, (name, mod, kind, dim) in enumerate(ia3_sites):
                if kind == "out":
                    self.handles.append(mod.register_forward_hook(
                        self._ia3_out_hook(i)))
                else:
                    self.handles.append(mod.register_forward_pre_hook(
                        self._ia3_in_hook(i)))
            for j, (name, mod, din, dout) in enumerate(lora_sites):
                self.handles.append(mod.register_forward_hook(
                    self._lora_hook(j)))

        def reset_ia3(self):
            with torch.no_grad():
                for a in self.ia3:
                    a.zero_()

        def reset_lora(self):
            g = torch.Generator(device="cuda").manual_seed(SEED)
            self.lora_A = [torch.randn(LORA_R, din, device="cuda",
                                       generator=g, dtype=torch.float32)
                           * (1.0 / math.sqrt(din))
                           for _, _, din, _ in lora_sites]
            self.lora_B = [torch.zeros(dout, LORA_R, device="cuda",
                                       dtype=torch.float32)
                           for _, _, _, dout in lora_sites]
            for p in self.lora_A + self.lora_B:
                p.requires_grad_(True)

        def params(self):
            return self.ia3 if self.mode == "ia3" else \
                self.lora_A + self.lora_B

        def _ia3_out_hook(self, i):
            def hook(mod, inp, out):
                if self.mode != "ia3":
                    return out
                scaled = out * torch.exp(self.ia3[i]).to(out.dtype)
                if self.capture:
                    scaled.retain_grad()
                    self.captured[i] = scaled
                return scaled
            return hook

        def _ia3_in_hook(self, i):
            def hook(mod, args):
                if self.mode != "ia3":
                    return args
                x = args[0]
                scaled = x * torch.exp(self.ia3[i]).to(x.dtype)
                if self.capture:
                    scaled.retain_grad()
                    self.captured[i] = scaled
                return (scaled,) + args[1:]
            return hook

        def _lora_hook(self, j):
            def hook(mod, inp, out):
                if self.mode != "lora":
                    return out
                x = inp[0].float()
                delta = (x @ self.lora_A[j].t() @ self.lora_B[j].t()) \
                    * (LORA_ALPHA / LORA_R)
                return out + delta.to(out.dtype)
            return hook

    adapter = Adapter()
    ia3_params_n = sum(a.numel() for a in adapter.ia3)
    lora_params_n = sum(p.numel() for p in adapter.lora_A + adapter.lora_B)
    log(f"adapter params IA3 {ia3_params_n} LoRA {lora_params_n} "
        f"ratio {lora_params_n/max(ia3_params_n,1):.1f}x")

    # ------------------------------------------------------------- Fisher
    def fisher_pass(task, verify_first_batch=False):
        """Per-example IA3 Fisher via Eq.26 activation-grad capture.
        Returns (fisher list per site, stats dict). Loss = mean CE over
        batch, so per-example grad = B * sum_p h_tilde * dL/dh_tilde."""
        assert adapter.mode == "ia3"
        model.train()
        fisher = [torch.zeros_like(a) for a in adapter.ia3]
        batch_fisher = [torch.zeros_like(a) for a in adapter.ia3]
        n_batches = 0
        verify = {}
        for i in range(0, N_ENT, BATCH):
            idxs = list(range(i, min(i + BATCH, N_ENT)))
            B = len(idxs)
            adapter.captured = {}
            adapter.capture = True
            logits = forward_logits(task, idxs).float()
            pair = logits[:, ans_ids]
            tgt = torch.tensor([labels[task][j] for j in idxs], device="cuda")
            loss = F.cross_entropy(pair, tgt)
            for a in adapter.ia3:
                if a.grad is not None:
                    a.grad = None
            loss.backward()
            adapter.capture = False
            per_ex = []   # per site [B, dim] per-example grads
            for s in range(len(ia3_sites)):
                h = adapter.captured[s].detach().float()     # [B,T,dim]
                g = adapter.captured[s].grad.float()         # d mean-loss/dh
                ge = B * (h * g).sum(dim=1)                  # [B,dim]
                per_ex.append(ge)
                fisher[s] += (ge * ge).sum(dim=0)
                batch_fisher[s] += ge.mean(dim=0) ** 2
            n_batches += 1
            if verify_first_batch and i == 0:
                hook_ge = torch.cat(per_ex, dim=1)           # [B,P]
                loop_ge = []
                for j in idxs:
                    lg = forward_logits(task, [j]).float()
                    pr = lg[:, ans_ids]
                    tg = torch.tensor([labels[task][j]], device="cuda")
                    l1 = F.cross_entropy(pr, tg)
                    for a in adapter.ia3:
                        if a.grad is not None:
                            a.grad = None
                    l1.backward()
                    loop_ge.append(torch.cat(
                        [a.grad.detach().flatten() for a in adapter.ia3]))
                loop_ge = torch.stack(loop_ge)
                denom = loop_ge.norm().clamp(min=1e-12)
                verify = {
                    "hook_vs_loop_rel_err":
                        round(float((hook_ge - loop_ge).norm() / denom), 6),
                    "hook_vs_loop_cosine":
                        round(float(F.cosine_similarity(
                            hook_ge.flatten(), loop_ge.flatten(), dim=0)), 6),
                }
                log(f"Fisher verify {verify}")
            adapter.captured = {}
        fisher = [f / N_ENT for f in fisher]
        batch_fisher = [f / n_batches for f in batch_fisher]
        f_mean = float(torch.cat([f.flatten() for f in fisher]).mean())
        bf_mean = float(torch.cat([f.flatten() for f in batch_fisher]).mean())
        f_max = float(torch.cat([f.flatten() for f in fisher]).max())
        stats = {"fisher_mean": f_mean, "fisher_max": f_max,
                 "batch_fisher_mean": bf_mean,
                 "per_example_over_batch_ratio":
                     round(f_mean / max(bf_mean, 1e-18), 2),
                 **verify}
        return fisher, stats

    def geometry_probe(task, mode, n_ex=64, n_coords=1024):
        """Parameter-space Fisher off-diagonal mass from per-example grads."""
        adapter.mode = mode
        model.train()
        params = adapter.params()
        sizes = [p.numel() for p in params]
        total = sum(sizes)
        g = torch.Generator().manual_seed(SEED + 7)
        coords = torch.randperm(total, generator=g)[:n_coords].sort().values
        # which coords belong to LoRA A vs B (for cross-block mass)
        if mode == "lora":
            a_total = sum(p.numel() for p in adapter.lora_A)
            is_a = coords < a_total
        grads = []
        for j in range(n_ex):
            lg = forward_logits(task, [j]).float()
            pr = lg[:, ans_ids]
            tg = torch.tensor([labels[task][j]], device="cuda")
            loss = F.cross_entropy(pr, tg)
            for p in params:
                if p.grad is not None:
                    p.grad = None
            loss.backward()
            flat = torch.cat([p.grad.detach().flatten().cpu()
                              for p in params])
            grads.append(flat[coords])
        G = torch.stack(grads).double()                  # [n, coords]
        Fisher = G.t() @ G / n_ex
        diag = torch.diag(Fisher)
        fro2 = float((Fisher * Fisher).sum())
        diag2 = float((diag * diag).sum())
        out = {"mode": mode, "n_ex": n_ex, "n_coords": n_coords,
               "offdiag_mass_ratio": round(1.0 - diag2 / max(fro2, 1e-30), 4),
               "mean_diag": float(diag.mean()),
               "mean_abs_offdiag": float(
                   (Fisher.abs().sum() - diag.abs().sum())
                   / max(n_coords * (n_coords - 1), 1))}
        if mode == "lora":
            cross = Fisher[is_a][:, ~is_a]
            out["ab_cross_mass_ratio"] = round(
                float((cross * cross).sum() * 2) / max(fro2, 1e-30), 4)
            out["n_a_coords"] = int(is_a.sum())
        log(f"geometry {out}")
        return out

    # ------------------------------------------------------------- training
    def train_task(arm, task, opt, ewc=None):
        """Train current task in blocks until TARGET_ACC or MAX_STEPS.
        ewc = (lambda, fisher_tilde list, anchor list) or None."""
        model.train()
        order = orders[task]
        step, losses = 0, []
        rng_t = random.Random(SEED + 1000 + task)
        stream = []
        while len(stream) < MAX_STEPS_TASK * BATCH:
            epoch = order[:]
            rng_t.shuffle(epoch)
            stream.extend(epoch)
        acc = eval_task(task)[0]
        while step < MAX_STEPS_TASK and acc < TARGET_ACC:
            for _ in range(BLOCK_STEPS):
                idxs = stream[step * BATCH:(step + 1) * BATCH]
                logits = forward_logits(task, idxs).float()
                pair = logits[:, ans_ids]
                tgt = torch.tensor([labels[task][j] for j in idxs],
                                   device="cuda")
                loss = F.cross_entropy(pair, tgt)
                if ewc is not None:
                    lam, f_tilde, anchor = ewc
                    pen = sum((f * (a - a0) ** 2).sum()
                              for f, a, a0 in zip(f_tilde, adapter.ia3,
                                                  anchor))
                    loss = loss + 0.5 * lam * pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.params(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                losses.append(float(loss.detach()))
                step += 1
                if step >= MAX_STEPS_TASK:
                    break
            acc = eval_task(task)[0]
            model.train()
            log(f"[{arm}] task {task+1} step {step} acc {acc:.3f} "
                f"loss {losses[-1]:.4f}")
            append_metric({"kind": "block", "arm": arm, "task": task + 1,
                           "step": step, "loss": round(losses[-1], 4),
                           "acc": round(acc, 4)})
        return step, acc, losses

    def run_arm(arm, mode, lr, ewc_lambda=None, geometry=False):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        adapter.mode = mode
        if mode == "ia3":
            adapter.reset_ia3()
        else:
            adapter.reset_lora()
        base_acc = eval_all()
        log(f"[{arm}] base acc {base_acc}")
        res = {"arm": arm, "mode": mode, "lr": lr,
               "ewc_lambda": ewc_lambda, "base_acc": base_acc,
               "acc_matrix": [], "steps_per_task": [],
               "fisher_stats": []}
        f_tilde = [torch.zeros_like(a) for a in adapter.ia3] \
            if ewc_lambda else None
        anchor = None
        t0 = time.time()
        for task in range(N_TASKS):
            opt = torch.optim.AdamW(adapter.params(), lr=lr,
                                    weight_decay=0.0)
            ewc = None
            if ewc_lambda and task > 0:
                ewc = (ewc_lambda, f_tilde, anchor)
            steps, acc, losses = train_task(arm, task, opt, ewc=ewc)
            res["steps_per_task"].append(steps)
            row = eval_all()
            res["acc_matrix"].append(row)
            log(f"[{arm}] after task {task+1}: acc {row} steps {steps}")
            append_metric({"kind": "stage", "arm": arm, "stage": task + 1,
                           "acc": row[task], "notes": json.dumps(row)})
            if geometry and task == 0:
                res["geometry"] = geometry_probe(task, mode)
            if ewc_lambda:
                fisher, stats = fisher_pass(
                    task, verify_first_batch=(task == 0))
                log(f"[{arm}] Fisher task {task+1}: {stats}")
                res["fisher_stats"].append(stats)
                with torch.no_grad():
                    for ft, f in zip(f_tilde, fisher):
                        ft += f
                anchor = [a.detach().clone() for a in adapter.ia3]
                res["fisher_tilde_mean"] = float(torch.cat(
                    [f.flatten() for f in f_tilde]).mean())
            write_progress({"stage": f"{arm}_task{task+1}", "partial": res})
        final = res["acc_matrix"][-1]
        res["final_avg_acc"] = round(sum(final) / N_TASKS, 4)
        forget = []
        for i in range(N_TASKS - 1):
            best = max(res["acc_matrix"][t][i] for t in range(N_TASKS - 1))
            forget.append(best - final[i])
        res["forgetting_per_task"] = [round(x, 4) for x in forget]
        res["avg_forgetting"] = round(sum(forget) / len(forget), 4)
        res["immediate_acc"] = [res["acc_matrix"][t][t]
                                for t in range(N_TASKS)]
        res["train_wall_s"] = round(time.time() - t0, 1)
        res["peak_vram_gb"] = round(
            torch.cuda.max_memory_allocated() / 2**30, 3)
        log(f"[{arm}] DONE final {final} avg {res['final_avg_acc']} "
            f"forgetting {res['avg_forgetting']} wall {res['train_wall_s']}s")
        return res

    results = {"seed": SEED, "model": model_id, "n_entities": N_ENT,
               "n_tasks": N_TASKS, "batch": BATCH,
               "target_acc": TARGET_ACC, "max_steps_task": MAX_STEPS_TASK,
               "ia3_params": ia3_params_n, "lora_params": lora_params_n,
               "lora_r": LORA_R, "label_agreement": corr, "arms": {}}
    write_progress({"stage": "start", "results": results})

    arms_plan = [("seq_ia3", "ia3", IA3_LR, None, True),
                 ("ewc_ia3", "ia3", IA3_LR, EWC_LAMBDA, False),
                 ("seq_lora", "lora", LORA_LR, None, True)]
    for arm, mode, lr, lam, geo in arms_plan:
        try:
            results["arms"][arm] = run_arm(arm, mode, lr, lam, geo)
        except Exception as e:
            import traceback; traceback.print_exc()
            results["arms"][arm] = {"arm": arm,
                                    "error": f"{type(e).__name__}: {e}"}
            log(f"[{arm}] FAILED {e}")
        write_progress({"stage": f"{arm}_done", "results": results})
        with open(RESULTS_JSON, "w") as f:
            json.dump(results, f, indent=1)

    # optional lambda sensitivity arm (pre-registered rule)
    try:
        seq = results["arms"].get("seq_ia3", {})
        ewc = results["arms"].get("ewc_ia3", {})
        gain = ewc.get("final_avg_acc", 0) - seq.get("final_avg_acc", 0)
        if gain <= 0.01 and time.time() - START < OPTIONAL_DEADLINE_S \
                and "error" not in seq and "error" not in ewc:
            log(f"optional arm: lambda30 gain {gain:.4f} <= 0.01, "
                f"running ewc_ia3_l300")
            results["arms"]["ewc_ia3_l300"] = run_arm(
                "ewc_ia3_l300", "ia3", IA3_LR, 300.0, False)
        else:
            log(f"optional arm skipped: gain {gain:.4f}, "
                f"elapsed {time.time()-START:.0f}s")
    except Exception as e:
        import traceback; traceback.print_exc()
        results["arms"]["ewc_ia3_l300"] = {"error": f"{type(e).__name__}: {e}"}

    # -------------------------------------------------------------- verdict
    def ok(arm):
        a = results["arms"].get(arm, {})
        return "error" not in a and "final_avg_acc" in a

    if all(ok(a) for a in ("seq_ia3", "ewc_ia3", "seq_lora")):
        s, e, l = (results["arms"][a] for a in
                   ("seq_ia3", "ewc_ia3", "seq_lora"))
        imm = [sum(a["immediate_acc"]) / N_TASKS for a in (s, e, l)]
        results["immediate_acc_avg"] = [round(x, 4) for x in imm]
        claim_geo = s["avg_forgetting"] < l["avg_forgetting"]
        claim_ewc = e["final_avg_acc"] > s["final_avg_acc"]
        results["checks"] = {
            "learned_immediate_ge_0.85": all(x >= 0.85 for x in imm),
            "seq_ia3_forgets_less_than_lora": claim_geo,
            "ewc_ia3_final_gt_seq_ia3": claim_ewc,
            "forgetting_gap_lora_minus_ia3_pp":
                round(100 * (l["avg_forgetting"] - s["avg_forgetting"]), 2),
            "ewc_gain_pp":
                round(100 * (e["final_avg_acc"] - s["final_avg_acc"]), 2),
        }
        if min(imm) < 0.70 or max(s["avg_forgetting"],
                                  l["avg_forgetting"],
                                  e["avg_forgetting"]) < 0.02:
            verdict = "INCONCLUSIVE"
        elif all(x >= 0.85 for x in imm) and claim_geo and claim_ewc:
            verdict = "SUPPORTED"
        elif claim_geo != claim_ewc:
            verdict = "PARTIAL"
        elif not claim_geo and not claim_ewc:
            verdict = "NEGATIVE"
        else:
            verdict = "PARTIAL"
        results["verdict"] = verdict
    else:
        results["verdict"] = "BLOCKED"
    results["total_wall_s"] = round(time.time() - START, 1)
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=1)
    log(f"VERDICT {results['verdict']} "
        f"{json.dumps(results.get('checks', {}))}")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
