#!/usr/bin/env python3
"""GaNsZO vs MeZO — arXiv 2612.07143 (Gauss-Newton step-sized ZO fine-tuning).

Paper mechanism (HTML full text): composite L(theta)=g(h(theta)), h = network
up to last hidden state, g = linear head + cross-entropy. Directional second
derivative sigma_tilde = z^T Hess(L) z; GaNsZO estimates only the
Gauss-Newton term: Delta_o = [h(theta+mu z)-h(theta)]/mu ~= J_h z,
sigma_hat = Delta_o^T Hess(g)(h) Delta_o via autodiff restricted to g
(g_h = dg/dh graph retained; phi = g_h . detach(Delta_o); u = dphi/dh;
sigma_hat = Delta_o^T u). 2 network forwards/iter, same forwards serve the
ZO gradient. EMA sigma <- (1-alpha) sigma + alpha sigma_hat, alpha=0.9
(weight on NEW estimate), sigma_0=1, no clipping/damping. ZO gradient
forward-difference g_hat=[(l_+-l)/mu] z, z~N(0,I) regenerated from seed
(MeZO-style). Update theta <- theta - (eta/sigma) g_hat, sigma updated the
same step before the parameter update. LoRA variant: mu=1e-2, (r,alpha)=
(8,16), eta in {1e-2,1e-3}; MeZO full-FT eta grid {1e-6,1e-7}; batch 16,
1024 train/512 val, 20K steps paper scale. Headline Llama3.1-8B 10-task AVG
MeZO 73.9 -> GaNsZO 76.0 (FO-Adam 80.9); up to 5x fewer forwards to same
train loss; step time ~MeZO, memory up to 43% below HiZOO.

ATTEMPT 1 (2026-12-07, ppoppo205, session ganszo-1207): Qwen3.5-9B NF4.
Forward measured 3.325 s (hybrid linear-attention reference-kernel
fallback) -> 8.85 s/ZO-step, 400-step arms = ~59 min each, est. total
>4 h; wrapper killed at 94 min with mezo_e5 unfinished. MeZO eta grid
{1e-4,1e-5} also underfit: val acc pinned at base 0.5039 through 400
steps (val loss 0.7353->0.7238 only), measured |dl| median ~0.66 so
per-coordinate updates ~7e-5 were ~10-30x too small. Attempt 1 = BLOCKED
(no fair test: speed + eta grid), session torn down, partial metrics kept
as ganszo_metrics_partial.csv.
ATTEMPT 2 (automatic fallback, standing rule): different model
Qwen3-8B (dense attention, no linear-attn fallback kernels), same account
ppoppo205 via --account (no double rotation), MeZO eta grid recalibrated
from attempt-1 measured |dl| to {2e-3,5e-4} (per-coordinate step
~1.3e-3/3.3e-4); GaNsZO etas stay paper LoRA grid {1e-2,1e-3}
(sigma O(0.25-2) estimated from attempt-1 dl puts eta/sigma in the same
effective range). ZO budget 45 min, steps clamp [500,1500], FO 200 steps.
Verdict rule unchanged. Attempt 2 first launch measured forward 3.03 s
even on dense Qwen3-8B (NF4 dequant-bound, not hybrid kernels; base val
0.5078) -> 500-step clamp implied 202 min ZO wall, so it was stopped
before any arm finished and relaunched with the budget actually binding:
200 ZO steps/arm, curve evals on a fixed 256-example val subset (full
512 at base and at each arm's final point), FO 100 steps. Equal budget
across arms preserved.

Test (shrink the EXPERIMENT, never the model):
Qwen3-8B NF4 frozen backbone (attempt-2 fallback model).
Trainable theta = manual LoRA r=8/alpha=16 (paper LoRA variant) on
q/v/gate/down proj of the LAST 6 layers only (bounded site set: all-layer
~10M-dim ZO at our step budget risks underfitting both arms equally ->
INCONCLUSIVE; last layers are also where the GN head approximation is most
direct). B init 0, A random, identical init/data-order/z-seeds across arms.
Composite split faithful to paper: h = last hidden state at answer position
(captured at lm_head input), g = lm_head rows for answer tokens A/B + CE
over 2 classes; sigma_hat autodiff ONLY through g. sigma_hat>=0 (PSD)
checked/logged; sigma trajectory stats recorded.
Task: binary A/B, 1024 train / 512 val (paper sizes), batch 16. Prompt
carries a random entity name + 4 binary markers; label = majority of first
3 markers (4th is a distractor), answer A/B. Train/val entity names are
disjoint (held-out names; marker combos shared by design, 16 combos).
Base model expected near chance; FO-Adam LoRA arm is the learnability
ceiling reference.
Arms, equal ZO step budget (budget set by a measured forward-time probe at
start, targeting ~60 min of ZO forwards, steps/arm clamped [400,1500],
identical for all ZO arms; eval every ~steps/6):
  mezo_e4     MeZO eta=1e-4
  mezo_e5     MeZO eta=1e-5
  ganszo_e2   GaNsZO alpha=0.9 eta=1e-2 (paper LoRA grid)
  ganszo_e3   GaNsZO alpha=0.9 eta=1e-3 (paper LoRA grid)
  fo_adam     FO-Adam LoRA lr=2e-4, 250 steps (ceiling reference)
MeZO eta justification: paper MeZO grid {1e-6,1e-7} is full-FT (theta =
8B weights, mu=1e-3); LoRA theta scale differs (A~N(0,1/din), B from 0,
mu=1e-2), so per-coordinate ZO update eta*(dl/mu) needs eta ~1e-5..1e-4
to move LoRA coordinates ~1e-4/step like the FO reference. GaNsZO etas are
the paper LoRA grid verbatim; eta/sigma lands in the same effective range
if sigma is O(10..1000). Best-on-val per method reported like the paper;
ALL grid results reported, no cherry-picking.
Numerical guard (only deviation from Algorithm 1, pre-registered): if
sigma or loss is non-finite or sigma<=1e-6, skip that step's parameter
update and count the guard hit (paper has no clipping; this only prevents
division blow-up). No other clipping/damping.
Measured per arm: val acc + train-loss (running mean of unperturbed loss,
last 50 steps) at eval points, final val acc, forwards-to-target (2*step
at first eval point reaching MeZO-best final train loss), peak VRAM
(reset per arm), sec/step, sigma stats (GaNsZO), mean update norm.

Pre-registered verdict:
  SUPPORTED    (GaNsZO-best final val acc > MeZO-best by >=1pp OR
               GaNsZO-best reaches MeZO-best final train loss in <=70%
               of MeZO-best forwards) AND GaNsZO-best peak VRAM within
               ~10% of MeZO-best AND both best arms > chance+10pp
  INCONCLUSIVE either best arm <= chance+10pp (underfit), or arms errored
  NEGATIVE     GaNsZO worse on BOTH acc and forwards-to-target
  PARTIAL      exactly one directional claim holds (incl. memory claim
               failing while a directional claim holds)

Stack: transformers==5.20.2, bitsandbytes, accelerate; pip uninstall torchao.
Writes /content/ganszo_metrics.csv, /content/ganszo_results.json,
/content/ganszo_progress.json incrementally. Prints TRAIN_DONE last.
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
METRICS_CSV = "/content/ganszo_metrics.csv"
RESULTS_JSON = "/content/ganszo_results.json"
PROGRESS_JSON = "/content/ganszo_progress.json"

SEED = 20261207
N_TRAIN, N_VAL = 1024, 512
BATCH = 16
MU = 1e-2                 # paper LoRA variant
LORA_R, LORA_ALPHA = 8, 16
LAST_N_LAYERS = 6
ALPHA_EMA = 0.9           # weight on NEW sigma_hat (paper default)
FO_STEPS, FO_LR = 100, 2e-4
ZO_BUDGET_S = 45 * 60     # target wall for all ZO forwards
STEPS_MIN, STEPS_MAX = 200, 200
HEADER = ["kind", "arm", "step", "train_loss", "val_acc", "val_loss",
          "sigma", "sigma_hat", "update_norm", "peak_vram_gb", "wall_s",
          "notes"]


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


def write_results(obj):
    with open(RESULTS_JSON, "w") as f:
        json.dump(obj, f, indent=1, default=str)


# ------------------------------------------------------------------- data
def gen_names(rng, n, exclude=()):
    cons, vow = "bcdfgklmnprstvz", "aeiou"
    names = set(exclude)
    out = []
    while len(out) < n:
        syl = rng.choice([3, 3, 4])
        name = "".join(rng.choice(cons) + rng.choice(vow)
                       for _ in range(syl)).capitalize()
        if name not in names:
            names.add(name)
            out.append(name)
    return out


def gen_split(rng, names):
    rows = []
    for name in names:
        m = [rng.randint(0, 1) for _ in range(4)]
        label = 1 if sum(m[:3]) >= 2 else 0     # majority of 3, m4 distractor
        rows.append((name, m, label))
    return rows


def prompt(name, m):
    return (f"Record {name}: alpha={m[0]} beta={m[1]} gamma={m[2]} "
            f"delta={m[3]}. Answer:")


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
    # balanced-ish splits: resample markers until label balance within 2%
    def balanced_split(names):
        for attempt in range(200):
            r = random.Random(SEED + 500 + attempt + len(names))
            rows = gen_split(r, names)
            frac = sum(x[2] for x in rows) / len(rows)
            if abs(frac - 0.5) <= 0.02:
                return rows, frac
        return rows, frac

    train_names = gen_names(rng, N_TRAIN)
    val_names = gen_names(rng, N_VAL, exclude=train_names)
    train_rows, train_frac = balanced_split(train_names)
    val_rows, val_frac = balanced_split(val_names)
    log(f"data train {len(train_rows)} pos {train_frac:.3f} "
        f"val {len(val_rows)} pos {val_frac:.3f} ex {prompt(*train_rows[0][:2])} "
        f"label {train_rows[0][2]}")
    # fixed data order, identical across arms (stream of batch index lists)
    stream = []
    r_ord = random.Random(SEED + 100)
    while len(stream) < STEPS_MAX * BATCH:
        epoch = list(range(N_TRAIN))
        r_ord.shuffle(epoch)
        stream.extend(epoch)

    # ------------------------------------------------------------ load model
    model = tok = None
    model_id = None
    for cand in ["Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B"]:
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
    model.eval()
    log(f"loaded {model_id}, VRAM alloc "
        f"{torch.cuda.memory_allocated()/2**30:.2f} GB")

    ans_ids = []
    for s in [" A", " B"]:
        ids = tok(s, add_special_tokens=False)["input_ids"]
        ans_ids.append(ids[-1] if len(ids) == 1 else
                       tok(s.strip(), add_special_tokens=False)["input_ids"][-1])
    log(f"answer token ids {ans_ids} {[tok.decode([i]) for i in ans_ids]}")

    train_ids = [tok(prompt(n, m), add_special_tokens=False)["input_ids"]
                 for n, m, _ in train_rows]
    val_ids = [tok(prompt(n, m), add_special_tokens=False)["input_ids"]
               for n, m, _ in val_rows]
    FIXED_LEN = max(len(x) for x in train_ids + val_ids)
    log(f"prompt len fixed {FIXED_LEN}")

    def collate(id_lists, idxs):
        pad = tok.pad_token_id
        input_ids, attn = [], []
        for i in idxs:
            r = id_lists[i]
            p = FIXED_LEN - len(r)          # left pad: last pos = prompt end
            input_ids.append([pad] * p + r)
            attn.append([0] * p + [1] * len(r))
        return (torch.tensor(input_ids, device="cuda"),
                torch.tensor(attn, device="cuda"))

    # lm_head: capture h (input to lm_head, last position) via pre-hook
    lm_head = model.get_output_embeddings()
    W2 = lm_head.weight.detach()[ans_ids].float()        # [2, H]
    b2 = (lm_head.bias.detach()[ans_ids].float()
          if getattr(lm_head, "bias", None) is not None else None)
    captured = {}

    def lm_pre_hook(mod, args):
        captured["h"] = args[0][:, -1, :]                # [B, H]
        return args

    lm_head.register_forward_pre_hook(lm_pre_hook)

    # ------------------------------------------------------- LoRA site set
    def layer_idx(name):
        parts = name.split(".")
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                return int(parts[i + 1])
        return None

    all_sites = []
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        li = layer_idx(name)
        if leaf in ("q_proj", "v_proj", "gate_proj", "down_proj") \
                and hasattr(mod, "in_features") and li is not None:
            all_sites.append((li, name, mod, mod.in_features, mod.out_features))
    max_layer = max(s[0] for s in all_sites)
    sites = [s for s in all_sites if s[0] > max_layer - LAST_N_LAYERS]
    sites.sort(key=lambda s: (s[0], s[1]))
    log(f"LoRA sites {len(sites)} of {len(all_sites)} "
        f"(layers {sorted(set(s[0] for s in sites))} of 0..{max_layer})")
    for li, name, mod, din, dout in sites:
        log(f"  site L{li} {name} {din}->{dout}")

    class LoRA:
        """Manual LoRA, hooks add (alpha/r) B A x. Theta = [A..., B...]."""
        def __init__(self):
            self.enabled = False
            self.A, self.B = [], []
            self.reset()
            for j, (li, name, mod, din, dout) in enumerate(sites):
                mod.register_forward_hook(self._hook(j))

        def reset(self):
            g = torch.Generator(device="cuda").manual_seed(SEED)
            self.A = [torch.randn(LORA_R, din, device="cuda", generator=g,
                                  dtype=torch.float32) / math.sqrt(din)
                      for _, _, _, din, _ in sites]
            self.B = [torch.zeros(dout, LORA_R, device="cuda",
                                  dtype=torch.float32)
                      for _, _, _, _, dout in sites]
            for p in self.A + self.B:
                p.requires_grad_(True)

        def theta(self):
            return self.A + self.B

        def _hook(self, j):
            def hook(mod, inp, out):
                if not self.enabled:
                    return out
                x = inp[0].float()
                delta = (x @ self.A[j].t() @ self.B[j].t()) \
                    * (LORA_ALPHA / LORA_R)
                return out + delta.to(out.dtype)
            return hook

    lora = LoRA()
    theta_n = sum(p.numel() for p in lora.theta())
    log(f"LoRA theta params {theta_n} ({theta_n/1e6:.3f}M)")

    # ------------------------------------------------------------- forwards
    def forward_h_loss(id_lists, rows, idxs):
        """One forward; returns (h [B,H] float detached, mean CE over A/B)."""
        ids, attn = collate(id_lists, idxs)
        with torch.no_grad():
            model(input_ids=ids, attention_mask=attn)
        h = captured["h"].detach().float()
        logits2 = h @ W2.t() + (b2 if b2 is not None else 0.0)
        tgt = torch.tensor([rows[i][2] for i in idxs], device="cuda")
        loss = F.cross_entropy(logits2, tgt)
        return h, float(loss), tgt

    @torch.no_grad()
    def eval_val(limit=N_VAL):
        correct, loss_sum = 0, 0.0
        for i in range(0, limit, 32):
            idxs = list(range(i, min(i + 32, limit)))
            h, _, tgt = forward_h_loss(val_ids, val_rows, idxs)
            logits2 = h @ W2.t() + (b2 if b2 is not None else 0.0)
            correct += int((logits2.argmax(-1) == tgt).sum())
            loss_sum += float(F.cross_entropy(logits2, tgt, reduction="sum"))
        return correct / limit, loss_sum / limit

    def sigma_hat_fn(h, delta_o, tgt):
        """GN quadratic form via autodiff restricted to g (paper recipe).
        h, delta_o: [B,H] float. Returns sigma_hat (float, >=0 in exact math)."""
        h_leaf = h.detach().clone().requires_grad_(True)
        logits2 = h_leaf @ W2.t() + (b2 if b2 is not None else 0.0)
        loss_g = F.cross_entropy(logits2, tgt)          # mean over batch
        g_h = torch.autograd.grad(loss_g, h_leaf, create_graph=True)[0]
        phi = (g_h * delta_o.detach()).sum()
        u = torch.autograd.grad(phi, h_leaf)[0]
        return float((delta_o.detach() * u.detach()).sum())

    def draw_z(step):
        """Regenerate z for this step (MeZO seed trick), same across arms."""
        g = torch.Generator(device="cuda").manual_seed(SEED + 777000 + step)
        return [torch.randn(p.shape, device="cuda", generator=g,
                            dtype=torch.float32) for p in lora.theta()]

    # ---------------------------------------------------- base + time probe
    lora.enabled = False
    base_acc, base_loss = eval_val()
    log(f"BASE val acc {base_acc:.4f} loss {base_loss:.4f}")
    lora.enabled = True
    probe_idxs = stream[:BATCH]
    t0 = time.time()
    for _ in range(6):
        forward_h_loss(train_ids, train_rows, probe_idxs)
    sec_fwd = (time.time() - t0) / 6
    steps = int(ZO_BUDGET_S / (4 * 2 * sec_fwd))
    steps = max(STEPS_MIN, min(STEPS_MAX, steps // 50 * 50))
    eval_every = max(50, steps // 6 // 50 * 50)
    log(f"forward {sec_fwd:.3f}s -> ZO steps/arm {steps} "
        f"eval_every {eval_every} est ZO wall {4*2*steps*sec_fwd/60:.1f} min")

    results = {"seed": SEED, "model": model_id, "n_train": N_TRAIN,
               "n_val": N_VAL, "batch": BATCH, "mu": MU, "lora_r": LORA_R,
               "lora_alpha": LORA_ALPHA, "last_n_layers": LAST_N_LAYERS,
               "theta_params": theta_n, "n_sites": len(sites),
               "site_layers": sorted(set(s[0] for s in sites)),
               "base_val_acc": round(base_acc, 4),
               "base_val_loss": round(base_loss, 4),
               "train_pos_frac": round(train_frac, 4),
               "val_pos_frac": round(val_frac, 4),
               "sec_per_forward_probe": round(sec_fwd, 3),
               "zo_steps_per_arm": steps, "eval_every": eval_every,
               "arms": {}}
    write_progress({"stage": "start", "results": results})
    write_results(results)

    # ------------------------------------------------------------- ZO arm
    def run_zo(arm, method, eta):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        lora.reset()
        lora.enabled = True
        sigma = 1.0
        sigma_hats, sigmas, upd_norms = [], [], []
        guard_hits = 0
        recent_losses = []
        curve = []
        acc0, vloss0 = eval_val()
        curve.append({"step": 0, "val_acc": round(acc0, 4),
                      "val_loss": round(vloss0, 4), "train_loss": None})
        log(f"[{arm}] start val acc {acc0:.4f}")
        t_arm = time.time()
        for step in range(1, steps + 1):
            idxs = stream[(step - 1) * BATCH: step * BATCH]
            h, loss, tgt = forward_h_loss(train_ids, train_rows, idxs)
            # perturb theta += mu z
            z = draw_z(step)
            with torch.no_grad():
                for p, zi in zip(lora.theta(), z):
                    p.add_(MU * zi)
            h_plus, loss_plus, _ = forward_h_loss(train_ids, train_rows, idxs)
            with torch.no_grad():
                for p, zi in zip(lora.theta(), z):
                    p.sub_(MU * zi)
            recent_losses.append(loss)
            dl = (loss_plus - loss) / MU
            if method == "ganszo":
                delta_o = (h_plus - h) / MU
                s_hat = sigma_hat_fn(h, delta_o, tgt)
                sigma_hats.append(s_hat)
                sigma = (1 - ALPHA_EMA) * sigma + ALPHA_EMA * s_hat
                sigmas.append(sigma)
                denom = sigma
            else:
                s_hat, denom = None, 1.0
            if not (math.isfinite(dl) and math.isfinite(denom)) \
                    or denom <= 1e-6:
                guard_hits += 1
            else:
                coef = eta / denom * dl
                with torch.no_grad():
                    for p, zi in zip(lora.theta(), z):
                        p.sub_(coef * zi)
                upd_norms.append(abs(coef) * math.sqrt(theta_n))
            del z
            if step % eval_every == 0 or step == steps:
                acc, vloss = eval_val(N_VAL if step == steps else 256)
                tl = sum(recent_losses[-50:]) / len(recent_losses[-50:])
                curve.append({"step": step, "val_acc": round(acc, 4),
                              "val_loss": round(vloss, 4),
                              "train_loss": round(tl, 4)})
                log(f"[{arm}] step {step} val {acc:.4f} train_loss {tl:.4f} "
                    f"sigma {sigma if method=='ganszo' else float('nan'):.4g} "
                    f"guard {guard_hits}")
                append_metric({"kind": "eval", "arm": arm, "step": step,
                               "train_loss": round(tl, 4),
                               "val_acc": round(acc, 4),
                               "val_loss": round(vloss, 4),
                               "sigma": round(sigma, 6) if method == "ganszo" else "",
                               "sigma_hat": round(sigma_hats[-1], 6) if sigma_hats else "",
                               "update_norm": round(upd_norms[-1], 6) if upd_norms else "",
                               "wall_s": round(time.time() - START, 1)})
                write_progress({"stage": f"{arm}_{step}", "curve": curve})
        wall = time.time() - t_arm
        res = {"arm": arm, "method": method, "eta": eta, "steps": steps,
               "curve": curve, "final_val_acc": curve[-1]["val_acc"],
               "final_train_loss": curve[-1]["train_loss"],
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
               "wall_s": round(wall, 1),
               "sec_per_step": round(wall / steps, 3),
               "guard_hits": guard_hits,
               "mean_update_norm": round(sum(upd_norms) / max(len(upd_norms), 1), 6)}
        if method == "ganszo":
            sh = sorted(sigma_hats)
            res["sigma_stats"] = {
                "sigma_hat_min": sh[0], "sigma_hat_median": sh[len(sh) // 2],
                "sigma_hat_max": sh[-1],
                "sigma_hat_mean": sum(sh) / len(sh),
                "sigma_hat_negative_count": sum(1 for x in sh if x < 0),
                "sigma_final": sigmas[-1],
                "sigma_median": sorted(sigmas)[len(sigmas) // 2]}
        log(f"[{arm}] DONE final val {res['final_val_acc']} "
            f"train_loss {res['final_train_loss']} peak {res['peak_vram_gb']}GB "
            f"{res['sec_per_step']}s/step")
        return res

    def run_fo():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        lora.reset()
        lora.enabled = True
        model.train()
        opt = torch.optim.AdamW(lora.theta(), lr=FO_LR, weight_decay=0.0)
        curve = []
        acc0, vloss0 = eval_val()
        curve.append({"step": 0, "val_acc": round(acc0, 4),
                      "val_loss": round(vloss0, 4), "train_loss": None})
        recent = []
        t_arm = time.time()
        for step in range(1, FO_STEPS + 1):
            idxs = stream[(step - 1) * BATCH: step * BATCH]
            ids, attn = collate(train_ids, idxs)
            model(input_ids=ids, attention_mask=attn)
            h = captured["h"].float()
            logits2 = h @ W2.t() + (b2 if b2 is not None else 0.0)
            tgt = torch.tensor([train_rows[i][2] for i in idxs], device="cuda")
            loss = F.cross_entropy(logits2, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora.theta(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            recent.append(float(loss.detach()))
            if step % 50 == 0 or step == FO_STEPS:
                model.eval()
                acc, vloss = eval_val(N_VAL if step == FO_STEPS else 256)
                model.train()
                tl = sum(recent[-50:]) / len(recent[-50:])
                curve.append({"step": step, "val_acc": round(acc, 4),
                              "val_loss": round(vloss, 4),
                              "train_loss": round(tl, 4)})
                log(f"[fo_adam] step {step} val {acc:.4f} train_loss {tl:.4f}")
                append_metric({"kind": "eval", "arm": "fo_adam", "step": step,
                               "train_loss": round(tl, 4),
                               "val_acc": round(acc, 4),
                               "val_loss": round(vloss, 4),
                               "wall_s": round(time.time() - START, 1)})
        model.eval()
        wall = time.time() - t_arm
        res = {"arm": "fo_adam", "method": "fo_adam", "lr": FO_LR,
               "steps": FO_STEPS, "curve": curve,
               "final_val_acc": curve[-1]["val_acc"],
               "final_train_loss": curve[-1]["train_loss"],
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
               "wall_s": round(wall, 1),
               "sec_per_step": round(wall / FO_STEPS, 3)}
        log(f"[fo_adam] DONE final val {res['final_val_acc']} "
            f"peak {res['peak_vram_gb']}GB {res['sec_per_step']}s/step")
        return res

    arms_plan = [("mezo_2e3", "mezo", 2e-3), ("mezo_5e4", "mezo", 5e-4),
                 ("ganszo_e2", "ganszo", 1e-2), ("ganszo_e3", "ganszo", 1e-3)]
    for arm, method, eta in arms_plan:
        try:
            results["arms"][arm] = run_zo(arm, method, eta)
        except Exception as e:
            import traceback; traceback.print_exc()
            results["arms"][arm] = {"arm": arm, "error": f"{type(e).__name__}: {e}"}
            log(f"[{arm}] FAILED {e}")
        write_progress({"stage": f"{arm}_done", "results": results})
        write_results(results)
    try:
        results["arms"]["fo_adam"] = run_fo()
    except Exception as e:
        import traceback; traceback.print_exc()
        results["arms"]["fo_adam"] = {"arm": "fo_adam",
                                      "error": f"{type(e).__name__}: {e}"}
        log(f"[fo_adam] FAILED {e}")
    write_results(results)

    # -------------------------------------------------------------- verdict
    def ok(arm):
        a = results["arms"].get(arm, {})
        return "error" not in a and "final_val_acc" in a

    if all(ok(a) for a in ("mezo_2e3", "mezo_5e4", "ganszo_e2", "ganszo_e3")):
        mezo_best = max((results["arms"][a] for a in ("mezo_2e3", "mezo_5e4")),
                        key=lambda a: a["final_val_acc"])
        gan_best = max((results["arms"][a] for a in ("ganszo_e2", "ganszo_e3")),
                       key=lambda a: a["final_val_acc"])
        target = mezo_best["final_train_loss"]

        def forwards_to_target(arm_res):
            for pt in arm_res["curve"]:
                if pt["train_loss"] is not None and pt["train_loss"] <= target:
                    return 2 * pt["step"]
            return None

        fwd_mezo = forwards_to_target(mezo_best)
        fwd_gan = forwards_to_target(gan_best)
        acc_gain_pp = 100 * (gan_best["final_val_acc"]
                             - mezo_best["final_val_acc"])
        claim_acc = acc_gain_pp >= 1.0
        claim_fwd = (fwd_gan is not None and fwd_mezo is not None
                     and fwd_gan <= 0.70 * fwd_mezo)
        claim_mem = gan_best["peak_vram_gb"] <= 1.10 * mezo_best["peak_vram_gb"]
        both_learned = (mezo_best["final_val_acc"] > 0.60
                        and gan_best["final_val_acc"] > 0.60)
        results["checks"] = {
            "mezo_best_arm": mezo_best["arm"],
            "ganszo_best_arm": gan_best["arm"],
            "acc_gain_pp": round(acc_gain_pp, 2),
            "target_train_loss": target,
            "forwards_to_target_mezo_best": fwd_mezo,
            "forwards_to_target_ganszo_best": fwd_gan,
            "claim_acc_ge_1pp": claim_acc,
            "claim_forwards_le_70pct": claim_fwd,
            "claim_memory_within_10pct": claim_mem,
            "both_above_chance_plus_10pp": both_learned,
        }
        if not both_learned:
            verdict = "INCONCLUSIVE"
        elif (claim_acc or claim_fwd) and claim_mem:
            verdict = "SUPPORTED"
        elif not claim_acc and not claim_fwd:
            # worse on both? acc strictly lower and forwards not better
            verdict = "NEGATIVE" if acc_gain_pp < 0 else "PARTIAL"
        else:
            verdict = "PARTIAL"
        results["verdict"] = verdict
    else:
        results["verdict"] = "BLOCKED"
    results["total_wall_s"] = round(time.time() - START, 1)
    write_results(results)
    log(f"VERDICT {results['verdict']} {json.dumps(results.get('checks', {}))}")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
