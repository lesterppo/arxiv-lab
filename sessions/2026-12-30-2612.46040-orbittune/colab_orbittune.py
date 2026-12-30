#!/usr/bin/env python3
"""OrbitTune (arXiv:2612.46040) bounded Colab T4 training-track test. See PREREG.md.

Two arms, same manual-LoRA init/seed/examples/order/steps; only training views differ:
  standard = identity view only
  orbit    = 25% identity + 75% combined equivalent view (feature-order perm +
             per-feature positive affine rescale + label-ID perm), applied
             consistently to context+query+target, decoded before loss/metrics.
Env: MODEL (default Qwen/Qwen3.5-9B), N_TRAIN, N_HELD, STEPS, BATCH, LR, DRY=1.
Writes /content/orbittune_metrics.csv (incremental) + /content/orbittune_results.json.
Prints TRAIN_DONE as the very last line.
"""
import os, json, csv, math, random, subprocess, sys, zlib

MODEL = os.environ.get("MODEL", "Qwen/Qwen3.5-9B")
N_TRAIN = int(os.environ.get("N_TRAIN", "256"))
N_HELD = int(os.environ.get("N_HELD", "200"))
STEPS = int(os.environ.get("STEPS", "48"))
BATCH = int(os.environ.get("BATCH", "16"))
LR = float(os.environ.get("LR", "2e-4"))
DRY = os.environ.get("DRY") == "1"
OUT = "/content" if os.path.isdir("/content") else "."
R, ALPHA = 16, 32
SCALING = ALPHA / R
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ARMS = ["standard", "orbit"]

# ---------- synthetic tabular task (fixed; Bayes acc ~0.84, NLL ~0.38) ----------
MEANS = [[-1.1, 0.6, 0.0, 0.4], [0.9, -0.7, 0.8, -0.3], [0.1, 1.0, -0.9, 0.9]]
COV0 = [[1, .3, 0, .1], [.3, 1, .2, 0], [0, .2, 1, .3], [.1, 0, .3, 1.]]

def gen(n, rng):
    import numpy as np
    y = rng.integers(0, 3, n)
    X = np.zeros((n, 4))
    for k in range(3):
        m = y == k
        cov = np.array(COV0) * (0.8 + 0.25 * k)
        X[m] = rng.multivariate_normal(MEANS[k], cov, int(m.sum()))
    return X, y

def build_data():
    import numpy as np
    rng = np.random.default_rng(20261230)
    Xtr, ytr = gen(N_TRAIN, rng)
    Xhe, yhe = gen(N_HELD, rng)
    # 8 context sets, 12 rows each (4/class), separate draw
    contexts = []
    for _ in range(8):
        rows = []
        for k in range(3):
            cov = np.array(COV0) * (0.8 + 0.25 * k)
            pts = rng.multivariate_normal(MEANS[k], cov, 4)
            rows += [(pts[i], k) for i in range(4)]
        rng.shuffle(rows)
        contexts.append(rows)
    train = [(Xtr[i], int(ytr[i]), i % 8) for i in range(N_TRAIN)]
    held = [(Xhe[i], int(yhe[i]), i % 8) for i in range(N_HELD)]
    return train, held, contexts

IDENTITY = {"perm": [0, 1, 2, 3], "a": [1.0] * 4, "b": [0.0] * 4, "lab": [0, 1, 2]}

def sample_view(rng, kind):
    """kind: identity|perm|scale|label|combined. lab[y] = displayed label id."""
    v = {"perm": [0, 1, 2, 3], "a": [1.0] * 4, "b": [0.0] * 4, "lab": [0, 1, 2]}
    if kind in ("perm", "combined"):
        v["perm"] = rng.sample([0, 1, 2, 3], 4)
    if kind in ("scale", "combined"):
        v["a"] = [math.exp(rng.uniform(-0.7, 0.7)) for _ in range(4)]
        v["b"] = [rng.uniform(-0.5, 0.5) for _ in range(4)]
    if kind in ("label", "combined"):
        v["lab"] = rng.sample([0, 1, 2], 3)
    return v

def render(x, ctx_rows, view):
    def fmt(row):
        vals = [view["a"][j] * row[j] + view["b"][j] for j in range(4)]
        return " ".join(f"{vals[j]:.2f}" for j in view["perm"])
    cols = " ".join(f"f{j}" for j in view["perm"])
    lines = [f"Tabular classification. Columns: {cols}. Rows are values -> class.",
             "Context:"]
    for cx, cy in ctx_rows:
        lines.append(f"{fmt(cx)} -> {view['lab'][cy]}")
    lines.append(f"Query: {fmt(x)} -> ")
    return "\n".join(lines)

ROWS = []
RESULTS = {"model": MODEL, "n_train": N_TRAIN, "n_held": N_HELD, "steps_per_arm": STEPS,
           "batch": BATCH, "lr": LR, "lora_r": R, "lora_alpha": ALPHA, "evals": {}}

def flush():
    if ROWS:
        with open(f"{OUT}/orbittune_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
            w.writeheader(); w.writerows(ROWS)
    with open(f"{OUT}/orbittune_results.json", "w") as f:
        json.dump(RESULTS, f, indent=1)

def metrics(probs, gold):
    """probs: list of [p0,p1,p2] decoded to original coordinates."""
    n = len(gold)
    acc = sum(1 for p, g in zip(probs, gold) if max(range(3), key=lambda c: p[c]) == g) / n
    nll = -sum(math.log(max(p[g], 1e-12)) for p, g in zip(probs, gold)) / n
    conf = [max(p) for p in probs]
    correct = [1.0 if max(range(3), key=lambda c: p[c]) == g else 0.0
               for p, g in zip(probs, gold)]
    def ece(bins):
        tot = 0.0
        for b in range(bins):
            lo, hi = b / bins, (b + 1) / bins
            idx = [i for i in range(n) if lo <= conf[i] < hi or (b == bins - 1 and conf[i] == 1.0)]
            if idx:
                tot += len(idx) / n * abs(sum(correct[i] for i in idx) / len(idx)
                                          - sum(conf[i] for i in idx) / len(idx))
        return tot
    return {"n": n, "acc": round(acc, 4), "nll": round(nll, 4),
            "ece10": round(ece(10), 4), "ece15": round(ece(15), 4),
            "mean_conf": round(sum(conf) / n, 4)}

def main():
    train, held, contexts = build_data()
    # fixed held-out eval views, identical for base + both arms
    rng_eval = random.Random(424242)
    eval_views = {}
    for kind in ("perm", "scale", "label", "combined"):
        eval_views[kind] = [sample_view(rng_eval, kind) for _ in held]
    print(f"DATA train={len(train)} held={len(held)} contexts=8x12", flush=True)
    print("EXAMPLE identity prompt:\n" + render(train[0][0], contexts[train[0][2]], IDENTITY), flush=True)
    print("EXAMPLE combined prompt:\n" +
          render(train[0][0], contexts[train[0][2]], sample_view(random.Random(1), "combined")), flush=True)
    if DRY:
        print("DRY_OK"); return

    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "bitsandbytes", "accelerate"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    assert torch.cuda.is_available(), "no CUDA"
    print("torch", torch.__version__, "cuda", torch.cuda.get_device_name(0), "MODEL", MODEL, flush=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    label_ids = [tok.encode(c, add_special_tokens=False) for c in "012"]  # prompt ends "-> "
    assert all(len(x) == 1 for x in label_ids), label_ids
    label_ids = [x[0] for x in label_ids]
    RESULTS["label_token_ids"] = label_ids
    max_len = max(len(tok.encode(render(x, contexts[c], IDENTITY), add_special_tokens=False))
                  for x, _, c in train + held)
    RESULTS["max_prompt_tokens"] = max_len
    print("label_ids", label_ids, "max_prompt_tokens", max_len, flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 device_map="auto")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"model loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    targets = {}
    for name, mod in model.named_modules():
        if name.rsplit(".", 1)[-1] in TARGETS and hasattr(mod, "in_features"):
            targets[name] = mod
    assert len(targets) >= 50, len(targets)
    shapes = {n: (m.in_features, m.out_features) for n, m in targets.items()}
    RESULTS["lora_modules"] = len(targets)
    RESULTS["trainable_per_adapter"] = sum(R * (di + do) for di, do in shapes.values())
    print("target modules", len(targets), "trainable/adapter",
          RESULTS["trainable_per_adapter"], flush=True)

    def encode(prompts):
        seqs = [tok.encode(p, add_special_tokens=False) for p in prompts]
        maxlen = max(len(s) for s in seqs)
        pad = tok.pad_token_id
        input_ids, attn = [], []
        for s in seqs:
            off = maxlen - len(s)
            input_ids.append([pad] * off + s)
            attn.append([0] * off + [1] * len(s))
        return (torch.tensor(input_ids, device="cuda"),
                torch.tensor(attn, device="cuda"))

    def label_logits(prompts):
        # logits_to_keep=1 avoids materializing [batch, seq, 248k] logits
        # (attempt-2 OOM: .float() on full logits tried to allocate 9.89 GiB).
        outs = []
        for i in range(0, len(prompts), 8):
            ids, attn = encode(prompts[i:i + 8])
            try:
                lg = model(input_ids=ids, attention_mask=attn,
                           logits_to_keep=1).logits
            except TypeError:
                lg = model(input_ids=ids, attention_mask=attn).logits[:, -1:, :]
            outs.append(lg[:, -1, :].float()[:, label_ids])
        return torch.cat(outs, dim=0)  # cols = displayed label ids 0,1,2

    class Arm(nn.Module):
        def __init__(self, di, do, seed):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            a = torch.empty(R, di)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            self.A = nn.Parameter(a)
            self.B = nn.Parameter(torch.zeros(do, R))

    class AdapterLinear(nn.Module):
        def __init__(self, orig, di, do, seed):
            super().__init__()
            self.orig = orig
            self.in_features, self.out_features = di, do
            self.arms = nn.ModuleDict({a: Arm(di, do, seed) for a in ARMS})
            self.active = None

        def forward(self, x):
            y = self.orig(x)
            if self.active is None:
                return y
            arm = self.arms[self.active]
            delta = F.linear(F.linear(x.float(), arm.A), arm.B)
            return y + (SCALING * delta).to(y.dtype)

    wrappers = {}
    for name, mod in list(targets.items()):
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        di, do = shapes[name]
        seed = 60000 + (zlib.crc32(name.encode()) % 100000)
        wrap = AdapterLinear(mod, di, do, seed).cuda()
        setattr(parent, child, wrap)
        wrappers[name] = wrap
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    print(f"wrappers installed vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
    flush()

    def set_active(tag):
        for w in wrappers.values():
            w.active = tag

    @torch.no_grad()
    def evaluate(tag):
        set_active(None if tag == "base" else tag)
        model.eval()
        gold = [y for _, y, _ in held]
        per_view, decoded = {}, {}
        for kind in ("identity", "perm", "scale", "label", "combined"):
            probs = []
            for i in range(0, len(held), 32):
                chunk = held[i:i + 32]
                prompts, labs = [], []
                for j, (x, y, c) in enumerate(chunk):
                    v = IDENTITY if kind == "identity" else eval_views[kind][i + j]
                    prompts.append(render(x, contexts[c], v))
                    labs.append(v["lab"])
                ll = label_logits(prompts)
                p = F.softmax(ll, dim=-1).cpu().tolist()  # over displayed ids
                for row, lab in zip(p, labs):
                    probs.append([row[lab[0]], row[lab[1]], row[lab[2]]])  # decode
            decoded[kind] = probs
            per_view[kind] = metrics(probs, gold)
            ROWS.append({"stage": tag, "view": kind, **per_view[kind]})
            print("EVAL", tag, kind, json.dumps(per_view[kind]), flush=True)
        id_pred = [max(range(3), key=lambda c: p[c]) for p in decoded["identity"]]
        agree = []
        for kind in ("perm", "scale", "label", "combined"):
            pred = [max(range(3), key=lambda c: p[c]) for p in decoded[kind]]
            agree.append(sum(1 for a, b in zip(id_pred, pred) if a == b) / len(held))
        consistency = round(sum(agree) / len(agree), 4)
        RESULTS["evals"][tag] = {"views": per_view, "consistency": consistency,
                                 "agreement_by_view": dict(zip(
                                     ("perm", "scale", "label", "combined"),
                                     [round(a, 4) for a in agree]))}
        print("CONSISTENCY", tag, consistency, RESULTS["evals"][tag]["agreement_by_view"],
              flush=True)
        flush()
        return RESULTS["evals"][tag]

    evaluate("base")

    # training batches: identical example order for both arms
    rng_order = random.Random(777)
    order = []
    while len(order) < STEPS * BATCH:
        idx = list(range(N_TRAIN)); rng_order.shuffle(idx); order += idx
    order = order[:STEPS * BATCH]
    batches = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]

    RESULTS["losses"] = {}
    for arm in ARMS:
        set_active(arm)
        model.train()
        params = [p for w in wrappers.values() for p in w.arms[arm].parameters()]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        rng_view = random.Random(31337)  # same view stream shape; standard ignores it
        losses = []
        for step, batch_idx in enumerate(batches):
            opt.zero_grad()
            prompts, targets_disp = [], []
            for i in batch_idx:
                x, y, c = train[i]
                if arm == "orbit" and rng_view.random() >= 0.25:
                    v = sample_view(rng_view, "combined")
                else:
                    if arm == "orbit":
                        rng_view.random()
                    v = IDENTITY
                prompts.append(render(x, contexts[c], v))
                targets_disp.append(v["lab"][y])
            ll = label_logits(prompts)
            loss = F.cross_entropy(ll, torch.tensor(targets_disp, device="cuda"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for g in opt.param_groups:
                g["lr"] = LR * min(1.0, (step + 1) / 3)
            opt.step()
            losses.append(round(float(loss), 4))
            if (step + 1) % 12 == 0:
                print(f"TRAIN {arm} step {step+1}/{STEPS} loss "
                      f"{sum(losses[-12:])/len(losses[-12:]):.4f}", flush=True)
        RESULTS["losses"][arm] = losses
        print(f"TRAIN {arm} done loss_first6={sum(losses[:6])/6:.4f} "
              f"loss_last6={sum(losses[-6:])/6:.4f}", flush=True)
        flush()
        evaluate(arm)

    b = RESULTS["evals"]["base"]["views"]["identity"]
    s = RESULTS["evals"]["standard"]
    o = RESULTS["evals"]["orbit"]
    si, oi = s["views"]["identity"], o["views"]["identity"]
    crit = {
        "C1_learnability": bool(0.55 <= si["acc"] <= 0.95 and 0.55 <= oi["acc"] <= 0.95
                                and si["acc"] >= b["acc"] + 0.05
                                and oi["acc"] >= b["acc"] + 0.05),
        "C2_nll": bool(oi["nll"] <= si["nll"] - 0.02),
        "C3_ece": bool(oi["ece10"] <= si["ece10"] - 0.01),
        "C4_consistency": bool(o["consistency"] >= s["consistency"] + 0.05
                               and o["views"]["combined"]["nll"] < s["views"]["combined"]["nll"]),
        "C5_acc_noninferior": bool(oi["acc"] >= si["acc"] - 0.03),
    }
    if not crit["C1_learnability"]:
        verdict = "INCONCLUSIVE"
    elif crit["C4_consistency"] and crit["C5_acc_noninferior"] and (crit["C2_nll"] or crit["C3_ece"]):
        verdict = "SUPPORTED"
    elif (not crit["C2_nll"]) and (not crit["C3_ece"]) and (not crit["C4_consistency"]) \
            and oi["nll"] > si["nll"] and oi["ece10"] > si["ece10"] \
            and o["consistency"] < s["consistency"]:
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    RESULTS["criteria"] = crit
    RESULTS["driver_verdict"] = verdict
    RESULTS["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    flush()
    print("CRITERIA", json.dumps(crit), flush=True)
    print("SUMMARY", json.dumps({k: RESULTS[k] for k in
          ("model", "evals", "criteria", "driver_verdict", "peak_vram_gb")}), flush=True)
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
