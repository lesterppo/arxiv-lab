#!/usr/bin/env python3
"""LevUCB (arXiv:2612.38774) bounded live test on Colab T4.

Paper claim: joint data selection = quality score + statistical leverage
score in a UCB formulation, iteratively selecting top-scoring samples,
beats pure-quality and existing joint selection on quality AND diversity
(1.1B model, 100B tokens, DCLM-fastText quality).

Operationalization (bounded fine-tune proxy, soup-daily relevant):
pool of 4000 SFT examples over 8 latent string-transformation task types
(500/type, rule given only by a [T#] tag, must be learned from data).
Quality scorer is biased: clean examples of low-index types score higher
(0.95-0.03*t), 10% label-corrupted examples score low (0.05-0.30) -- the
classic quality-vs-coverage tension. Semantic features = base-model
mean-pooled last hidden state, random-projected to 128-d, L2-normalized.
Leverage-UCB greedy: score = quality + beta*sqrt(x'(A+I)^-1 x),
A accumulates selected x x' (rank-1 Sherman-Morrison updates).
Beta rule (preregistered, selection-only, before any training): smallest
beta in [0.5,1,2,4,8,16,32] whose LevUCB selection covers every type
with >=30 examples; same beta for the diversity-only arm.
Arms, equal budget 600 examples, Qwen/Qwen3-8B NF4 manual LoRA r=16
alpha=32 (Qwen3.5-9B BLOCKED on T4 2026-12-21; Qwen3-8B proven),
2 epochs, bs16, lr 2e-4, loss on completion only, same adapter init:
random / quality-only / diversity-only (leverage, no quality) / LevUCB.
Held-out: 160 fresh examples, 20/type, exact match, greedy.

PREREGISTRATION (fixed before launch, 2026-12-24):
 INCONCLUSIVE = base held-out acc > 0.50 (ceiling / rule leakage).
 VERIFIED  = LevUCB >= quality+0.15 AND LevUCB >= random+0.10
             AND LevUCB >= diversity-0.05 AND LevUCB corrupt-frac <= 0.02.
 SUPPORTED = LevUCB > quality AND LevUCB >= random.
 NEGATIVE  = LevUCB <= quality.
 PARTIAL   = anything else.
Prints TRAIN_DONE last; writes /content/levucb_metrics.csv +
/content/levucb_results.json after each stage.
"""
import csv, json, math, os, random, subprocess, sys, time, zlib
from collections import Counter
MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3-8B")
OUT_CSV, OUT_JSON = "/content/levucb_metrics.csv", "/content/levucb_results.json"
R, SCALING, LR = 16, 2.0, 2e-4
TARGETS = ("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj")
N_SELECT, EPOCHS, BS = 600, 2, 16
T0 = time.time(); RESULTS = dict(model=MODEL, stages={}); ROWS = []
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
def flush():
    if ROWS:
        fields = []
        for r in ROWS:
            for k in r:
                if k not in fields: fields.append(k)
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(ROWS)
    json.dump(RESULTS, open(OUT_JSON, "w"), indent=2)

LET = "abcdefghij"
def transform(t, s):
    if t == 0: return s[::-1]
    if t == 1: return s[1:] + s[:1]
    if t == 2: return "".join(sorted(s))
    if t == 3: return s[::2] + s[1::2]
    if t == 4: return "".join(c.upper() if i % 2 else c for i, c in enumerate(s))
    if t == 5: return s[-2:] + s[:-2]
    if t == 6: return "".join(chr(ord("a") + (ord(c) - 96) % 10) for c in s)
    return s[0] + s[-1] + s[1:-1]
def make_pool(rng, per_type, corrupt_p):
    pool = []
    for t in range(8):
        for _ in range(per_type):
            s = "".join(rng.choice(LET) for _ in range(rng.randint(6, 8)))
            out = transform(t, s); corrupt = rng.random() < corrupt_p
            if corrupt:
                out = "".join(rng.choice(LET) for _ in range(len(s)))
            q = (0.95 - 0.03 * t + rng.uniform(-0.05, 0.05)) if not corrupt \
                else rng.uniform(0.05, 0.30)
            pool.append(dict(t=t, s=s, out=out, q=q, corrupt=int(corrupt)))
    return pool
def prompt_of(p): return f"Task [T{p['t']}]\nInput: {p['s']}\nOutput:"

def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    rng = random.Random(20261224)
    pool = make_pool(rng, 500, 0.10)
    held = make_pool(random.Random(999000), 20, 0.0)
    RESULTS["example"] = pool[0]
    import numpy as np
    import torch, torch.nn as nn, torch.nn.functional as F
    assert torch.cuda.is_available()
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "bitsandbytes", "accelerate"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
                   check=False)
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 device_map="auto")
    model.config.use_cache = True
    for p in model.parameters(): p.requires_grad_(False)
    log(f"loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    # ---- semantic features: mean-pooled last hidden, projected to 128-d ----
    texts = [f"[T{p['t']}] {p['s']} -> {p['out']}" for p in pool]
    embs = []
    model.eval(); tok.padding_side = "right"
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i+64], return_tensors="pt", padding=True).to("cuda")
            h = model(**enc, output_hidden_states=True).hidden_states[-1].float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            embs.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    E = np.concatenate(embs)
    g = np.random.default_rng(7)
    X = E @ (g.standard_normal((E.shape[1], 128)) / math.sqrt(128))
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    Q = np.array([p["q"] for p in pool])
    log("embeddings", E.shape, "->", X.shape)

    def select(beta, use_q, n=N_SELECT):
        Ainv = np.eye(128); avail = np.ones(len(pool), bool); ch = []
        lev = np.sum(X * X, axis=1).copy()
        for _ in range(n):
            s = (Q if use_q else 0.0) + beta * np.sqrt(np.maximum(lev, 0))
            s[~avail] = -1e9
            j = int(np.argmax(s)); ch.append(j); avail[j] = False
            Ax = Ainv @ X[j]; denom = 1 + X[j] @ Ax
            proj = X @ Ax; lev = lev - proj * proj / denom
            Ainv = Ainv - np.outer(Ax, Ax) / denom
        return ch
    beta = 32.0; lev_ch = None
    for b in [0.5, 1, 2, 4, 8, 16, 32]:
        ch = select(b, True); c = Counter(pool[j]["t"] for j in ch)
        log(f"beta={b} type counts {[c.get(t,0) for t in range(8)]}")
        if min(c.get(t, 0) for t in range(8)) >= 30:
            beta, lev_ch = b, ch; break
    if lev_ch is None: lev_ch = select(beta, True)
    arms = {
        "random": rng.sample(range(len(pool)), N_SELECT),
        "quality": list(np.argsort(-Q)[:N_SELECT]),
        "diversity": select(beta, False),
        "levucb": lev_ch,
    }
    RESULTS["beta"] = beta
    for name, ch in arms.items():
        c = Counter(pool[j]["t"] for j in ch)
        stats = dict(type_counts=[c.get(t, 0) for t in range(8)],
                     corrupt_frac=round(float(np.mean([pool[j]["corrupt"] for j in ch])), 4),
                     mean_quality=round(float(Q[ch].mean()), 4))
        RESULTS["stages"].setdefault("selection", {})[name] = stats
        ROWS.append(dict(stage="selection", arm=name, **{k: str(v) for k, v in stats.items()}))
        log("selection", name, stats)
    flush()

    # ---- manual LoRA wrappers (same init every arm) ----
    targets = {n: m for n, m in model.named_modules()
               if n.rsplit(".", 1)[-1] in TARGETS and hasattr(m, "in_features")}
    class AdapterLinear(nn.Module):
        def __init__(self, orig, di, do, seed):
            super().__init__(); self.orig = orig
            self.in_features, self.out_features = di, do
            gg = torch.Generator().manual_seed(seed)
            a = torch.empty(R, di); nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gg)
            self.A = nn.Parameter(a); self.B = nn.Parameter(torch.zeros(do, R))
            self.enabled = True
        def forward(self, x):
            y = self.orig(x)
            if not self.enabled: return y
            return y + (SCALING * F.linear(F.linear(x.float(), self.A), self.B)).to(y.dtype)
    wrappers = {}
    for name, mod in list(targets.items()):
        pn, _, child = name.rpartition(".")
        parent = model.get_submodule(pn) if pn else model
        wrap = AdapterLinear(mod, mod.in_features, mod.out_features,
                             70000 + (zlib.crc32(name.encode()) % 100000)).cuda()
        setattr(parent, child, wrap); wrappers[name] = wrap
    init_A = {n: w.A.detach().clone() for n, w in wrappers.items()}
    log("wrappers", len(wrappers))
    def set_enabled(v):
        for w in wrappers.values(): w.enabled = v
    def reset_adapter():
        with torch.no_grad():
            for n, w in wrappers.items():
                w.A.copy_(init_A[n]); w.B.zero_()

    @torch.no_grad()
    def evaluate():
        model.eval(); tok.padding_side = "left"
        prompts = [prompt_of(p) for p in held]; correct = [0] * 8; total = [0] * 8
        for i in range(0, len(prompts), 40):
            batch = prompts[i:i+40]
            enc = tok(batch, return_tensors="pt", padding=True).to("cuda")
            gen = model.generate(**enc, max_new_tokens=12,
                                 pad_token_id=tok.pad_token_id)
            for j in range(len(batch)):
                txt = tok.decode(gen[j][enc["input_ids"].shape[1]:],
                                 skip_special_tokens=True).strip()
                pred = txt.split()[0] if txt.split() else ""
                p = held[i + j]; total[p["t"]] += 1
                correct[p["t"]] += int(pred == p["out"])
        per = [round(c / t, 4) for c, t in zip(correct, total)]
        return sum(correct) / sum(total), per

    set_enabled(False)
    base_acc, base_per = evaluate()
    log("base held acc", base_acc, base_per)
    RESULTS["stages"]["base"] = dict(acc=base_acc, per_type=base_per)
    ROWS.append(dict(stage="base", arm="base", held_acc=round(base_acc, 4),
                     per_type=str(base_per))); flush()

    eos = tok.eos_token_id
    def train_arm(name, chosen):
        reset_adapter(); set_enabled(True); model.train()
        model.config.use_cache = False
        params = [w.A for w in wrappers.values()] + [w.B for w in wrappers.values()]
        opt = torch.optim.AdamW(params, lr=LR)
        examples = [pool[j] for j in chosen]
        steps = 0; loss_sum = 0.0
        for ep in range(EPOCHS):
            order = list(range(len(examples)))
            random.Random(5000 + ep).shuffle(order)
            for i in range(0, len(order), BS):
                batch = [examples[k] for k in order[i:i+BS]]
                seqs, labels = [], []
                for p in batch:
                    pids = tok(prompt_of(p), add_special_tokens=False)["input_ids"]
                    cids = tok(" " + p["out"], add_special_tokens=False)["input_ids"] + [eos]
                    seqs.append(pids + cids)
                    labels.append([-100] * len(pids) + cids)
                mx = max(len(s) for s in seqs)
                input_ids = torch.tensor(
                    [s + [tok.pad_token_id] * (mx - len(s)) for s in seqs]).cuda()
                lab = torch.tensor(
                    [s + [-100] * (mx - len(s)) for s in labels]).cuda()
                attn = (input_ids != tok.pad_token_id).long()
                out = model(input_ids=input_ids, attention_mask=attn, labels=lab)
                out.loss.backward(); opt.step(); opt.zero_grad()
                loss_sum += out.loss.item(); steps += 1
        model.config.use_cache = True
        acc, per = evaluate()
        log(f"arm {name}: held acc {acc:.4f} per-type {per} "
            f"mean_loss {loss_sum/steps:.4f} steps {steps}")
        RESULTS["stages"][name] = dict(acc=acc, per_type=per,
                                       mean_loss=loss_sum / steps, steps=steps)
        ROWS.append(dict(stage="arm", arm=name, held_acc=round(acc, 4),
                         per_type=str(per), mean_loss=round(loss_sum / steps, 4)))
        flush()
        return acc

    accs = {}
    for name in ["random", "quality", "diversity", "levucb"]:
        accs[name] = train_arm(name, arms[name])
    RESULTS["accs"] = accs; flush()
    log("ACCS", accs)
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
