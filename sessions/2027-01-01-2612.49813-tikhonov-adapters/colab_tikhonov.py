#!/usr/bin/env python3
"""Tikhonov Adapters (arXiv:2612.49813) bounded Colab T4 training-track test.

Context internalization by self-distillation on an invented-registry task:
teacher sees registry context + question, student sees question only.
Arms: closed-form ridge residual branches (forward passes only, frozen base)
vs gradient LoRA r=16/alpha=32 on the same facts. See PREREG.md.
Env: MODEL_ID, N_ENT, BATCH_LORA, EPOCHS, LR, DRY=1.
Writes /content/tikhonov_metrics.csv + /content/tikhonov_results.json.
Prints TRAIN_DONE as the very last line.
"""
import os, json, csv, math, random, subprocess, sys, time, zlib

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
N_ENT = int(os.environ.get("N_ENT", "256"))
N_UNSEEN = 64
BATCH_LORA = int(os.environ.get("BATCH_LORA", "8"))
EPOCHS = int(os.environ.get("EPOCHS", "2"))
LR = float(os.environ.get("LR", "2e-4"))
DRY = os.environ.get("DRY") == "1"
OUT = "/content" if os.path.isdir("/content") else "."
R, ALPHA = 16, 32
SCALING = ALPHA / R
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
COLORS = ["red", "blue", "green", "gold", "pink", "gray", "black", "white",
          "brown", "orange", "purple", "silver", "violet", "amber", "coral", "ivory"]
PHRASES = [
    "Question: What is the vault color of {name}?\nAnswer:",
    "Question: Which color is recorded in the vault for {name}?\nAnswer:",
    "Question: For {name}, name its vault color.\nAnswer:",
]

# ---------- deterministic registry task ----------
def build_data():
    rng = random.Random(20270101)
    pre = ["Zor", "Kel", "Mar", "Tav", "Ren", "Sol", "Vex", "Hal", "Nor", "Bel",
           "Cas", "Dor", "Fen", "Gal", "Jor", "Lor", "Mel", "Nar", "Pel", "Rav"]
    suf = ["blax", "mira", "thon", "wick", "dale", "fenn", "garde", "holm",
           "istra", "june", "kett", "lune", "marsh", "noll", "orva", "pine"]
    names, seen = [], set()
    while len(names) < N_ENT + N_UNSEEN:
        n = f"{rng.choice(pre)}{rng.choice(suf)}-{rng.randint(100, 999)}"
        if n not in seen:
            seen.add(n); names.append(n)
    colors = [COLORS[i % len(COLORS)] for i in range(len(names))]
    rng.shuffle(colors)
    ents = [{"name": n, "color": c, "y": COLORS.index(c)}
            for n, c in zip(names, colors)]
    train_ents, unseen_ents = ents[:N_ENT], ents[N_ENT:]

    def make(ent, phrase_idx, pool, with_ctx=True):
        ctx = ""
        if with_ctx:
            distract = rng.sample([e for e in pool if e is not ent], 3)
            entries = distract + [ent]
            rng.shuffle(entries)
            ctx = "Registry:\n" + "".join(
                f"- The vault color of {e['name']} is {e['color']}.\n" for e in entries)
        q = PHRASES[phrase_idx].format(name=ent["name"])
        return {"ctx": ctx, "q": q, "y": ent["y"], "color": ent["color"],
                "name": ent["name"]}

    train = []
    for ent in train_ents:
        for p in (0, 1):
            train.append(make(ent, p, train_ents))
    rng.shuffle(train)
    held = [make(ent, 2, train_ents) for ent in train_ents]
    unseen = [make(ent, 2, unseen_ents, with_ctx=False) for ent in unseen_ents]
    return train, held, unseen

ROWS = []
RESULTS = {"paper": "2612.49813", "model": MODEL, "n_ent": N_ENT,
           "lora_r": R, "lora_alpha": ALPHA, "epochs": EPOCHS,
           "batch_lora": BATCH_LORA, "lr": LR, "evals": {}, "arms": {}}

def flush():
    if ROWS:
        with open(f"{OUT}/tikhonov_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
            w.writeheader(); w.writerows(ROWS)
    with open(f"{OUT}/tikhonov_results.json", "w") as f:
        json.dump(RESULTS, f, indent=1)

def main():
    train, held, unseen = build_data()
    print("DATA train", len(train), "held", len(held), "unseen", len(unseen), flush=True)
    print("EXAMPLE teacher:\n" + train[0]["ctx"] + train[0]["q"] + " " + train[0]["color"], flush=True)
    print("EXAMPLE held student:\n" + held[0]["q"] + " " + held[0]["color"], flush=True)
    if DRY:
        print("DRY_OK"); return

    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "bitsandbytes", "accelerate"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
                   check=False)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    assert torch.cuda.is_available(), "no CUDA"
    print("torch", torch.__version__, "cuda", torch.cuda.get_device_name(0),
          "MODEL", MODEL, flush=True)
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    color_enc = [tok.encode(" " + c, add_special_tokens=False) for c in COLORS]
    assert all(len(x) == 1 for x in color_enc), color_enc
    color_ids = [x[0] for x in color_enc]
    print("color_ids", color_ids, "eos", tok.eos_token_id, flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 device_map="auto")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    backbone, lm_head = model.model, model.lm_head
    layers = getattr(backbone, "layers", None)
    if layers is None:
        layers = backbone.language_model.layers
    n_layers = len(layers)
    L75 = int(0.75 * (n_layers - 1))
    LLAST = n_layers - 1
    RESULTS.update({"n_layers": n_layers, "layer_75": L75, "layer_last": LLAST})
    print(f"model loaded layers={n_layers} L75={L75} Llast={LLAST} "
          f"vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    # ---- manual LoRA wrapper (inactive during ridge arms) ----
    targets = {}
    for name, mod in model.named_modules():
        if name.rsplit(".", 1)[-1] in TARGETS and hasattr(mod, "in_features"):
            targets[name] = mod
    assert len(targets) >= 50, len(targets)

    class AdapterLinear(nn.Module):
        def __init__(self, orig, di, do, seed):
            super().__init__()
            self.orig = orig
            self.in_features, self.out_features = di, do
            g = torch.Generator().manual_seed(seed)
            a = torch.empty(R, di)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            self.A = nn.Parameter(a)
            self.B = nn.Parameter(torch.zeros(do, R))
            self.active = False
        def forward(self, x):
            y = self.orig(x)
            if not self.active:
                return y
            delta = F.linear(F.linear(x.float(), self.A), self.B)
            return y + (SCALING * delta).to(y.dtype)

    wrappers = {}
    for name, mod in list(targets.items()):
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        seed = 70000 + (zlib.crc32(name.encode()) % 100000)
        wrap = AdapterLinear(mod, mod.in_features, mod.out_features, seed).cuda()
        setattr(parent, child, wrap)
        wrappers[name] = wrap
    RESULTS["lora_modules"] = len(wrappers)
    RESULTS["lora_trainable"] = sum(R * (w.in_features + w.out_features)
                                    for w in wrappers.values())
    print("wrappers", len(wrappers), "trainable", RESULTS["lora_trainable"], flush=True)
    flush()

    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    def pad(seqs, side):
        maxlen = max(len(s) for s in seqs)
        pad_id = tok.pad_token_id
        ids, attn = [], []
        for s in seqs:
            off = maxlen - len(s)
            if side == "left":
                ids.append([pad_id] * off + s); attn.append([0] * off + [1] * len(s))
            else:
                ids.append(s + [pad_id] * off); attn.append([1] * len(s) + [0] * off)
        return (torch.tensor(ids, device="cuda"),
                torch.tensor(attn, device="cuda"))

    # teacher ids = enc(ctx) + enc(q); student ids = enc(q) (exact suffix)
    for it in train + held:
        it["q_ids"] = enc(it["q"])
        it["t_ids"] = enc(it["ctx"]) + it["q_ids"]
    for it in unseen:
        it["q_ids"] = enc(it["q"])
    RESULTS["max_teacher_tokens"] = max(len(t["t_ids"]) for t in train)
    RESULTS["max_student_tokens"] = max(len(t["q_ids"]) for t in train)

    # ---- hidden-state capture hooks ----
    capture = {}
    def cap_hook(key):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, (tuple, list)) else output
            capture[key] = h.detach()
        return hook

    @torch.no_grad()
    def collect(items, id_key, batch):
        """Return {layer: [per-example suffix hidden (bf16 cpu)]}."""
        handles = [layers[L75].register_forward_hook(cap_hook(L75)),
                   layers[LLAST].register_forward_hook(cap_hook(LLAST))]
        out = {L75: [], LLAST: []}
        model.eval()
        try:
            for i in range(0, len(items), batch):
                chunk = items[i:i + batch]
                seqs = [it[id_key] for it in chunk]
                ids, attn = pad(seqs, "left")
                backbone(input_ids=ids, attention_mask=attn)
                for j, it in enumerate(chunk):
                    slen = len(it["q_ids"])
                    for L in (L75, LLAST):
                        out[L].append(capture[L][j, -slen:, :].to("cpu", torch.bfloat16))
                if (i // batch) % 16 == 0:
                    print(f"collect {id_key} {i}/{len(items)}", flush=True)
        finally:
            for h in handles:
                h.remove()
        return out

    def mem_snapshot():
        return {"alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)}

    # ---------- RIDGE ARM ----------
    torch.cuda.empty_cache()
    ridge_alloc0 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t_ridge0 = time.time()
    stu = collect(train, "q_ids", 16)
    tea = collect(train, "t_ids", 8)
    t_collect = time.time() - t_ridge0
    print(f"collected in {t_collect:.1f}s", flush=True)

    def solve_ridge(X, Y, alpha):
        """X,Y bf16 cuda (N,d). Returns A (d,d) fp32, b (d,) fp32, stats."""
        N, d = X.shape
        G = torch.zeros(d, d, device="cuda", dtype=torch.float32)
        C = torch.zeros(d, d, device="cuda", dtype=torch.float32)
        sx = torch.zeros(d, device="cuda", dtype=torch.float32)
        sd = torch.zeros(d, device="cuda", dtype=torch.float32)
        for i in range(0, N, 1024):
            x = X[i:i + 1024].float()
            dd = Y[i:i + 1024].float() - x
            G += x.T @ x; C += x.T @ dd; sx += x.sum(0); sd += dd.sum(0)
        xm, dm = sx / N, sd / N
        Gc = G - N * torch.outer(xm, xm)
        Cc = C - N * torch.outer(xm, dm)
        lam = alpha * float(torch.trace(Gc)) / d
        A_T = torch.linalg.solve(Gc + lam * torch.eye(d, device="cuda"), Cc)
        A = A_T.T.contiguous()
        b = dm - A @ xm
        return A, b, {"lambda": lam, "gram": Gc}

    def hidden_mse(X, Y, A, b):
        tot, n = 0.0, 0
        for i in range(0, X.shape[0], 1024):
            x = X[i:i + 1024].float()
            pred = x + x @ A.T + b
            tot += float(((pred - Y[i:i + 1024].float()) ** 2).sum())
            n += x.numel()
        return tot / n

    t_solve0 = time.time()
    ridge = {}   # layer -> (A, b)
    XY = {}
    for L in (L75, LLAST):
        X = torch.cat(stu[L]).cuda()
        Y = torch.cat(tea[L]).cuda()
        XY[L] = (X, Y)
        # alpha selection: fit on first 448 examples' rows, val on rest
        row_counts = [len(t["q_ids"]) for t in train]
        cut = sum(row_counts[:448])
        best = None
        for alpha in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
            A, b, _ = solve_ridge(X[:cut], Y[:cut], alpha)
            mse = hidden_mse(X[cut:], Y[cut:], A, b)
            base_mse = hidden_mse(X[cut:], Y[cut:],
                                  torch.zeros_like(A), torch.zeros_like(b))
            print(f"layer {L} alpha {alpha:g} val_mse {mse:.4f} "
                  f"(identity {base_mse:.4f})", flush=True)
            if best is None or mse < best[1]:
                best = (alpha, mse, base_mse)
            del A, b
            torch.cuda.empty_cache()
        alpha = best[0]
        A, b, stats = solve_ridge(X, Y, alpha)
        ridge[L] = (A, b)
        RESULTS["arms"][f"ridge_layer{L}"] = {
            "alpha": alpha, "lambda": stats["lambda"],
            "val_mse": round(best[1], 4), "val_mse_identity": round(best[2], 4),
            "rows": int(X.shape[0]), "d": int(X.shape[1])}
        print(f"layer {L} chosen alpha {alpha:g} rows {X.shape[0]} d {X.shape[1]}",
              flush=True)
        flush()

    # quarter-row arm at L75 (spectral/token-count check)
    X75, Y75 = XY[L75]
    g = torch.Generator().manual_seed(4242)
    q_idx = torch.randperm(X75.shape[0], generator=g)[:X75.shape[0] // 4].cuda()
    A_q, b_q, _ = solve_ridge(X75[q_idx], Y75[q_idx],
                              RESULTS["arms"][f"ridge_layer{L75}"]["alpha"])
    # rank-64 truncation of ridge75
    A75, b75 = ridge[L75]
    U, S, V = torch.pca_lowrank(A75, q=64)
    A_64 = (U * S) @ V.T
    t_solve = time.time() - t_solve0
    ridge_fit_s = time.time() - t_ridge0
    ridge_peak = torch.cuda.max_memory_allocated()
    RESULTS["arms"]["ridge"] = {
        "fit_time_s": round(ridge_fit_s, 1), "collect_s": round(t_collect, 1),
        "solve_s": round(t_solve, 1),
        "peak_gb": round(ridge_peak / 1e9, 3),
        "incr_gb": round((ridge_peak - ridge_alloc0) / 1e9, 3)}
    print("RIDGE fit", json.dumps(RESULTS["arms"]["ridge"]), flush=True)
    flush()

    # spectral coverage (analysis; outside fit time)
    try:
        def coverage(X):
            N, d = X.shape
            G = torch.zeros(d, d, device="cuda", dtype=torch.float32)
            sx = torch.zeros(d, device="cuda", dtype=torch.float32)
            for i in range(0, N, 1024):
                x = X[i:i + 1024].float()
                G += x.T @ x; sx += x.sum(0)
            xm = sx / N
            Gc = G - N * torch.outer(xm, xm)
            ev = torch.linalg.eigvalsh(Gc).clamp_min(0)
            p = ev / ev.sum()
            eff = float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))
            top64 = float(ev[-64:].sum() / ev.sum())
            return {"eff_rank": round(eff, 1), "top64_var_frac": round(top64, 4),
                    "rows": int(N)}
        cov_full = coverage(X75)
        cov_q = coverage(X75[q_idx])
        RESULTS["spectral_coverage_L75"] = {"full": cov_full, "quarter": cov_q}
        print("COVERAGE", json.dumps(RESULTS["spectral_coverage_L75"]), flush=True)
    except Exception as e:
        RESULTS["spectral_coverage_L75"] = {"error": str(e)[:200]}
        print("COVERAGE failed", e, flush=True)
    flush()

    # ---------- EVAL ----------
    teacher_topk = None
    @torch.no_grad()
    def evaluate(tag, items, id_key, capture_topk=False):
        nonlocal teacher_topk
        model.eval()
        nlls, correct, kls = [], 0, []
        topk_store = []
        for i in range(0, len(items), 16):
            chunk = items[i:i + 16]
            ids, attn = pad([it[id_key] for it in chunk], "left")
            h = backbone(input_ids=ids, attention_mask=attn).last_hidden_state[:, -1, :]
            logits = lm_head(h).float()
            logp = F.log_softmax(logits, dim=-1)
            for j, it in enumerate(chunk):
                nlls.append(-float(logp[j, color_ids[it["y"]]]))
                pred = max(range(len(COLORS)),
                           key=lambda c: float(logits[j, color_ids[c]]))
                correct += int(pred == it["y"])
            if capture_topk:
                vals, idx = torch.topk(logp, 128, dim=-1)
                topk_store.append((idx.cpu(), vals.cpu()))
            if teacher_topk is not None and not capture_topk:
                idx, tlogp = teacher_topk[i // 16]
                idx, tlogp = idx.cuda(), tlogp.cuda()
                slogp = torch.gather(logp, 1, idx)
                p = tlogp.exp()
                p_res = (1.0 - p.sum(1)).clamp_min(1e-9)
                q_res = (1.0 - slogp.exp().sum(1)).clamp_min(1e-9)
                kl = (p * (tlogp - slogp)).sum(1) + p_res * (p_res.log() - q_res.log())
                kls += [float(x) for x in kl]
        if capture_topk:
            teacher_topk = topk_store
        m = {"n": len(items), "acc": round(correct / len(items), 4),
             "nll": round(sum(nlls) / len(nlls), 4),
             "kl_teacher": round(sum(kls) / len(kls), 4) if kls else ""}
        RESULTS["evals"][tag] = m
        ROWS.append({"stage": tag, **m})
        print("EVAL", tag, json.dumps(m), flush=True)
        flush()
        return m

    def ridge_hook(A, b):
        def hook(module, inputs, output):
            if isinstance(output, (tuple, list)):
                h = output[0]
                new = h + (h.float() @ A.T + b).to(h.dtype)
                return (new,) + tuple(output[1:])
            return output + (output.float() @ A.T + b).to(output.dtype)
        return hook

    def eval_with_ridge(tag, specs, items=held, id_key="q_ids"):
        handles = [layers[L].register_forward_hook(ridge_hook(A, b))
                   for L, A, b in specs]
        try:
            return evaluate(tag, items, id_key)
        finally:
            for h in handles:
                h.remove()

    evaluate("teacher", held, "t_ids", capture_topk=True)
    evaluate("base", held, "q_ids")
    eval_with_ridge("ridge75", [(L75, A75, b75)])
    eval_with_ridge("ridge_last", [(LLAST, ridge[LLAST][0], ridge[LLAST][1])])
    eval_with_ridge("ridge_both", [(L75, A75, b75),
                                   (LLAST, ridge[LLAST][0], ridge[LLAST][1])])
    eval_with_ridge("ridge64", [(L75, A_64, b75)])
    eval_with_ridge("ridge_quarter", [(L75, A_q, b_q)])
    evaluate("base_unseen", unseen, "q_ids")
    eval_with_ridge("ridge75_unseen", [(L75, A75, b75)], items=unseen)

    # free ridge state before LoRA memory measurement
    del stu, tea, XY, X75, Y75, ridge, A75, b75, A_64, A_q, b_q, q_idx, U, S, V
    torch.cuda.empty_cache()

    # ---------- LORA ARM ----------
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    for w in wrappers.values():
        w.active = True
    encoded = []
    for it in train:
        ans = enc(" " + it["color"]) + [tok.eos_token_id]
        encoded.append({"ids": it["q_ids"] + ans, "plen": len(it["q_ids"])})
    rng_order = random.Random(777)
    orders = []
    for _ in range(EPOCHS):
        idx = list(range(len(train))); rng_order.shuffle(idx); orders.append(idx)
    total_steps = EPOCHS * math.ceil(len(train) / BATCH_LORA)
    params = [p for w in wrappers.values() for p in (w.A, w.B)]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)

    lora_alloc0 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t_lora0 = time.time()
    losses, step = [], 0
    model.train()
    for ep in range(EPOCHS):
        order = orders[ep]
        for i in range(0, len(order), BATCH_LORA):
            batch = [encoded[j] for j in order[i:i + BATCH_LORA]]
            ids, attn = pad([b["ids"] for b in batch], "right")
            h = backbone(input_ids=ids, attention_mask=attn).last_hidden_state
            pos, tgt = [], []
            for bi, b in enumerate(batch):
                for j in range(b["plen"], len(b["ids"])):
                    pos.append((bi, j - 1)); tgt.append(b["ids"][j])
            sel = h[[p[0] for p in pos], [p[1] for p in pos]]
            logits = lm_head(sel).float()
            loss = F.cross_entropy(logits, torch.tensor(tgt, device="cuda"))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            frac = step / max(1, total_steps - 1)
            warm = min(1.0, (step + 1) / max(1, int(0.03 * total_steps)))
            opt.param_groups[0]["lr"] = LR * warm * (0.1 + 0.9 * 0.5 *
                                                     (1 + math.cos(math.pi * frac)))
            opt.step()
            losses.append(round(float(loss.detach()), 4))
            step += 1
            if step % 32 == 0:
                print(f"TRAIN lora step {step}/{total_steps} "
                      f"loss {sum(losses[-32:])/32:.4f}", flush=True)
    lora_fit_s = time.time() - t_lora0
    lora_peak = torch.cuda.max_memory_allocated()
    RESULTS["arms"]["lora"] = {
        "fit_time_s": round(lora_fit_s, 1), "steps": step,
        "loss_first16": round(sum(losses[:16]) / 16, 4),
        "loss_last16": round(sum(losses[-16:]) / 16, 4),
        "peak_gb": round(lora_peak / 1e9, 3),
        "incr_gb": round((lora_peak - lora_alloc0) / 1e9, 3)}
    print("LORA fit", json.dumps(RESULTS["arms"]["lora"]), flush=True)
    flush()
    evaluate("lora", held, "q_ids")
    evaluate("lora_unseen", unseen, "q_ids")
    for w in wrappers.values():
        w.active = False

    # ---------- CRITERIA ----------
    ev, arms = RESULTS["evals"], RESULTS["arms"]
    gap = ev["base"]["nll"] - ev["teacher"]["nll"]
    rec = (ev["base"]["nll"] - ev["ridge75"]["nll"]) / gap if gap > 0 else 0.0
    rec_q = (ev["base"]["nll"] - ev["ridge_quarter"]["nll"]) / gap if gap > 0 else 0.0
    valid = ev["teacher"]["acc"] >= 0.80 and ev["base"]["acc"] <= 0.30
    crit = {
        "valid_task": valid,
        "C1_recovery": bool(rec >= 0.50 and
                            ev["ridge75"]["acc"] >= ev["base"]["acc"] + 0.25),
        "C2_vs_lora": bool(ev["ridge75"]["nll"] <= ev["lora"]["nll"] + 0.5 or
                           ev["ridge75"]["acc"] >= ev["lora"]["acc"] - 0.15),
        "C3_memory": bool(arms["ridge"]["incr_gb"] <= 0.5 * arms["lora"]["incr_gb"]
                          and arms["ridge"]["peak_gb"] < arms["lora"]["peak_gb"]),
        "C4_speed": bool(arms["ridge"]["fit_time_s"] <= 0.5 * arms["lora"]["fit_time_s"]),
        "C5_quarter_retention": bool(rec > 0 and rec_q >= 0.7 * rec),
    }
    if not valid:
        verdict = "INCONCLUSIVE"
    elif crit["C1_recovery"] and crit["C2_vs_lora"] and crit["C3_memory"] \
            and crit["C4_speed"]:
        verdict = "SUPPORTED"
    elif crit["C1_recovery"] or (0.25 <= rec < 0.50 and crit["C3_memory"]
                                 and crit["C4_speed"]):
        verdict = "PARTIAL"
    elif rec < 0.25 and ev["ridge75"]["acc"] - ev["base"]["acc"] < 0.10:
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    RESULTS["recovery_fraction_ridge75"] = round(rec, 4)
    RESULTS["recovery_fraction_quarter"] = round(rec_q, 4)
    RESULTS["criteria"] = crit
    RESULTS["driver_verdict"] = verdict
    ROWS.append({"stage": "summary", "n": "", "acc": "", "nll": "",
                 "kl_teacher": ""})
    flush()
    print("CRITERIA", json.dumps(crit), "recovery", round(rec, 4),
          "quarter", round(rec_q, 4), flush=True)
    print("SUMMARY", json.dumps({"model": MODEL, "evals": ev, "arms": arms,
                                 "criteria": crit, "verdict": verdict}), flush=True)
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
