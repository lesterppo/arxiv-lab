#!/usr/bin/env python3
"""RPAF (arXiv:2612.48121) bounded Colab T4 training-track test. See PREREG.md.

Arms on a deterministic 4-class ledger-mod-4 decision task (gold traces):
  base  zero-shot answer-first, PSI restricted-softmax readout
  af    naive answer-first SFT (Answer -> Reasoning), paper eq. 4
  ao    answer-only SFT (strong control)
  rpaf  AF-SFT + beta=1 correctness-gated restricted-label KL (eq. 12-14),
        teacher = frozen RF arm fed gold rationale as privileged context
  rf    reasoning-first SFT reference (Reasoning -> Answer), greedy decode
Env: MODEL_ID, N_TRAIN, N_HELD, EPOCHS, BATCH, LR, DRY=1.
Writes /content/rpaf_metrics.csv + /content/rpaf_results.json incrementally.
Prints TRAIN_DONE as the very last line.
"""
import os, json, csv, math, random, re, subprocess, sys, zlib

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
N_TRAIN = int(os.environ.get("N_TRAIN", "768"))
N_HELD = int(os.environ.get("N_HELD", "192"))
EPOCHS = int(os.environ.get("EPOCHS", "2"))
BATCH = int(os.environ.get("BATCH", "4"))
LR = float(os.environ.get("LR", "2e-4"))
BETA = 1.0
DRY = os.environ.get("DRY") == "1"
OUT = "/content" if os.path.isdir("/content") else "."
R, ALPHA = 16, 32
SCALING = ALPHA / R
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ARMS = ["rf", "af", "ao", "rpaf"]
LABELS = "ABCD"

# ---------- deterministic ledger task ----------
def gen(n, rng):
    items = []
    while len(items) < n:
        s = rng.randint(13, 89); a = rng.randint(12, 67); k = rng.randint(3, 9)
        v1 = s + a; v2 = v1 * k
        b = rng.randint(15, max(16, v2 - 20)); v3 = v2 - b
        c = rng.randint(7, 59); v4 = v3 + c; r = v4 % 4
        trace = f"{s}+{a}={v1}; {v1}*{k}={v2}; {v2}-{b}={v3}; {v3}+{c}={v4}; {v4} mod 4 = {r}."
        prompt = (f"Ledger task. Start with {s}. Apply in order: add {a}, multiply by {k}, "
                  f"subtract {b}, add {c}. Classify the final value modulo 4: A=0, B=1, C=2, D=3.")
        items.append({"prompt": prompt, "trace": trace, "y": r, "label": LABELS[r]})
    return items

def build_data():
    rng = random.Random(20261231)
    train = gen(N_TRAIN, rng)
    held = gen(N_HELD, rng)
    seen = {t["prompt"] for t in train}
    held = [h for h in held if h["prompt"] not in seen]
    while len(held) < N_HELD:  # top up disjoint
        extra = gen(N_HELD - len(held), rng)
        held += [h for h in extra if h["prompt"] not in seen]
    return train, held[:N_HELD]

def af_prefix(it): return it["prompt"] + "\nAnswer:"
def af_resp(it): return f" {it['label']}\nReasoning: {it['trace']}"
def ao_resp(it): return f" {it['label']}"
def rf_prefix(it): return it["prompt"] + "\nReasoning:"
def rf_resp(it): return f" {it['trace']}\nAnswer: {it['label']}"
def teacher_prefix(it): return it["prompt"] + f"\nReasoning: {it['trace']}\nAnswer:"

ROWS = []
RESULTS = {"paper": "2612.48121", "model": MODEL, "n_train": N_TRAIN, "n_held": N_HELD,
           "epochs": EPOCHS, "batch": BATCH, "lr": LR, "beta": BETA,
           "lora_r": R, "lora_alpha": ALPHA, "evals": {}, "losses": {}}

def flush():
    if ROWS:
        with open(f"{OUT}/rpaf_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
            w.writeheader(); w.writerows(ROWS)
    with open(f"{OUT}/rpaf_results.json", "w") as f:
        json.dump(RESULTS, f, indent=1)

def psi_metrics(probs, gold, top1_in):
    n = len(gold)
    acc = sum(1 for p, g in zip(probs, gold) if max(range(4), key=lambda c: p[c]) == g) / n
    nll = -sum(math.log(max(p[g], 1e-12)) for p, g in zip(probs, gold)) / n
    return {"n": n, "acc": round(acc, 4), "nll": round(nll, 4),
            "mean_conf": round(sum(max(p) for p in probs) / n, 4),
            "top1_in_labelset": round(sum(top1_in) / n, 4),
            "tokens_to_decision": 0}

def main():
    train, held = build_data()
    from collections import Counter
    print("DATA train", len(train), Counter(t["label"] for t in train),
          "held", len(held), Counter(h["label"] for h in held), flush=True)
    print("EXAMPLE af:\n" + af_prefix(train[0]) + af_resp(train[0]), flush=True)
    print("EXAMPLE rf:\n" + rf_prefix(train[0]) + rf_resp(train[0]), flush=True)
    if DRY:
        print("DRY_OK"); return

    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "bitsandbytes", "accelerate"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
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
    label_enc = [tok.encode(" " + c, add_special_tokens=False) for c in LABELS]
    assert all(len(x) == 1 for x in label_enc), label_enc
    label_ids = [x[0] for x in label_enc]
    RESULTS["label_token_ids"] = label_ids
    print("label_ids", label_ids, "eos", tok.eos_token_id, flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 device_map="auto")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    backbone, lm_head = model.model, model.lm_head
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
        return (torch.tensor(ids, device="cuda"), torch.tensor(attn, device="cuda"))

    @torch.no_grad()
    def restricted_probs(prefixes):
        """PSI readout: one prefill, restricted softmax over label tokens."""
        probs, top1_in = [], []
        for i in range(0, len(prefixes), 16):
            seqs = [enc(p) for p in prefixes[i:i + 16]]
            ids, attn = pad(seqs, "left")
            h = backbone(input_ids=ids, attention_mask=attn).last_hidden_state[:, -1, :]
            logits = lm_head(h).float()
            top1_in += [1.0 if int(t) in label_ids else 0.0
                        for t in logits.argmax(dim=-1).tolist()]
            probs += F.softmax(logits[:, label_ids], dim=-1).cpu().tolist()
        return probs, top1_in

    @torch.no_grad()
    def eval_psi(tag):
        set_active(None if tag == "base" else tag)
        model.eval()
        probs, top1_in = restricted_probs([af_prefix(h) for h in held])
        m = psi_metrics(probs, [h["y"] for h in held], top1_in)
        RESULTS["evals"][tag] = m
        ROWS.append({"stage": tag, "interface": "psi", **m})
        print("EVAL", tag, "psi", json.dumps(m), flush=True)
        flush()
        return m

    @torch.no_grad()
    def eval_rf_decode(tag, n=128):
        set_active(tag)
        model.eval()
        subset = held[:n]
        correct, toks, parsed = 0, [], 0
        label_set = set(label_ids)
        for i in range(0, len(subset), 16):
            chunk = subset[i:i + 16]
            seqs = [enc(rf_prefix(h)) for h in chunk]
            ids, attn = pad(seqs, "left")
            gen = model.generate(input_ids=ids, attention_mask=attn,
                                 max_new_tokens=64, do_sample=False,
                                 pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id, use_cache=True)
            for j, h in enumerate(chunk):
                g = gen[j, ids.shape[1]:].tolist()
                text = tok.decode(g, skip_special_tokens=True)
                m = re.search(r"Answer:\s*([A-D])", text)
                if m:
                    parsed += 1
                    if LABELS.index(m.group(1)) == h["y"]:
                        correct += 1
                    # tokens up to & incl. the answer label token
                    ttd = len(g)
                    for t_idx, t_id in enumerate(g):
                        if t_id in label_set and "Answer" in tok.decode(g[:t_idx]):
                            ttd = t_idx + 1
                            break
                    toks.append(ttd)
                else:
                    toks.append(len(g))
        m = {"n": len(subset), "acc": round(correct / len(subset), 4),
             "parsed_rate": round(parsed / len(subset), 4),
             "mean_tokens_to_decision": round(sum(toks) / len(toks), 2)}
        RESULTS["evals"][tag + "_decode"] = m
        ROWS.append({"stage": tag, "interface": "decode", "n": m["n"], "acc": m["acc"],
                     "nll": "", "mean_conf": "", "top1_in_labelset": "",
                     "tokens_to_decision": m["mean_tokens_to_decision"]})
        print("EVAL", tag, "decode", json.dumps(m), flush=True)
        flush()
        return m

    # pre-encode training sequences per arm
    def encode_arm(arm):
        out = []
        for it in train:
            if arm == "rf":
                pre, resp = rf_prefix(it), rf_resp(it)
            elif arm == "ao":
                pre, resp = af_prefix(it), ao_resp(it)
            else:  # af, rpaf share the answer-first target
                pre, resp = af_prefix(it), af_resp(it)
            p_ids, r_ids = enc(pre), enc(resp) + [tok.eos_token_id]
            out.append({"ids": p_ids + r_ids, "plen": len(p_ids), "y": it["y"]})
        return out

    encoded = {arm: encode_arm(arm) for arm in ARMS}
    RESULTS["max_seq_tokens"] = max(len(e["ids"]) for arm in ARMS for e in encoded[arm])
    print("max_seq_tokens", RESULTS["max_seq_tokens"], flush=True)

    # identical example order across arms
    rng_order = random.Random(777)
    epoch_orders = []
    for _ in range(EPOCHS):
        idx = list(range(N_TRAIN)); rng_order.shuffle(idx)
        epoch_orders.append(idx)
    total_steps = EPOCHS * math.ceil(N_TRAIN / BATCH)

    teacher_probs = None  # filled after rf arm trains

    def train_arm(arm):
        set_active(arm)
        model.train()
        params = [p for w in wrappers.values() for p in w.arms[arm].parameters()]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        losses, kd_losses, step = [], [], 0
        for ep in range(EPOCHS):
            order = epoch_orders[ep]
            for i in range(0, len(order), BATCH):
                batch_idx = order[i:i + BATCH]
                batch = [encoded[arm][j] for j in batch_idx]
                seqs = [b["ids"] for b in batch]
                ids, attn = pad(seqs, "right")
                h = backbone(input_ids=ids, attention_mask=attn).last_hidden_state
                pos, tgt = [], []
                for bi, b in enumerate(batch):
                    for j in range(b["plen"], len(b["ids"])):
                        pos.append((bi, j - 1)); tgt.append(b["ids"][j])
                sel = h[[p[0] for p in pos], [p[1] for p in pos]]
                logits = lm_head(sel).float()
                loss = F.cross_entropy(logits, torch.tensor(tgt, device="cuda"))
                if arm == "rpaf":
                    # student label distribution at the answer position
                    ans_h = h[torch.arange(len(batch)),
                              torch.tensor([b["plen"] - 1 for b in batch], device="cuda")]
                    s_logp = F.log_softmax(lm_head(ans_h).float()[:, label_ids], dim=-1)
                    t_probs = torch.tensor([teacher_probs[j] for j in batch_idx],
                                           device="cuda", dtype=torch.float32)
                    gate = torch.tensor(
                        [1.0 if max(range(4), key=lambda c: teacher_probs[j][c])
                         == train[j]["y"] else 0.0 for j in batch_idx], device="cuda")
                    kl = (t_probs * (torch.log(t_probs.clamp_min(1e-12)) - s_logp)).sum(dim=-1)
                    kd = (gate * kl).sum() / gate.sum().clamp_min(1.0)
                    kd_losses.append(round(float(kd.detach()), 4))
                    loss = loss + BETA * kd
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                frac = step / max(1, total_steps - 1)
                warm = min(1.0, (step + 1) / max(1, int(0.03 * total_steps)))
                opt.param_groups[0]["lr"] = LR * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
                opt.step()
                losses.append(round(float(loss.detach()), 4))
                step += 1
                if step % 48 == 0:
                    print(f"TRAIN {arm} step {step}/{total_steps} "
                          f"loss {sum(losses[-48:])/48:.4f}", flush=True)
        RESULTS["losses"][arm] = losses
        if kd_losses:
            RESULTS["losses"]["rpaf_kd"] = kd_losses
        print(f"TRAIN {arm} done loss_first24={sum(losses[:24])/24:.4f} "
              f"loss_last24={sum(losses[-24:])/24:.4f}", flush=True)
        flush()

    eval_psi("base")

    train_arm("rf")
    eval_rf_decode("rf")

    # teacher: frozen RF arm + gold rationale (privileged), train-set distributions
    set_active("rf"); model.eval()
    with torch.no_grad():
        teacher_probs, _ = restricted_probs([teacher_prefix(t) for t in train])
    gate_rate = sum(1 for p, t in zip(teacher_probs, train)
                    if max(range(4), key=lambda c: p[c]) == t["y"]) / len(train)
    RESULTS["teacher"] = {"arm": "rf", "gate_rate": round(gate_rate, 4),
                          "mean_conf": round(sum(max(p) for p in teacher_probs) / len(train), 4)}
    print("TEACHER", json.dumps(RESULTS["teacher"]), flush=True)
    flush()

    for arm in ("af", "ao", "rpaf"):
        train_arm(arm)
        eval_psi(arm)

    base, af, ao, rp = (RESULTS["evals"][k] for k in ("base", "af", "ao", "rpaf"))
    rf = RESULTS["evals"]["rf_decode"]
    crit = {
        "C1_discrimination": bool(rf["acc"] >= 0.70 and rf["acc"] >= base["acc"] + 0.15
                                  and af["acc"] <= 0.95),
        "C2_rpaf_gain": bool(rp["acc"] >= af["acc"] + 0.03),
        "C3_vs_reasoning_first": bool(rp["acc"] >= rf["acc"] - 0.05),
        "C4_vs_answer_only": bool(rp["acc"] >= ao["acc"] - 0.02),
        "C5_psi": bool(rp["top1_in_labelset"] >= 0.98 and rp["nll"] < af["nll"]),
    }
    if not crit["C1_discrimination"]:
        verdict = "INCONCLUSIVE"
    elif crit["C2_rpaf_gain"] and crit["C5_psi"] and (crit["C3_vs_reasoning_first"]
                                                      or crit["C4_vs_answer_only"]):
        verdict = "SUPPORTED"
    elif rp["acc"] <= af["acc"] and rp["nll"] >= af["nll"]:
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    RESULTS["criteria"] = crit
    RESULTS["driver_verdict"] = verdict
    RESULTS["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    flush()
    print("CRITERIA", json.dumps(crit), flush=True)
    print("SUMMARY", json.dumps({k: RESULTS[k] for k in
          ("model", "teacher", "evals", "criteria", "driver_verdict", "peak_vram_gb")}),
          flush=True)
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
