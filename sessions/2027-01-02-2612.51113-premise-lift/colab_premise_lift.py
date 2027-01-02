#!/usr/bin/env python3
"""Premise-Lift / sign-symmetric perturbation credit (arXiv:2612.51113).

Bounded Colab T4 training-track test; see PREREG.md. Arms: uniform-credit
weighted SFT vs premise-lift credit (one frozen-reference pass pair on an
unlabelled premise edit, log-weight antisymmetric). Plus on-model paired
reward-free neutrality check (gradient norm + KL after one SGD step).
Env: MODEL_ID, N_TRAIN, N_EVAL, EPOCHS, BATCH, LR, DRY=1.
Writes /content/premise_lift_metrics.csv + /content/premise_lift_results.json.
Prints TRAIN_DONE as the very last line.
"""
import os, json, csv, math, random, re, subprocess, sys, time

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
N_TRAIN = int(os.environ.get("N_TRAIN", "640"))
N_EVAL = int(os.environ.get("N_EVAL", "96"))
EPOCHS = int(os.environ.get("EPOCHS", "2"))
BATCH = int(os.environ.get("BATCH", "8"))
LR = float(os.environ.get("LR", "1e-4"))
DRY = os.environ.get("DRY") == "1"
OUT = "/content" if os.path.isdir("/content") else "."
SEED = 20270102
T0 = time.time()

def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

# ---------------- deterministic conflict-rule task ----------------
def make_item(rng, seen):
    while True:
        B, K, C, D = rng.randint(11, 39), rng.randint(12, 38), rng.randint(6, 19), rng.randint(15, 95)
        if (B, K, C, D) not in seen:
            seen.add((B, K, C, D))
            return B, K, C, D

def prompt_train(B, K, C, D):
    return (f"Puzzle. Rule: score = (crates + per-crate) x loose - bonus. "
            f"Maya has {B} crates, each crate counts {K} points, {C} loose points, "
            f"and a bonus of {D} points is subtracted. Use the stated rule exactly.\nSolution:")

def prompt_reword(B, K, C, D):
    return (f"Work out the score. The scoring rule says: first add the number of crates "
            f"to the points per crate, then multiply that sum by the loose points, then "
            f"subtract the bonus. There are {B} crates at {K} points each, {C} loose "
            f"points, bonus {D}.\nSolution:")

def prompt_flip(B, K, C, D):
    return (f"Puzzle. Rule: score = crates x per-crate + loose - bonus. "
            f"Maya has {B} crates, each crate counts {K} points, {C} loose points, "
            f"and a bonus of {D} points is subtracted. Use the stated rule exactly.\nSolution:")

def response_rule(B, K, C, D):
    S, P, A = B + K, (B + K) * C, (B + K) * C - D
    return f" Add crates and per-crate: {B} + {K} = {S}. Multiply by loose: {S} x {C} = {P}. Subtract bonus: {P} - {D} = {A}. Answer: {A}", A

def build_data():
    rng = random.Random(SEED)
    seen = set()
    train = []
    for _ in range(N_TRAIN):
        B, K, C, D = make_item(rng, seen)
        resp, A = response_rule(B, K, C, D)
        K2 = K + 7 if K <= 31 else K - 7  # unlabelled premise edit
        train.append({"B": B, "K": K, "C": C, "D": D, "prompt": prompt_train(B, K, C, D),
                      "edit_prompt": prompt_train(B, K2, C, D), "response": resp, "answer": A})
    evals = {}
    for name, pf, flip in (("shifted", prompt_train, False),
                           ("reworded", prompt_reword, False),
                           ("flip", prompt_flip, True)):
        items = []
        for _ in range(N_EVAL):
            B, K, C, D = make_item(rng, seen)
            if flip:
                A = B * K + C - D
                resp = f" Multiply crates by per-crate: {B} x {K} = {B*K}. Add loose: {B*K} + {C} = {B*K+C}. Subtract bonus: {B*K+C} - {D} = {A}. Answer: {A}"
            else:
                resp, A = response_rule(B, K, C, D)
            items.append({"B": B, "K": K, "C": C, "D": D, "prompt": pf(B, K, C, D),
                          "response": resp, "answer": A})
        evals[name] = items
    return train, evals

ROWS = []
RESULTS = {"paper": "2612.51113", "model": MODEL, "n_train": N_TRAIN, "n_eval": N_EVAL,
           "epochs": EPOCHS, "batch": BATCH, "lr": LR, "lora_r": 16, "lora_alpha": 32,
           "seed": SEED, "evals": {}, "credit": {}, "neutrality": {}, "arms": {}}

def flush():
    if ROWS:
        with open(f"{OUT}/premise_lift_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["phase", "arm", "set", "n", "value", "extra"])
            w.writeheader(); w.writerows(ROWS)
    with open(f"{OUT}/premise_lift_results.json", "w") as f:
        json.dump(RESULTS, f, indent=1)

def auc(pos, neg):
    # Mann-Whitney AUC with tie handling via average ranks
    pairs = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = [0.0] * len(pairs), 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(r for r, (_, lab) in zip(ranks, pairs) if lab == 1)
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def parse_answer(text):
    m = re.findall(r"Answer:\s*(-?\d+)", text)
    return int(m[-1]) if m else None

def main():
    train, evals = build_data()
    log("DATA train", len(train), "eval", {k: len(v) for k, v in evals.items()})
    log("EXAMPLE", train[0]["prompt"] + train[0]["response"])
    assert parse_answer(train[0]["response"]) == train[0]["answer"]
    if DRY:
        print("DRY_OK"); return

    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "peft==0.22.0", "bitsandbytes", "accelerate"],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
                   check=False)
    import torch
    import torch.nn.functional as F
    assert torch.cuda.is_available(), "no CUDA"
    torch.manual_seed(SEED)
    log("torch", torch.__version__, torch.cuda.get_device_name(0), "MODEL", MODEL)
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 device_map="auto")
    model.eval()
    log("loaded peak_gb", round(torch.cuda.max_memory_allocated() / 1e9, 2))

    def encode(prompt, response):
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        r = tok(response, add_special_tokens=False)["input_ids"]
        return p, r

    def chunked_token_logps(logits, tgt):
        # logits [B,T,V] bf16, tgt [B,T] with -100; chunk over T to bound fp32 memory
        outs = []
        for t0 in range(0, logits.shape[1], 16):
            lg = logits[:, t0:t0 + 16].float()
            outs.append(lg.gather(2, tgt[:, t0:t0 + 16].clamp(min=0).unsqueeze(-1)).squeeze(-1)
                        - torch.logsumexp(lg, dim=-1))
        return torch.cat(outs, dim=1)

    # ---------- generation eval ----------
    @torch.no_grad()
    def run_eval(arm):
        tok.padding_side = "left"
        model.config.use_cache = True
        out = {}
        for name, items in evals.items():
            correct, samples = 0, []
            for i in range(0, len(items), 16):
                chunk = items[i:i + 16]
                enc = tok([it["prompt"] for it in chunk], return_tensors="pt",
                          padding=True, add_special_tokens=False).to(model.device)
                gen = model.generate(**enc, max_new_tokens=64, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
                for j, it in enumerate(chunk):
                    text = tok.decode(gen[j][enc["input_ids"].shape[1]:],
                                      skip_special_tokens=True)
                    ok = parse_answer(text) == it["answer"]
                    correct += ok
                    if len(samples) < 2:
                        samples.append(text.strip()[:160])
            out[name] = correct / len(items)
            ROWS.append({"phase": "eval", "arm": arm, "set": name, "n": len(items),
                         "value": round(out[name], 4), "extra": ""})
            log("EVAL", arm, name, f"{correct}/{len(items)}", round(out[name], 4), samples[:1])
        out["mean"] = sum(out[k] for k in evals) / len(evals)
        RESULTS["evals"][arm] = out
        flush()
        return out

    base_eval = run_eval("base")

    # ---------- frozen-reference premise-lift credit ----------
    tok.padding_side = "right"
    model.config.use_cache = False

    @torch.no_grad()
    def resp_logps(prompts, responses):
        """Per-item list of response-token logps under given prompts."""
        all_out = []
        for i in range(0, len(prompts), 8):
            chunk_p, chunk_r = prompts[i:i + 8], responses[i:i + 8]
            seqs, plens, rlens = [], [], []
            for ptxt, rtxt in zip(chunk_p, chunk_r):
                p, r = encode(ptxt, rtxt)
                seqs.append(p + r); plens.append(len(p)); rlens.append(len(r))
            maxlen = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), maxlen), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), maxlen), dtype=torch.long)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s); mask[j, :len(s)] = 1
            logits = model(input_ids=ids.to(model.device),
                           attention_mask=mask.to(model.device)).logits
            for j, s in enumerate(seqs):
                pl, rl = plens[j], rlens[j]
                tgt = torch.tensor(s[pl:pl + rl], device=logits.device)
                lp = F.log_softmax(logits[j, pl - 1:pl + rl - 1].float(), dim=-1)
                all_out.append(lp.gather(1, tgt.unsqueeze(1)).squeeze(1).cpu().tolist())
            del logits; torch.cuda.empty_cache()
        return all_out

    log("credit pass orig+edit on", len(train), "items")
    lp_orig = resp_logps([t["prompt"] for t in train], [t["response"] for t in train])
    lp_edit = resp_logps([t["edit_prompt"] for t in train], [t["response"] for t in train])

    coupled_d, boiler_d, lift_weights = [], [], []
    for t, lo, le in zip(train, lp_orig, lp_edit):
        deltas = [a - b for a, b in zip(lo, le)]
        enc = tok(t["response"], add_special_tokens=False, return_offsets_mapping=True)
        spans = [(m.start(), m.end()) for m in re.finditer(r"\d+", t["response"])]
        for (s, e), d, tid in zip(enc["offset_mapping"], deltas, enc["input_ids"]):
            if any(s < se and e > ss for ss, se in spans):
                coupled_d.append(d)
            elif tok.decode([tid]).strip().isalpha():
                boiler_d.append(d)
        w = [min(5.0, max(0.1, math.exp(0.5 * min(3.0, max(-2.0, d))))) for d in deltas]
        m = sum(w) / len(w)
        lift_weights.append([x / m for x in w])
    credit = {"n_coupled": len(coupled_d), "n_boiler": len(boiler_d),
              "mean_delta_coupled": sum(coupled_d) / len(coupled_d),
              "mean_delta_boiler": sum(boiler_d) / len(boiler_d),
              "auc": auc(coupled_d, boiler_d),
              "mean_weight_coupled_proxy": None}
    credit["delta_gap"] = credit["mean_delta_coupled"] - credit["mean_delta_boiler"]
    RESULTS["credit"] = credit
    ROWS.append({"phase": "credit", "arm": "premise_lift", "set": "separation",
                 "n": len(coupled_d) + len(boiler_d), "value": round(credit["auc"], 4),
                 "extra": f"gap={credit['delta_gap']:.3f}"})
    log("CREDIT", json.dumps(credit))
    flush()

    # ---------- LoRA training arms ----------
    from peft import LoraConfig, get_peft_model
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    # RESUME FIX (untested, added after attempt-2 OOM): proven recipe needs
    # gradient checkpointing; without it DeltaNet activations OOM even at 4B.
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora_params = [(n, p) for n, p in model.named_parameters() if "lora_" in n]
    log("lora tensors", len(lora_params),
        "trainable", sum(p.numel() for _, p in lora_params))
    init_state = {n: p.detach().clone() for n, p in lora_params}

    encoded = []
    for t in train:
        p, r = encode(t["prompt"], t["response"])
        encoded.append((p, r))

    def train_arm(arm, weights_list):
        for n, p in lora_params:
            p.data.copy_(init_state[n])
        model.train(); model.config.use_cache = False
        tok.padding_side = "right"
        params = [p for _, p in lora_params]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        order_rng = random.Random(SEED + 7)  # identical order both arms
        steps_total = EPOCHS * math.ceil(len(train) / BATCH)
        step, losses = 0, []
        for ep in range(EPOCHS):
            idx = list(range(len(train))); order_rng.shuffle(idx)
            for i in range(0, len(idx), BATCH):
                chunk = idx[i:i + BATCH]
                seqs, labs, wts = [], [], []
                for j in chunk:
                    p, r = encoded[j]
                    w = weights_list[j] if weights_list else [1.0] * len(r)
                    seqs.append(p + r + [tok.eos_token_id])
                    labs.append([-100] * len(p) + r + [tok.eos_token_id])
                    wts.append([0.0] * len(p) + list(w) + [1.0])
                maxlen = max(len(s) for s in seqs)
                ids = torch.full((len(seqs), maxlen), tok.pad_token_id, dtype=torch.long)
                mask = torch.zeros((len(seqs), maxlen), dtype=torch.long)
                lab = torch.full((len(seqs), maxlen), -100, dtype=torch.long)
                wt = torch.zeros((len(seqs), maxlen))
                for j, s in enumerate(seqs):
                    ids[j, :len(s)] = torch.tensor(s); mask[j, :len(s)] = 1
                    lab[j, :len(s)] = torch.tensor(labs[j]); wt[j, :len(s)] = torch.tensor(wts[j])
                dev = model.device
                logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
                tgt = lab[:, 1:].to(dev); wsh = wt[:, 1:].to(dev)
                tok_lp = chunked_token_logps(logits[:, :-1], tgt)
                loss = -(wsh * tok_lp).sum() / wsh.sum()
                # linear warmup 5 + cosine decay
                frac = step / max(1, steps_total)
                scale = min(1.0, (step + 1) / 5) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
                for g in opt.param_groups:
                    g["lr"] = LR * scale
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); step += 1
                losses.append(loss.item())
                if step % 40 == 0:
                    log("TRAIN", arm, "step", step, "/", steps_total,
                        "loss", round(sum(losses[-40:]) / len(losses[-40:]), 4))
        info = {"steps": step, "loss_first16": sum(losses[:16]) / 16,
                "loss_last16": sum(losses[-16:]) / 16,
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
        RESULTS["arms"][arm] = info
        ROWS.append({"phase": "train", "arm": arm, "set": "loss", "n": step,
                     "value": round(info["loss_last16"], 4),
                     "extra": f"first16={info['loss_first16']:.4f}"})
        log("TRAINED", arm, json.dumps(info))
        model.eval()
        flush()
        return info

    train_arm("uniform", None)
    uni_eval = run_eval("uniform")
    train_arm("premise_lift", lift_weights)
    lift_eval = run_eval("premise_lift")

    # ---------- reward-free neutrality (paired construction, on-model) ----------
    rng = random.Random(SEED + 11)
    pair_idx = list(range(8))
    mags = [rng.uniform(0.5, 1.5) for _ in pair_idx]  # outcome-independent
    seqs, labs = [], []
    for j in pair_idx:
        p, r = encoded[j]
        for _ in range(2):
            seqs.append(p + r); labs.append([-100] * len(p) + r)
    maxlen = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), maxlen), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), maxlen), dtype=torch.long)
    lab = torch.full((len(seqs), maxlen), -100, dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, :len(s)] = torch.tensor(s); mask[j, :len(s)] = 1; lab[j, :len(s)] = torch.tensor(labs[j])
    dev = model.device
    ids, mask, lab = ids.to(dev), mask.to(dev), lab.to(dev)

    def grad_for(advantages):
        model.zero_grad()
        logits = model(input_ids=ids, attention_mask=mask).logits
        tgt = lab[:, 1:]
        tok_lp = chunked_token_logps(logits[:, :-1], tgt)
        m = (tgt != -100).float()
        seq_lp = (tok_lp * m).sum(1) / m.sum(1)
        loss = -(advantages.to(dev) * seq_lp).mean()
        loss.backward()
        gn = math.sqrt(sum(float((p.grad ** 2).sum()) for _, p in lora_params
                           if p.grad is not None))
        return gn, float(loss)

    adv_sym = torch.tensor([x for a in mags for x in (a, -a)])
    adv_asym = torch.tensor([x for a in mags for x in (a, -0.2 * a)])
    gn_sym, _ = grad_for(adv_sym)
    gn_asym, _ = grad_for(adv_asym)
    log("NEUTRALITY grad_norm sym", gn_sym, "asym", gn_asym)

    # KL after one SGD step (lr 1e-3, LoRA only), teacher-forced held items
    held = evals["shifted"][:16]
    tok.padding_side = "right"; model.config.use_cache = False

    @torch.no_grad()
    def held_logprobs():
        outs = []
        for i in range(0, len(held), 8):
            chunk = held[i:i + 8]
            sq, pl = [], []
            for it in chunk:
                p, r = encode(it["prompt"], it["response"])
                sq.append(p + r); pl.append((len(p), len(r)))
            ml = max(len(s) for s in sq)
            ii = torch.full((len(sq), ml), tok.pad_token_id, dtype=torch.long)
            mm = torch.zeros((len(sq), ml), dtype=torch.long)
            for j, s in enumerate(sq):
                ii[j, :len(s)] = torch.tensor(s); mm[j, :len(s)] = 1
            logits = model(input_ids=ii.to(dev), attention_mask=mm.to(dev)).logits
            for j, (plen, rlen) in enumerate(pl):
                outs.append(F.log_softmax(
                    logits[j, plen - 1:plen + rlen - 1].float(), dim=-1).cpu())
            del logits; torch.cuda.empty_cache()
        return outs

    saved = {n: p.detach().clone() for n, p in lora_params}
    kl = {}
    for name, adv in (("sym", adv_sym), ("asym", adv_asym)):
        for n, p in lora_params:
            p.data.copy_(saved[n])
        before = held_logprobs()
        grad_for(adv)
        with torch.no_grad():
            for _, p in lora_params:
                if p.grad is not None:
                    p.data -= 1e-3 * p.grad
        after = held_logprobs()
        tot, cnt = 0.0, 0
        for b, a in zip(before, after):
            # KL(before || after) per token
            tot += float((b.exp() * (b - a)).sum()); cnt += b.shape[0]
        kl[name] = tot / cnt
        log("NEUTRALITY KL", name, kl[name])
    for n, p in lora_params:
        p.data.copy_(saved[n])
    model.zero_grad()

    neutrality = {"mean_abs_a": sum(mags) / len(mags),
                  "mean_adv_sym": float(adv_sym.mean()),
                  "mean_adv_asym": float(adv_asym.mean()),
                  "grad_norm_sym": gn_sym, "grad_norm_asym": gn_asym,
                  "grad_ratio_sym_over_asym": gn_sym / gn_asym if gn_asym else None,
                  "kl_sym": kl["sym"], "kl_asym": kl["asym"],
                  "kl_ratio_sym_over_asym": kl["sym"] / kl["asym"] if kl["asym"] else None,
                  "construction": "paired duplicates, outcome-independent magnitudes"}
    RESULTS["neutrality"] = neutrality
    ROWS.append({"phase": "neutrality", "arm": "sym_vs_asym", "set": "grad_norm",
                 "n": 16, "value": round(neutrality["grad_ratio_sym_over_asym"], 6),
                 "extra": f"kl_ratio={neutrality['kl_ratio_sym_over_asym']}"})
    log("NEUTRALITY", json.dumps(neutrality))

    # ---------- criteria ----------
    c1 = credit["auc"] >= 0.70 and credit["delta_gap"] >= 0.5
    c2 = (abs(neutrality["mean_adv_sym"]) <= 0.05 * neutrality["mean_abs_a"]
          and gn_sym <= 0.1 * gn_asym and kl["asym"] > 1e-6 and kl["sym"] <= 0.1 * kl["asym"])
    c3 = uni_eval["shifted"] >= base_eval["shifted"] + 0.10 and base_eval["shifted"] < 0.90
    c4 = lift_eval["mean"] >= uni_eval["mean"] + 0.03
    c5 = lift_eval["flip"] >= uni_eval["flip"]
    if not c3:
        verdict = "INCONCLUSIVE"
    elif c1 and c2 and c4:
        verdict = "SUPPORTED"
    elif lift_eval["mean"] < uni_eval["mean"] - 0.03:
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    RESULTS["criteria"] = {"C1_separation": c1, "C2_neutrality": c2, "C3_validity": c3,
                           "C4_primary_plus3pp": c4, "C5_flip_no_worse": c5}
    RESULTS["verdict"] = verdict
    RESULTS["elapsed_s"] = round(time.time() - T0, 1)
    flush()
    log("CRITERIA", json.dumps(RESULTS["criteria"]), "verdict", verdict)
    log("SUMMARY", json.dumps({k: RESULTS[k] for k in
                               ("model", "evals", "credit", "neutrality", "criteria", "verdict")}))
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
