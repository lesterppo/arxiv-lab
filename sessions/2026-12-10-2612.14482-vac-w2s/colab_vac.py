#!/usr/bin/env python3
"""VAC weak-to-strong (arXiv:2612.14482) bounded live test on Colab T4.

Paper claim (abstract): weak-teacher predictions inconsistent along semantic
constraints specified independently of the weak model give label-free lower
bounds on risk reduction from correcting weak labels; under exact target
validity, Markov/Laplacian inconsistency equals squared-risk gain from
smoothing, under approximate validity it stays a conservative lower bound
after a validity penalty; the minimax resolvent correction attenuates
constraint-violating directions and reduces to identity when validity
uncertainty is too large; validity-adjusted correction (VAC) selects
corrections from weak queries + predeclared validity budgets before training
the strong student; selecting by raw inconsistency can pick an invalid
constraint.

Bounded implementation (documented simplifications):
- Task: triple classification, gold A iff sum>1650 (arbitrary threshold,
  balanced). Each train item is a group of 4 permutations of one triple
  (256 groups/seed = 1024 prompts); held-out 256 fresh triples, 1 prompt each.
- Weak teacher (label-free, surface heuristic): p(A)=sigmoid((x1-550)/120),
  first element only. Local CPU calibration: weak acc ~0.70.
- VALID constraint: permutation group (label exactly invariant, validity
  budget delta=0 by construction/audit). INVALID constraint: random groups
  of 4 prompts (raw inconsistency HIGHER than valid in calibration,
  ~0.09 vs ~0.08, but true labels mixed; audited delta = fraction of
  mixed-label groups on a separate audit split, ~0.85).
- Correction: graph-Laplacian resolvent on group cliques,
  c = groupmean(p) + (p-groupmean(p))/(1+4*alpha), alpha in grid.
  Label-free certified gain under exact validity = mean((p-c)^2)
  (exact identity when y is group-constant, since group sums of p-c are 0).
  Validity-adjusted LB = certified gain - 2*sqrt(delta)*mean|p-c|
  (our penalty form; paper's exact penalty not in abstract).
  VAC picks (constraint, alpha) maximizing LB, identity if LB<=0.
  Raw-inconsistency picker picks constraint with larger mean((p-gm)^2)
  and alpha=5 (strong smoothing), ignoring validity.
- Student: Qwen/Qwen3.5-9B NF4 QLoRA r16/alpha32 (proven recipe
  transformers==5.20.2/peft==0.22.0), answer-token soft CE on the two
  answer logits, batch 16, 50 steps, lr 2e-4 cosine, 2 seeds.
  Arms/seed: raw_weak, vac, rawpick_invalid, gold (hard labels, ceiling).
  Base (no adapter) evaluated once.
- Metrics: label acc/Brier of weak/corrected/invalid labels vs gold
  (audit only, never used for selection except delta), inconsistency,
  certified gain + LB per constraint, held-out acc + gold margin per arm.

Pre-registered criteria:
- Premise: corrected-label acc >= weak-label acc + 5pp AND
  rawpick_invalid label acc <= weak-label acc - 3pp AND VAC selects the
  valid constraint with alpha>0 while raw inconsistency is higher for the
  invalid constraint.
- SUPPORTED: premise holds and vac student held-out acc >= raw_weak + 3pp
  (mean of seeds), margin also higher.
- NEGATIVE: premise holds but vac student acc <= raw_weak - 3pp.
- INCONCLUSIVE: premise fails, or |vac-raw_weak| < 3pp (student does not
  transmit the label gain at this scale), or gold student acc < 0.75
  (task not learnable in budget).
"""
import csv, json, math, os, random, subprocess, sys, time

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV, OUT_JSON = "/content/vac_metrics.csv", "/content/vac_results.json"
BATCH, STEPS, LR, SEEDS = 16, 50, 2e-4, [0, 1]
ALPHAS = [0.0, 0.5, 1.0, 2.0, 5.0, 20.0]
T0 = time.time()
RESULTS = dict(model=MODEL, batch=BATCH, steps=STEPS, lr=LR, seeds=SEEDS,
               arms={}, label_stats={})
ROWS = []

def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def flush():
    if ROWS:
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
            w.writeheader(); w.writerows(ROWS)
    with open(OUT_JSON, "w") as f:
        json.dump(RESULTS, f, indent=2)

def gen_groups(n, seed):
    rng = random.Random(seed); out = []
    while len(out) < n:
        t = tuple(rng.randint(100, 999) for _ in range(3))
        if len(set(t)) < 3:
            continue
        y = 1 if sum(t) > 1650 else 0
        vs = [t, (t[1], t[2], t[0]), (t[2], t[0], t[1]), (t[0], t[2], t[1])]
        out.append((vs, y))
    return out

def prompt(t):
    return f"Classify the triple {t[0]}, {t[1]}, {t[2]} ->"

def weak_p(t):
    return 1.0 / (1.0 + math.exp(-(t[0] - 550) / 120.0))

def correct(p, groups_idx, alpha):
    """Resolvent smoothing on group cliques; p list, groups_idx list of lists."""
    c = [0.0] * len(p)
    for idx in groups_idx:
        gm = sum(p[i] for i in idx) / len(idx)
        for i in idx:
            c[i] = gm + (p[i] - gm) / (1.0 + 4.0 * alpha)
    return c

def label_stats(p, y):
    acc = sum(int((pi > 0.5) == bool(yi)) for pi, yi in zip(p, y)) / len(y)
    brier = sum((pi - yi) ** 2 for pi, yi in zip(p, y)) / len(y)
    return round(acc, 4), round(brier, 4)

def build_seed_data(seed):
    groups = gen_groups(256, 100 + seed)
    prompts, y, p = [], [], []
    valid_idx = []
    for gi, (vs, gy) in enumerate(groups):
        valid_idx.append(list(range(gi * 4, gi * 4 + 4)))
        for v in vs:
            prompts.append(prompt(v)); y.append(gy); p.append(weak_p(v))
    rng = random.Random(900 + seed)
    perm = list(range(len(prompts))); rng.shuffle(perm)
    invalid_idx = [perm[i:i + 4] for i in range(0, len(perm), 4)]
    # audit split for validity delta of invalid constraint (separate groups)
    audit = gen_groups(128, 500 + seed)
    ay, ap = [], []
    for vs, gy in audit:
        for v in vs:
            ay.append(gy); ap.append(weak_p(v))
    rng2 = random.Random(950 + seed)
    aperm = list(range(len(ay))); rng2.shuffle(aperm)
    mixed = 0
    for i in range(0, len(aperm), 4):
        labs = {ay[j] for j in aperm[i:i + 4]}
        mixed += int(len(labs) > 1)
    delta_invalid = mixed / (len(aperm) / 4)
    test = gen_groups(256, 200 + seed)
    test_p = [prompt(vs[0]) for vs, _ in test]
    test_y = [gy for _, gy in test]

    def incons(idx_groups):
        return sum((p[i] - sum(p[j] for j in g) / len(g)) ** 2
                   for g in idx_groups for i in g) / len(p)
    stats = dict(seed=seed, weak_acc_brier=label_stats(p, y),
                 incons_valid=round(incons(valid_idx), 4),
                 incons_invalid=round(incons(invalid_idx), 4),
                 delta_valid=0.0, delta_invalid=round(delta_invalid, 4),
                 train_balance=round(sum(y) / len(y), 4))
    # VAC selection over both constraints x alphas
    best = None
    for name, idx_groups, delta in (("valid", valid_idx, 0.0),
                                    ("invalid", invalid_idx, delta_invalid)):
        for alpha in ALPHAS:
            c = correct(p, idx_groups, alpha)
            cert = sum((pi - ci) ** 2 for pi, ci in zip(p, c)) / len(p)
            pen = 2 * math.sqrt(delta) * sum(abs(pi - ci)
                                             for pi, ci in zip(p, c)) / len(p)
            lb = cert - pen
            stats[f"lb_{name}_a{alpha}"] = round(lb, 5)
            if best is None or lb > best[0]:
                best = (lb, name, alpha, c)
    lb, cname, alpha, vac_c = best
    if lb <= 0:
        cname, alpha, vac_c = "identity", 0.0, list(p)
    raw_c = correct(p, invalid_idx, 5.0)
    stats.update(vac_choice=cname, vac_alpha=alpha, vac_lb=round(lb, 5),
                 vac_label_acc_brier=label_stats(vac_c, y),
                 rawpick_label_acc_brier=label_stats(raw_c, y),
                 # exact-validity identity check: brier gain vs certified
                 brier_gain_vac=round(label_stats(p, y)[1] -
                                      label_stats(vac_c, y)[1], 5))
    log("LABEL_STATS", json.dumps(stats))
    return dict(prompts=prompts, y=y, p=p, vac_c=vac_c, raw_c=raw_c,
                test_p=test_p, test_y=test_y, stats=stats)

def install():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "peft==0.22.0", "bitsandbytes",
                    "accelerate"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q",
                    "torchao"], check=False)

def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    assert torch.cuda.is_available(), "no CUDA"
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    data = {s: build_seed_data(s) for s in SEEDS}
    for s in SEEDS:
        RESULTS["label_stats"][f"seed{s}"] = data[s]["stats"]
    flush()
    install(); log("deps installed")
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    a_id = tok.encode(" A", add_special_tokens=False)
    b_id = tok.encode(" B", add_special_tokens=False)
    assert len(a_id) == 1 and len(b_id) == 1, (a_id, b_id)
    ans_ids = [b_id[0], a_id[0]]  # index by y: y=1 -> A, y=0 -> B
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False; model.eval()
    log(f"model loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    def last_logits(m, enc):
        try:
            return m(**enc, logits_to_keep=1).logits[:, -1, :]
        except TypeError:
            return m(**enc).logits[:, -1, :]

    @torch.no_grad()
    def evaluate(seed):
        prompts, y = data[seed]["test_p"], data[seed]["test_y"]
        outs = []
        for i in range(0, len(prompts), 32):
            enc = tok(prompts[i:i + 32], return_tensors="pt",
                      padding=True).to("cuda")
            outs.append(last_logits(model, enc).float().cpu())
        lg = torch.cat(outs)[:, ans_ids]  # cols [B(y0), A(y1)]
        pred = lg.argmax(1).tolist()
        acc = sum(int(pr == t) for pr, t in zip(pred, y)) / len(y)
        gold = lg[range(len(y)), y]
        other = lg[range(len(y)), [1 - t for t in y]]
        return acc, float((gold - other).mean())

    def record(arm, seed):
        acc, mar = evaluate(seed)
        row = dict(arm=arm, seed=seed, acc=round(acc, 4),
                   margin=round(mar, 4), elapsed_s=round(time.time() - T0))
        ROWS.append(row); RESULTS["arms"][f"{arm}_s{seed}"] = row; flush()
        log("ARM", json.dumps(row)); return row

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    arms = ["raw_weak", "vac", "rawpick_invalid", "gold"]
    torch.manual_seed(1234)
    model = get_peft_model(model, lora, adapter_name=f"{arms[0]}_s0")
    for s in SEEDS:
        for arm in arms:
            if arm == arms[0] and s == 0:
                continue
            torch.manual_seed(1234)
            model.add_adapter(f"{arm}_s{s}", lora)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    with model.disable_adapter():
        record("base", 0)

    for s in SEEDS:
        d = data[s]
        targets = {"raw_weak": d["p"], "vac": d["vac_c"],
                   "rawpick_invalid": d["raw_c"],
                   "gold": [float(v) for v in d["y"]]}
        for arm in arms:
            name = f"{arm}_s{s}"
            model.set_adapter(name); model.train()
            params = [pp for pp in model.parameters() if pp.requires_grad]
            opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
            rng = random.Random(1000 + s)
            order = []
            while len(order) < STEPS * BATCH:
                idx = list(range(len(d["prompts"]))); rng.shuffle(idx)
                order += idx
            batches = [order[i * BATCH:(i + 1) * BATCH]
                       for i in range(STEPS)]
            tgt = targets[arm]  # p(A)=p(y=1)
            losses = []
            for step, idx in enumerate(batches):
                for gp in opt.param_groups:
                    if step < 4:
                        gp["lr"] = LR * (step + 1) / 4
                    else:
                        q = (step - 4) / max(1, STEPS - 4)
                        gp["lr"] = LR * (0.1 + 0.9 * 0.5 *
                                         (1 + math.cos(math.pi * q)))
                enc = tok([d["prompts"][i] for i in idx],
                          return_tensors="pt", padding=True).to("cuda")
                logits = last_logits(model, enc).float()[:, ans_ids]
                logp = F.log_softmax(logits, dim=-1)
                t = torch.tensor([tgt[i] for i in idx], device="cuda")
                soft = torch.stack([1 - t, t], dim=1)
                loss = -(soft * logp).sum(1).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); losses.append(float(loss.item()))
                if step % 10 == 0 or step == STEPS - 1:
                    log(name, "step", step, "loss", round(losses[-1], 4))
            model.eval()
            RESULTS.setdefault("train_loss", {})[name] = round(
                sum(losses[-8:]) / len(losses[-8:]), 4)
            record(arm, s)
    RESULTS["wall_sec"] = round(time.time() - T0)
    RESULTS["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    flush()
    log("SUMMARY", json.dumps(RESULTS["arms"]))
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
