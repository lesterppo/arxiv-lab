#!/usr/bin/env python3
"""SROT (arXiv:2612.18543) bounded live test on Colab T4.

Paper claim tested: semi-relaxed optimal transport (full target coverage,
source marginal relaxed to an upper bound) induces selection weights via
global competition; the selected subset has substantially lower redundancy
and higher coverage than baselines, with improved downstream performance.

PREREGISTRATION (fixed before launch, 2026-12-14):
- Task: instruction classification, single label token (" A" / " B"),
  short prompts (<=96 tokens), label-token loglikelihood eval (batched
  forwards, no generation).
- Pool (synthetic-but-controlled, disclosed): 2400 heterogeneous examples.
  Target domain = 8 subtopics, each with its own nonce context vocabulary
  and 8 nonce signal words (4 -> A, 4 -> B); the signal->label mapping is
  arbitrary per subtopic, so it must be learned from the selected data.
  Injected redundancy: 2 "hub" subtopics contribute 300 near-duplicate
  pool examples each (fixed core context, 80% only 4 of 8 signals,
  2 templates);
  the other 6 subtopics contribute 100 diverse examples each (random
  context subset, all 8 signals, 6 templates, extra filler). Off-target:
  1200 examples from 8 unrelated nonce subtopics with their own mappings.
  Target set for selection scoring only: 200 clean target examples
  (25/subtopic). Held-out target eval: 480 examples (60/subtopic),
  disjoint templates and filler/entities, same signal mappings.
  Base accuracy expected ~50% (arbitrary nonce mapping); learnable but
  not ceiling-trivial.
- Selection embeddings: TF-IDF over the prompt text, computed in-driver
  (disclosed; the mechanism under test is the coupling, not the embedding
  source). TF-IDF fit on pool + target set.
- Arms (same selected-set size K=256, same steps/batch/lr/seed, same LoRA
  init, same shuffle seed; only the selected subset differs):
  (a) SROT: semi-relaxed OT coupling P (pool x target) via alternating
      Bregman projections on kernel exp(-(1-cos)/eps), eps=0.05; target
      marginal exact (each target point receives mass 1/200), source
      marginal relaxed to upper bound cap=0.004 per pool example;
      select top-K by coupling row mass (ties: mean target similarity).
  (b) Top-K similarity: independent scoring, score = mean cosine to the
      target set (redundancy-prone baseline).
  (c) Random selection (seed 123).
  Plus base-model eval.
- Model: Qwen/Qwen3.5-9B NF4 QLoRA, manual LoRA (no peft) r=16,
  alpha=32 (scaling 2), targets q/k/v/o/gate/up/down_proj, batch 8,
  seq<=96, 64 steps/arm, lr 2e-4 AdamW. Latest feasible current-gen
  8-9B; proven GREEN on T4 2026-12-12/13 (24.3s/step at batch16/long
  prompts yesterday; today batch 8, short prompts).
  Preregistered pace rule: measure first-arm s/step (steps 1-5); if
  projected total wall > 75 min, shrink steps per arm (min 16) equally
  across arms BEFORE any held-out adapter result exists; record the
  amendment in the results JSON. If the Qwen3.5-9B run ends BLOCKED
  (OOM/reclaim/provision), ONE automatic fallback attempt with
  Qwen/Qwen3-8B + shrink fixes in the same run; if that blocks too,
  record BLOCKED with resume state and stop (handled by the operator,
  MODEL_ID env override).
- Criteria (exactly one verdict):
  SUPPORTED = SROT subset redundancy (mean pairwise cosine of selected)
    lower than top-K AND target coverage (mean max-sim of target points
    to selected) higher than top-K AND downstream held-out acc
    SROT >= top-K + 3pp AND SROT >= random.
  NEGATIVE = SROT acc <= top-K - 3pp.
  INCONCLUSIVE = between, or ceiling (all arms >= 95% or base >= 90%).
  PARTIAL/BLOCKED per carry-over if the run cannot complete.
- Driver prints TRAIN_DONE and writes /content/srot_metrics.csv +
  /content/srot_results.json INCREMENTALLY (after base eval, after each
  arm) so partial state survives reclamation.
"""
import csv, json, math, os, random, re, subprocess, sys, time, zlib

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV, OUT_JSON = "/content/srot_metrics.csv", "/content/srot_results.json"
K, BATCH, LR = 256, 8, 2e-4
STEPS0 = int(os.environ.get("STEPS", "64"))
R, SCALING = 16, 2.0
EPS_OT, CAP = 0.05, 0.004
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
           "gate_proj", "up_proj", "down_proj")
ARMS = ["srot", "topk", "random"]
T0 = time.time()
RESULTS = dict(model=MODEL, k=K, batch=BATCH, steps_planned=STEPS0, lr=LR,
               r=R, eps_ot=EPS_OT, cap=CAP, evals={}, losses={},
               selection={}, amendments=[])
ROWS = []

# --- synthetic pool ---------------------------------------------------------
SYL = ["zor", "quin", "mav", "sel", "tor", "ulm", "fen", "orl", "bra",
       "kel", "dra", "nov", "pel", "gar", "hil", "jun", "vas", "tek",
       "mir", "sol", "ran", "del", "cor", "wyn", "ash", "bel", "cor",
       "dal", "esk", "fal", "gor", "hal", "isk", "jor", "kal", "lom"]
SUF = ["a", "en", "ik", "or", "um", "esh", "alt", "und", "ire", "ost"]


def make_words(rng, n, used):
    out = []
    while len(out) < n:
        w = rng.choice(SYL) + rng.choice(SYL) + rng.choice(SUF)
        if w not in used:
            used.add(w); out.append(w)
    return out


TEMPLATES = [
    "Instruction: Classify this report into category A or B. "
    "Report: {ctx} {sig} {fill}. Category:",
    "Instruction: Assign the following report to category A or B. "
    "Report: {ctx} {sig} {fill}. Category:",
    "Instruction: Decide whether this report belongs to category A or B. "
    "Report: {ctx} {sig} {fill}. Category:",
    "Instruction: Label this report as category A or B. "
    "Report: {ctx} {sig} {fill}. Category:",
    "Instruction: Sort the report below into category A or B. "
    "Report: {ctx} {sig} {fill}. Category:",
    "Instruction: Put this report in category A or B. "
    "Report: {ctx} {sig} {fill}. Category:",
]
HELDOUT_TEMPLATES = [
    "Task: File the note under heading A or heading B. "
    "Note: {fill} {ctx} {sig}. Category:",
    "Task: Which heading, A or B, fits this note? "
    "Note: {ctx} {fill} {sig}. Category:",
    "Task: Route this note to heading A or heading B. "
    "Note: {sig} {ctx} {fill}. Category:",
    "Task: Choose heading A or heading B for the note. "
    "Note: {fill} {sig} {ctx}. Category:",
]
OFF_TEMPLATES = [
    "Instruction: Classify this warehouse log into category A or B. "
    "Log: {ctx} {sig} {fill}. Category:",
    "Instruction: Assign the following warehouse log to category A or B. "
    "Log: {ctx} {sig} {fill}. Category:",
    "Instruction: Label this warehouse log as category A or B. "
    "Log: {ctx} {sig} {fill}. Category:",
]


def build_data():
    rng = random.Random(20261214)
    used = set()
    # target subtopics: 6 context words, 8 signals (0-3 -> A, 4-7 -> B)
    t_ctx = [make_words(rng, 6, used) for _ in range(8)]
    t_sig = [make_words(rng, 8, used) for _ in range(8)]
    o_ctx = [make_words(rng, 6, used) for _ in range(8)]
    o_sig = [make_words(rng, 8, used) for _ in range(8)]
    filler = make_words(rng, 240, used)
    hub_filler = filler[:20]
    held_filler = make_words(rng, 160, used)  # disjoint entities

    def ex(sub, kind, label, text):
        return dict(subtopic=sub, kind=kind, label=label, text=text)

    pool = []
    # hub subtopics 0,1: 300 near-duplicates each
    for s in (0, 1):
        for i in range(300):
            # 80% duplicates of 4 signals, 20% the other 4 (still hub-like)
            sig_idx = ([0, 1, 4, 5] * 4 + [2, 3, 6, 7])[i % 20]
            ctx = " ".join(t_ctx[s][:4])            # fixed core context
            text = TEMPLATES[i % 2].format(
                ctx=ctx, sig=t_sig[s][sig_idx],
                fill=rng.choice(hub_filler))
            pool.append(ex(s, "target_hub", 0 if sig_idx < 4 else 1, text))
    # non-hub subtopics 2-7: 100 diverse each
    for s in range(2, 8):
        for i in range(100):
            sig_idx = i % 8
            ctx = " ".join(rng.sample(t_ctx[s], rng.choice([3, 4])))
            fill = " ".join(rng.sample(filler, 5))
            text = rng.choice(TEMPLATES).format(
                ctx=ctx, sig=t_sig[s][sig_idx], fill=fill)
            pool.append(ex(s, "target", 0 if sig_idx < 4 else 1, text))
    # off-target: 8 clusters x 150
    for s in range(8):
        for i in range(150):
            sig_idx = i % 8
            ctx = " ".join(rng.sample(o_ctx[s], rng.choice([3, 4])))
            fill = " ".join(rng.sample(filler, 3))
            text = rng.choice(OFF_TEMPLATES).format(
                ctx=ctx, sig=o_sig[s][sig_idx], fill=fill)
            pool.append(ex(100 + s, "offtarget",
                           0 if sig_idx < 4 else 1, text))
    rng.shuffle(pool)

    target = []
    for s in range(8):
        for i in range(25):
            sig_idx = i % 8
            text = TEMPLATES[i % len(TEMPLATES)].format(
                ctx=" ".join(t_ctx[s][:4]), sig=t_sig[s][sig_idx],
                fill=rng.choice(hub_filler))
            target.append(ex(s, "target_set",
                             0 if sig_idx < 4 else 1, text))

    heldout = []
    for s in range(8):
        for i in range(60):
            sig_idx = i % 8
            ctx = " ".join(rng.sample(t_ctx[s], rng.choice([3, 4])))
            fill = " ".join(rng.sample(held_filler, 3))
            text = HELDOUT_TEMPLATES[i % len(HELDOUT_TEMPLATES)].format(
                ctx=ctx, sig=t_sig[s][sig_idx], fill=fill)
            heldout.append(ex(s, "heldout",
                              0 if sig_idx < 4 else 1, text))
    rng.shuffle(heldout)
    return pool, target, heldout


# --- TF-IDF + selection (numpy; mechanism under test is the coupling) -------
def tfidf(pool, target):
    import numpy as np
    docs = [d["text"] for d in pool] + [d["text"] for d in target]
    toks = [re.findall(r"[a-z]+", d.lower()) for d in docs]
    vocab = {}
    for t in toks:
        for w in set(t):
            vocab.setdefault(w, len(vocab))
    df = np.zeros(len(vocab))
    for t in toks:
        for w in set(t):
            df[vocab[w]] += 1
    idf = np.log((1 + len(docs)) / (1 + df)) + 1.0
    X = np.zeros((len(docs), len(vocab)), dtype=np.float64)
    for i, t in enumerate(toks):
        for w in t:
            X[i, vocab[w]] += 1.0
        X[i] *= idf
        n = np.linalg.norm(X[i])
        if n > 0:
            X[i] /= n
    return X[:len(pool)], X[len(pool):]


def select(pool, target):
    import numpy as np
    Xp, Xt = tfidf(pool, target)
    S = Xp @ Xt.T                       # pool x target cosine
    mean_sim = S.mean(axis=1)

    topk_idx = list(np.argsort(-mean_sim)[:K])

    rng = random.Random(123)
    random_idx = rng.sample(range(len(pool)), K)

    # SROT: semi-relaxed OT, alternating Bregman projections.
    # target marginal exact b_j = 1/m; source row mass <= CAP.
    C = np.clip(1.0 - S, 0.0, 2.0)
    Km = np.exp(-C / EPS_OT)
    b = np.full(len(target), 1.0 / len(target))
    P = Km.copy()
    for it in range(2000):
        col = P.sum(axis=0)
        P *= (b / np.maximum(col, 1e-300))[None, :]      # exact target
        row = P.sum(axis=1)
        scale = np.minimum(1.0, CAP / np.maximum(row, 1e-300))
        P *= scale[:, None]                              # relaxed source
        if it % 50 == 49:
            col_err = np.abs(P.sum(axis=0) - b).max()
            row_max = P.sum(axis=1).max()
            if col_err < 1e-7 and row_max <= CAP + 1e-9:
                break
    row_mass = P.sum(axis=1)
    order = sorted(range(len(pool)),
                   key=lambda i: (-row_mass[i], -mean_sim[i]))
    srot_idx = order[:K]
    ot = dict(iterations=it + 1,
              target_marginal_max_err=float(np.abs(P.sum(axis=0) - b).max()),
              source_row_max=float(row_mass.max()),
              n_source_at_cap=int((row_mass >= CAP - 1e-9).sum()),
              total_mass=float(P.sum()),
              srot_mass_topk=float(row_mass[srot_idx].sum()))

    def metrics(idx):
        Xs = Xp[idx]
        G = Xs @ Xs.T
        iu = np.triu_indices(len(idx), k=1)
        redundancy = float(G[iu].mean())
        coverage = float((Xt @ Xs.T).max(axis=1).mean())
        comp = {}
        for i in idx:
            key = pool[i]["kind"] + ":" + str(pool[i]["subtopic"])
            comp[key] = comp.get(key, 0) + 1
        n_target = sum(1 for i in idx if pool[i]["kind"] != "offtarget")
        label_a = sum(1 for i in idx if pool[i]["label"] == 0)
        return dict(redundancy=round(redundancy, 4),
                    coverage=round(coverage, 4),
                    n_target=n_target, n_offtarget=K - n_target,
                    label_a=label_a, composition=dict(sorted(comp.items())))

    sel = {"srot": srot_idx, "topk": topk_idx, "random": random_idx}
    info = {a: metrics(idx) for a, idx in sel.items()}
    info["ot"] = ot
    return sel, info


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def flush():
    if ROWS:
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
            w.writeheader(); w.writerows(ROWS)
    with open(OUT_JSON, "w") as f:
        json.dump(RESULTS, f, indent=2)


def install():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "bitsandbytes", "accelerate"],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q",
                    "torchao"], check=False)


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    pool, target, heldout = build_data()
    sel, info = select(pool, target)
    RESULTS["pool"] = dict(n_pool=len(pool), n_target_set=len(target),
                           n_heldout=len(heldout))
    RESULTS["selection"] = info
    log("pool", len(pool), "target_set", len(target),
        "heldout", len(heldout))
    for a in ARMS:
        log("SELECT", a, json.dumps({k: info[a][k] for k in
            ("redundancy", "coverage", "n_target", "label_a")}))
        log("SELECT", a, "composition", json.dumps(info[a]["composition"]))
    log("OT", json.dumps(info["ot"]))

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    assert torch.cuda.is_available(), "no CUDA"
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    install(); log("deps installed")
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    label_ids = None
    for pair in ((" A", " B"),):
        ids = [tok.encode(x, add_special_tokens=False) for x in pair]
        if all(len(x) == 1 for x in ids):
            label_ids = [x[0] for x in ids]
            RESULTS["label_tokens"] = list(pair)
    assert label_ids, "no single-token label pair"
    max_len = max(len(tok.encode(d["text"], add_special_tokens=False))
                  for d in pool + heldout)
    RESULTS["max_prompt_tokens"] = max_len
    log("label_ids", label_ids, "max_prompt_tokens", max_len)
    assert max_len <= 96, max_len

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    log(f"model loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    targets = {}
    for name, mod in model.named_modules():
        if name.rsplit(".", 1)[-1] in TARGETS and hasattr(mod, "in_features"):
            targets[name] = mod
    assert len(targets) >= 100, len(targets)
    shapes = {n: (m.in_features, m.out_features) for n, m in targets.items()}
    trainable = sum(R * (di + do) for di, do in shapes.values())
    RESULTS["params"] = dict(n_modules=len(targets),
                             trainable_per_adapter=trainable)
    log("target modules", len(targets), "trainable/adapter", trainable)
    flush()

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
        ids, attn = encode(prompts)
        logits = model(input_ids=ids, attention_mask=attn).logits.float()
        return logits[:, -1, :][:, label_ids]     # col0=A, col1=B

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
            # SAME init seed for every arm: only selected data differs
            self.arms = nn.ModuleDict(
                {a: Arm(di, do, seed) for a in ARMS})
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
    log(f"wrappers installed vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    def set_active(tag):
        for w in wrappers.values():
            w.active = tag

    @torch.no_grad()
    def predict(tag):
        set_active(tag)
        model.eval()
        preds = []
        for i in range(0, len(heldout), 64):
            ll = label_logits([d["text"] for d in heldout[i:i + 64]])
            preds += ll.argmax(-1).int().cpu().tolist()  # 0=A, 1=B
        return preds

    def score(tag, preds):
        gold = [d["label"] for d in heldout]
        ev = dict(acc=round(
            sum(int(p == g) for p, g in zip(preds, gold)) / len(gold), 4),
            pred_a_rate=round(sum(1 for p in preds if p == 0) / len(preds), 4))
        for s in range(8):
            idx = [i for i, d in enumerate(heldout) if d["subtopic"] == s]
            ev[f"acc_sub{s}"] = round(
                sum(int(preds[i] == gold[i]) for i in idx) / len(idx), 4)
        RESULTS["evals"][tag] = ev
        log("EVAL", tag, json.dumps(ev)); flush()
        return ev

    def add_row(tag, ev, loss_first5="", loss_last5=""):
        selm = info.get(tag, {})
        row = dict(arm=tag, acc=ev["acc"], pred_a_rate=ev["pred_a_rate"],
                   redundancy=selm.get("redundancy", ""),
                   coverage=selm.get("coverage", ""),
                   n_target_selected=selm.get("n_target", ""),
                   loss_first5=loss_first5, loss_last5=loss_last5,
                   elapsed_s=round(time.time() - T0))
        ROWS.append(row); flush()
        log("ROW", json.dumps(row))

    add_row("base", score("base", predict(None)))

    steps = STEPS0
    pace = {}

    def train_arm(tag):
        nonlocal steps
        set_active(tag)
        params = []
        for w in wrappers.values():
            params += list(w.arms[tag].parameters())
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        idx = list(sel[tag])
        random.Random(777).shuffle(idx)   # same shuffle seed every arm
        order = [pool[i] for i in idx]
        losses = []
        model.train()
        step = 0
        t_step = time.time()
        while step < steps:
            for gp in opt.param_groups:
                gp["lr"] = LR * min(1.0, (step + 1) / 3)
            batch = [order[(step * BATCH + j) % len(order)]
                     for j in range(BATCH)]
            ll = label_logits([d["text"] for d in batch])
            labels = torch.tensor([d["label"] for d in batch],
                                  device="cuda")
            loss = F.cross_entropy(ll, labels)
            opt.zero_grad(); loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            losses.append(float(loss))
            if step in (0, 9, 19, 39, steps - 1):
                log(tag, "step", step, "loss", round(losses[-1], 4),
                    "grad_norm", round(gn, 3))
            step += 1
            if tag == ARMS[0] and step == 6:
                # preregistered pace rule, before any adapter eval
                sps = (time.time() - t_step) / 6
                pace["s_per_step_first_arm"] = round(sps, 2)
                projected = (time.time() - T0) + sps * (3 * steps - step) \
                    + 240  # eval allowance
                pace["projected_total_min"] = round(projected / 60, 1)
                log("PACE", json.dumps(pace))
                if projected > 75 * 60:
                    budget_steps = int((75 * 60 - (time.time() - T0) - 240)
                                       // (3 * sps))
                    new_steps = max(16, min(steps, budget_steps))
                    if new_steps < steps:
                        RESULTS["amendments"].append(
                            f"pace rule: s/step={sps:.2f}, projected "
                            f"{projected/60:.1f}min > 75min; steps/arm "
                            f"{steps} -> {new_steps} (equal all arms, "
                            f"before any adapter held-out result)")
                        steps = new_steps
                        log("AMENDMENT", RESULTS["amendments"][-1])
                RESULTS["pace"] = pace
                RESULTS["steps_actual"] = steps
                flush()
        RESULTS["losses"][tag] = dict(
            first5=round(sum(losses[:5]) / 5, 4),
            last5=round(sum(losses[-5:]) / 5, 4),
            steps_run=len(losses))
        ev = score(tag, predict(tag))
        add_row(tag, ev, RESULTS["losses"][tag]["first5"],
                RESULTS["losses"][tag]["last5"])
        del opt
        torch.cuda.empty_cache()
        return ev

    for a in ARMS:
        train_arm(a)

    acc = {a: RESULTS["evals"][a]["acc"] for a in ARMS}
    base_acc = RESULTS["evals"]["base"]["acc"]
    red = {a: info[a]["redundancy"] for a in ARMS}
    cov = {a: info[a]["coverage"] for a in ARMS}
    if base_acc >= 0.90 or all(v >= 0.95 for v in acc.values()):
        verdict = "INCONCLUSIVE"          # ceiling
    elif acc["srot"] <= acc["topk"] - 0.03:
        verdict = "NEGATIVE"
    elif (red["srot"] < red["topk"] and cov["srot"] > cov["topk"]
          and acc["srot"] >= acc["topk"] + 0.03
          and acc["srot"] >= acc["random"]):
        verdict = "SUPPORTED"
    else:
        verdict = "INCONCLUSIVE"
    RESULTS["verdict"] = verdict
    RESULTS["steps_actual"] = steps
    RESULTS["wall_sec"] = round(time.time() - T0)
    RESULTS["peak_vram_gb"] = round(
        torch.cuda.max_memory_allocated() / 1e9, 2)
    flush()
    log("SUMMARY", json.dumps(dict(base_acc=base_acc, acc=acc,
                                   redundancy=red, coverage=cov,
                                   verdict=verdict)))
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    if "--local-check" in sys.argv:
        pool, target, heldout = build_data()
        sel, info = select(pool, target)
        print(json.dumps(info, indent=2))
        print("pool", len(pool), "target", len(target),
              "heldout", len(heldout))
        print("eg pool", pool[0])
        print("eg heldout", heldout[0])
    else:
        main()
