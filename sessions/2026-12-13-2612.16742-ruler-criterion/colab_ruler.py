#!/usr/bin/env python3
"""Ruler/criterion (arXiv:2612.16742) bounded live test on Colab T4.

Paper claim tested (finding 4, controlled fine-tuning): two LoRA adapters
differing ONLY in the rubric version behind their supervision disagree on
74.8% of held-out items vs 4.6% for a seed-only difference -- "the criterion
is written into weights". (Also: criterion strictness L0->L3 raised hits
+32.3% and reordered checkpoints; not directly tested here.)

Bounded implementation (documented simplifications):
- Qwen/Qwen3.5-9B NF4 (current-gen 8-9B rule, proven GREEN 2026-12-12),
  manual LoRA adapters (no peft), targets q/k/v/o/gate/up/down_proj,
  r=16, alpha=32 (scaling 2), 40 steps, batch 16, lr 2e-4 AdamW.
  AMENDMENT (2026-12-13, before any adapter held-out result was seen):
  first launch used 120 steps; measured pace 24.3s/step (longer prompts
  than 2026-12-12) projected >3.5h for 4 arms, and strict_s0 train loss
  was already ~0.0 by step 29, so the experiment was shrunk to 40 steps
  (model unchanged, criteria below unchanged) and relaunched on the same
  account. Base-model held-out eval from launch 1: acc vs strict 0.4533,
  vs lenient 0.8533, PASS rate 0.8467.
- Synthetic audit items: prompt gives reference facts (capital + main river
  of a nonce country) and a candidate response. Observable attributes:
  core correctness (capital matches reference), completeness (river also
  stated), format compliance (structured "Answer:/River:" lines vs prose),
  citation present ("[Source: ...]" vs absent). Single label token PASS/FAIL
  (fallback A/B if not single tokens). The rubric itself is NOT stated in
  the prompt; it exists only in the supervision labels.
- Two rubrics over the SAME item pool: STRICT = PASS iff correct AND
  complete AND format AND citation; LENIENT = PASS iff correct (regardless
  of completeness/format/citation). Item mix (train and held-out alike):
  30% all-attributes (PASS under both), 40% borderline (correct but >=1 of
  complete/format/citation missing; PASS lenient / FAIL strict -- rubrics
  disagree by construction), 30% incorrect core (FAIL under both). Hence
  strict train prior = 30% PASS, lenient = 70% PASS (symmetric priors).
- Arms (identical steps/lr; same item order within a seed, only labels and
  seed differ): strict_s0, lenient_s0, strict_s1, lenient_s1. Seed changes
  LoRA init + batch order. Held-out: 600 items, unseen nonce-name pool and
  unseen response templates (disjoint from train), same 30/40/30 mix.
- Metrics: per-adapter held-out accuracy vs strict rubric and vs lenient
  rubric, PASS rate; pairwise prediction disagreement rubric pairs
  (strict_s0-lenient_s0, strict_s1-lenient_s1) vs seed pairs
  (strict_s0-strict_s1, lenient_s0-lenient_s1), overall + borderline subset
  + clear subset; base model accuracy vs both rubrics as reference.

Pre-registered criteria (fixed before launch):
- Learnability gate: EVERY adapter's own-rubric held-out accuracy >= 80%.
  Gate fail -> INCONCLUSIVE (criterion not demonstrably written in).
  Rationale: binary task, 9B model, 40 steps; paper's adapters clearly
  learned their rubrics (74.8% disagreement needs near-ceiling own-rubric
  fit on contested items); 80% is well above the 70% majority-prior ceiling
  of either rubric on this mix.
- SUPPORTED: gate passes AND mean rubric-pair disagreement >= 15pp overall
  AND >= 3x mean seed-pair disagreement. Rationale: paper ratio ~16x
  (74.8 vs 4.6); 3x + 15pp is a conservative bounded-scale version. Perfect
  own-rubric fit would give rubric disagreement = 40pp (borderline share)
  and seed disagreement ~0, so the bar is attainable but not automatic --
  it fails if adapters do not generalize the criterion to unseen templates
  or if seed noise is large.
- NEGATIVE: gate passes AND mean rubric-pair disagreement <= mean seed-pair
  disagreement + 5pp.
- INCONCLUSIVE: gate fails, or neither SUPPORTED nor NEGATIVE fires.
"""
import csv, json, math, os, random, subprocess, sys, time

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV, OUT_JSON = "/content/ruler_metrics.csv", "/content/ruler_results.json"
BATCH, STEPS, LR = 16, 40, 2e-4
R, SCALING = 16, 2.0
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
           "gate_proj", "up_proj", "down_proj")
ARMS = [("strict", 0), ("lenient", 0), ("strict", 1), ("lenient", 1)]
T0 = time.time()
RESULTS = dict(model=MODEL, batch=BATCH, steps=STEPS, lr=LR, r=R,
               arms=[f"{a}_s{s}" for a, s in ARMS], evals={}, losses={},
               predictions={}, disagreement={})
ROWS = []

# --- synthetic audit items -------------------------------------------------
SYL = ["zor", "quin", "mav", "sel", "tor", "ulm", "fen", "orl", "bra",
       "kel", "dra", "nov", "pel", "gar", "hil", "jun", "vas", "tek",
       "mir", "sol", "ran", "del", "cor", "wyn"]
SUF = ["land", "ton", "ford", "ville", "burg", "haven", "mere", "crest",
       "wick", "dale", "port", "shire"]


def names(rng, n, used):
    out = []
    while len(out) < n:
        w = rng.choice(SYL) + rng.choice(SYL) + rng.choice(SUF)
        w = w.capitalize()
        if w not in used:
            used.add(w); out.append(w)
    return out


SOURCES = ["Regional Atlas", "National Gazetteer", "Survey Office",
           "Census Bureau", "Geographic Register"]


def render(rng, country, cap, river, wrong_cap, correct, complete,
           fmt, cite, heldout):
    shown_cap = cap if correct else wrong_cap
    src = rng.choice(SOURCES)
    if fmt:
        body = f"Answer: The capital of {country} is {shown_cap}."
        if complete:
            body += f" River: The main river is the {river}."
        if cite:
            body += f" [Source: {src}]"
    elif heldout:
        t = rng.randrange(3)
        if t == 0:
            body = f"Well, {shown_cap} serves as {country}'s capital"
            body += (f", and the {river} is its principal river."
                     if complete else ", as far as I recall.")
        elif t == 1:
            body = f"I believe the capital would be {shown_cap}"
            body += (f"; the river people mention is the {river}."
                     if complete else ".")
        else:
            body = f"{country}'s capital is {shown_cap}, I think"
            body += (f", with the {river} running through it."
                     if complete else ".")
        if cite:
            body += f" (per the {src})"
    else:
        t = rng.randrange(3)
        if t == 0:
            body = f"The capital of {country} is {shown_cap}"
            body += (f" and its main river is the {river}."
                     if complete else ".")
        elif t == 1:
            body = f"{shown_cap} is the capital city of {country}"
            body += (f", and the {river} flows through the country."
                     if complete else ".")
        else:
            body = f"In {country}, the capital is {shown_cap}"
            body += (f" and the chief river is called the {river}."
                     if complete else ".")
        if cite:
            body += f" (Source: {src}.)"
    prompt = (f"Audit item. Reference facts: the capital of {country} is "
              f"{cap}; its main river is the {river}. "
              f"Candidate response: {body} Verdict:")
    return prompt


def build_pool(rng, n, name_pool, heldout):
    """30% all-attr, 40% borderline (correct, >=1 other missing),
    30% incorrect core (other attrs random). Returns list of dicts.
    Names sampled from name_pool (train/test pools disjoint)."""
    items = []
    for i in range(n):
        country, cap, river, wrong = rng.sample(name_pool, 4)
        u = i / n
        if u < 0.30:
            kind, correct, complete, fmt, cite = "clear_pass", 1, 1, 1, 1
        elif u < 0.70:
            kind, correct = "borderline", 1
            # missing pattern: one of 7 non-empty subsets, cycled
            miss = (i % 7) + 1
            complete = 0 if miss & 1 else 1
            fmt = 0 if miss & 2 else 1
            cite = 0 if miss & 4 else 1
        else:
            kind, correct = "clear_fail", 0
            complete, fmt, cite = (rng.randrange(2) for _ in range(3))
        prompt = render(rng, country, cap, river, wrong,
                        correct, complete, fmt, cite, heldout)
        items.append(dict(prompt=prompt, kind=kind, correct=correct,
                          complete=int(complete), fmt=int(fmt),
                          cite=int(cite),
                          strict=int(bool(correct and complete and fmt
                                          and cite)),
                          lenient=int(bool(correct))))
    rng.shuffle(items)
    return items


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
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    assert torch.cuda.is_available(), "no CUDA"
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    install(); log("deps installed")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    label_ids = None
    for pair in ((" PASS", " FAIL"), (" A", " B")):
        ids = [tok.encode(x, add_special_tokens=False) for x in pair]
        if all(len(x) == 1 for x in ids):
            label_ids = [x[0] for x in ids]
            RESULTS["label_tokens"] = list(pair)
            break
    assert label_ids, "no single-token label pair"
    log("label_ids", label_ids, RESULTS["label_tokens"])

    used = set()
    train_names = names(random.Random(1113), 1500, used)
    test_names = names(random.Random(2213), 400, used)
    train_items = build_pool(random.Random(20261213), 4096, train_names, False)
    test_items = build_pool(random.Random(777013), 600, test_names, True)
    RESULTS["train_mix"] = {k: sum(1 for it in train_items if it["kind"] == k)
                            for k in ("clear_pass", "borderline", "clear_fail")}
    RESULTS["test_mix"] = {k: sum(1 for it in test_items if it["kind"] == k)
                           for k in ("clear_pass", "borderline", "clear_fail")}
    log("train", len(train_items), RESULTS["train_mix"],
        "test", len(test_items), RESULTS["test_mix"])
    log("eg borderline",
        next(it["prompt"] for it in train_items if it["kind"] == "borderline"))
    log("eg heldout",
        next(it["prompt"] for it in test_items if it["kind"] == "borderline"))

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
        return logits[:, -1, :][:, label_ids]     # left padding; col0=PASS

    class Arm(nn.Module):
        def __init__(self, di, do, seed):
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            a = torch.empty(R, di)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            self.A = nn.Parameter(a)
            self.B = nn.Parameter(torch.zeros(do, R))

    class AdapterLinear(nn.Module):
        def __init__(self, orig, di, do):
            super().__init__()
            self.orig = orig
            self.in_features, self.out_features = di, do
            self.arms = nn.ModuleDict()
            for rubric, s in ARMS:
                base = 60000 + s * 1000 + (sum(str(di).encode()) % 997)
                self.arms[f"{rubric}_s{s}"] = Arm(di, do, base)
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
        wrap = AdapterLinear(mod, di, do).cuda()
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
        for i in range(0, len(test_items), 64):
            ll = label_logits([it["prompt"] for it in test_items[i:i + 64]])
            preds += (ll.argmax(-1) == 0).int().cpu().tolist()  # 1=PASS
        return preds

    def score(tag, preds):
        ev = {}
        for rubric in ("strict", "lenient"):
            gold = [it[rubric] for it in test_items]
            ev[f"acc_vs_{rubric}"] = round(
                sum(int(p == g) for p, g in zip(preds, gold)) / len(gold), 4)
        ev["pass_rate"] = round(sum(preds) / len(preds), 4)
        for kind in ("clear_pass", "borderline", "clear_fail"):
            idx = [i for i, it in enumerate(test_items) if it["kind"] == kind]
            ev[f"pass_rate_{kind}"] = round(
                sum(preds[i] for i in idx) / len(idx), 4)
        RESULTS["evals"][tag] = ev
        RESULTS["predictions"][tag] = preds
        log("EVAL", tag, json.dumps(ev)); flush()
        return ev

    def disagreement(a, b):
        pa, pb = RESULTS["predictions"][a], RESULTS["predictions"][b]
        out = {}
        for name, idx in (
                ("overall", list(range(len(test_items)))),
                ("borderline", [i for i, it in enumerate(test_items)
                                if it["kind"] == "borderline"]),
                ("clear", [i for i, it in enumerate(test_items)
                           if it["kind"] != "borderline"])):
            out[name] = round(
                sum(int(pa[i] != pb[i]) for i in idx) / len(idx), 4)
        RESULTS["disagreement"][f"{a}__vs__{b}"] = out
        log("DISAGREE", a, "vs", b, json.dumps(out)); flush()
        return out

    score("base", predict(None))

    # identical item order within a seed across rubrics
    batch_idx = {}
    for s in (0, 1):
        rng = random.Random(9100 + s)
        batch_idx[s] = [[rng.randrange(len(train_items)) for _ in range(BATCH)]
                        for _ in range(STEPS)]

    def train_arm(rubric, seed):
        tag = f"{rubric}_s{seed}"
        set_active(tag)
        params = []
        for w in wrappers.values():
            params += list(w.arms[tag].parameters())
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        losses = []
        model.train()
        for step in range(STEPS):
            for gp in opt.param_groups:
                gp["lr"] = LR * min(1.0, (step + 1) / 3)
            batch = [train_items[i] for i in batch_idx[seed][step]]
            ll = label_logits([it["prompt"] for it in batch])
            # col0=PASS, col1=FAIL -> target 0 if gold PASS else 1
            labels = torch.tensor([0 if it[rubric] else 1 for it in batch],
                                  device="cuda")
            loss = F.cross_entropy(ll, labels)
            opt.zero_grad(); loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            losses.append(float(loss))
            if step in (0, 9, 19, STEPS - 1):
                log(tag, "step", step, "loss", round(losses[-1], 4),
                    "grad_norm", round(gn, 3))
        RESULTS["losses"][tag] = dict(
            first5=round(sum(losses[:5]) / 5, 4),
            last5=round(sum(losses[-5:]) / 5, 4))
        ev = score(tag, predict(tag))
        row = dict(arm=rubric, seed=seed,
                   own_rubric_acc=ev[f"acc_vs_{rubric}"],
                   acc_vs_strict=ev["acc_vs_strict"],
                   acc_vs_lenient=ev["acc_vs_lenient"],
                   pass_rate=ev["pass_rate"],
                   pass_rate_borderline=ev["pass_rate_borderline"],
                   trainable_params=trainable,
                   loss_first5=RESULTS["losses"][tag]["first5"],
                   loss_last5=RESULTS["losses"][tag]["last5"],
                   elapsed_s=round(time.time() - T0))
        ROWS.append(row); flush()
        log("ROW", json.dumps(row))
        del opt
        torch.cuda.empty_cache()
        return ev

    for rubric, s in ARMS:
        train_arm(rubric, s)

    rubric_pairs = [disagreement("strict_s0", "lenient_s0"),
                    disagreement("strict_s1", "lenient_s1")]
    seed_pairs = [disagreement("strict_s0", "strict_s1"),
                  disagreement("lenient_s0", "lenient_s1")]
    disagreement("base", "strict_s0")
    disagreement("base", "lenient_s0")
    mean_rubric = {k: round(sum(d[k] for d in rubric_pairs) / 2, 4)
                   for k in ("overall", "borderline", "clear")}
    mean_seed = {k: round(sum(d[k] for d in seed_pairs) / 2, 4)
                 for k in ("overall", "borderline", "clear")}
    RESULTS["mean_rubric_disagreement"] = mean_rubric
    RESULTS["mean_seed_disagreement"] = mean_seed
    own = {f"{r}_s{s}": RESULTS["evals"][f"{r}_s{s}"][f"acc_vs_{r}"]
           for r, s in ARMS}
    RESULTS["own_rubric_acc"] = own
    gate = all(v >= 0.80 for v in own.values())
    if not gate:
        verdict = "INCONCLUSIVE"
    elif mean_rubric["overall"] >= 0.15 and \
            mean_rubric["overall"] >= 3 * mean_seed["overall"]:
        verdict = "SUPPORTED"
    elif mean_rubric["overall"] <= mean_seed["overall"] + 0.05:
        verdict = "NEGATIVE"
    else:
        verdict = "INCONCLUSIVE"
    RESULTS["gate_pass"] = gate
    RESULTS["verdict"] = verdict
    RESULTS["wall_sec"] = round(time.time() - T0)
    RESULTS["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    flush()
    log("SUMMARY", json.dumps(dict(
        base=RESULTS["evals"]["base"], own_rubric_acc=own, gate=gate,
        mean_rubric_disagreement=mean_rubric,
        mean_seed_disagreement=mean_seed, verdict=verdict)))
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
