#!/usr/bin/env python3
"""Merging RL Experts (arXiv:2612.24751) bounded live test on Colab T4.

Paper claims tested: merging weights of independently trained RL experts
largely preserves skills but produces superadditive drift (merged KL from
base = 1.21-1.97x the sum of individual experts' KLs); drift is
concentrated in a small set of parameter coordinates highly sensitive
under the base model and largely shared across experts; reverting those
coordinates to base values while retaining remaining updates at full
strength reduces drift 60-80%, outperforming uniform scaling at equal
parameter displacement while largely preserving merged capabilities.

PREREGISTRATION (fixed before launch, 2026-12-16):
- Model: Qwen/Qwen3.5-9B NF4 QLoRA, manual LoRA (no peft) r=16,
  alpha=32 (scaling 2), targets q/k/v/o/gate/up/down_proj. Latest
  feasible current-gen 8-9B, proven GREEN on T4 2026-12-12..15
  (loading/LoRA patterns reused from the 2026-12-15 MARPO session).
  A is FROZEN at a shared random init and only B trains: with a shared
  A, merging experts is exactly B_A + B_B (delta = scaling*(B_A+B_B)A),
  which makes the merge/revert/scale arms well-defined in B-coordinate
  space. Disclosed deviation from the paper's full-weight merging.
- Two experts, trained independently from the SAME A init (same seed),
  B zero-init, label-logit CE training (CE on the 4 label tokens
  " A".." D"), batch 16, lr 2e-4 AdamW (3-step warmup, constant),
  grad clip 1.0, 80 steps/expert planned. Pace rule: measure s/step
  over expert-A steps 1-6; if projected total > 85 min, shrink steps
  equally for both experts (min 48) BEFORE any held-out adapter result
  exists; record the amendment. Expert A: nonce 4-class task A (own
  signal vocab/templates/filler). Expert B: disjoint nonce 4-class
  task B (different signal vocab/templates/filler, same label tokens).
  Each task: 4 signal words/class (16 total), document = 6 signal cues
  + 4 filler, label = majority-cue class; difficulty mix easy 6-0
  (30%), medium 4-2 (40%), hard 3-2-1 plurality (30%). Train pool
  1024/task, held-out 256/task (64/class, disjoint templates+filler).
  Base acc expected ~25% on both.
- Arms: base, expertA, expertB, merged (B_A+B_B), reverted5 (merged B
  with top-5% sensitive coordinates zeroed back to base), uniform5
  (merged B scaled by s so displacement ||B_scaled-B_merged||_F equals
  ||B_reverted5-B_merged||_F, equal parameter displacement), and
  reverted1 (top-1%, secondary). Sensitivity proxy (disclosed, NOT the
  paper's base-model sensitivity): shared-coordinate score
  min(|B_A|,|B_B|) where signs agree, else 0 -- coordinates both
  experts moved in the same direction. Threshold is global across all
  B coordinates of all modules.
- Metrics: skill acc on held-out task A and task B (label-logit
  argmax, 256 each) for every arm; drift = mean KL(base || arm) over
  64 general English prompts (varied, from neither task), full
  next-token vocab, chunked, fp32 log_softmax. Diagnostics: B norms,
  flattened cosine(B_A,B_B), sign-agreement fraction, Jaccard overlap
  of top-5% |B_A| and |B_B| coordinate sets, displacement norms, s.
- Criteria (exactly one verdict):
  SUPPORTED = (i) merged retains skills: acc_A(merged) >=
    acc_A(expertA)-10pp AND acc_B(merged) >= acc_B(expertB)-10pp;
    (ii) superadditive drift: KL(merged)/(KL(A)+KL(B)) > 1.10;
    (iii) reversion cuts drift >=30% vs merged, skill drop vs merged
    <=5pp on both tasks, AND KL(reverted5) < KL(uniform5) at equal
    displacement.
  PARTIAL = (i)+(ii) hold but (iii) fails; or exactly one of (i)/(ii)
    holds with the other close (ratio in (1.0,1.10], or one task's
    retention misses by <=5pp).
  NEGATIVE = experts learned (each >= base+20pp on own task) and
    either drift ratio <= 1.0 (no superadditivity under a fair test)
    or merged skills collapse (retention misses by >10pp on both
    tasks, or merged within 5pp of base on both).
  INCONCLUSIVE = experts failed to learn (floor), or drift so small
    (KL(A)+KL(B) < 1e-4) that the ratio is numerically meaningless.
  BLOCKED/PARTIAL per carry-over if the run cannot complete; if the
  Qwen3.5-9B run ends BLOCKED (OOM/reclaim/provision), ONE automatic
  fallback attempt with Qwen/Qwen3-8B + shrink fixes in the same run
  (operator-handled, MODEL_ID env override); if that blocks too,
  record BLOCKED with resume state and stop.
- Driver prints TRAIN_DONE and writes /content/merge_metrics.csv +
  /content/merge_results.json INCREMENTALLY (after base eval, after
  each expert, after each merged-family arm) so partial state
  survives reclamation/monitor death.
"""
import csv, json, math, os, random, subprocess, sys, time, zlib

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV, OUT_JSON = "/content/merge_metrics.csv", "/content/merge_results.json"
BATCH, LR = 16, 2e-4
STEPS0 = int(os.environ.get("STEPS", "80"))
R, SCALING = 16, 2.0
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
           "gate_proj", "up_proj", "down_proj")
LABELS = ["A", "B", "C", "D"]
T0 = time.time()
RESULTS = dict(model=MODEL, batch=BATCH, steps_planned=STEPS0, lr=LR,
               r=R, arms={}, losses={}, diagnostics={}, amendments=[])
ROWS = []

# --- synthetic data: two disjoint nonce tasks -------------------------------
SYL_A = ["zor", "quin", "mav", "sel", "tor", "ulm", "fen", "orl", "bra",
         "kel", "dra", "nov", "pel", "gar", "hil", "jun"]
SYL_B = ["vas", "tek", "mir", "sol", "ran", "del", "cor", "wyn", "ash",
         "bel", "dal", "esk", "fal", "gor", "hal", "isk"]
SUF = ["a", "en", "ik", "or", "um", "esh", "alt", "und", "ire", "ost"]

TEMPLATES_A = [
    "Instruction: Classify this report into category A, B, C or D. "
    "Report: {doc}. Category:",
    "Instruction: Assign the following report to category A, B, C or D. "
    "Report: {doc}. Category:",
    "Instruction: Decide whether this report belongs to category A, B, C "
    "or D. Report: {doc}. Category:",
    "Instruction: Label this report as category A, B, C or D. "
    "Report: {doc}. Category:",
]
HELDOUT_A = [
    "Task: File the report under heading A, B, C or D. Report: {doc}. "
    "Category:",
    "Task: Which heading, A, B, C or D, fits this report? Report: {doc}. "
    "Category:",
]
TEMPLATES_B = [
    "Sort the following support ticket into queue A, B, C or D. "
    "Ticket: {doc}. Queue:",
    "Route this support ticket to queue A, B, C or D. Ticket: {doc}. "
    "Queue:",
    "Decide which queue, A, B, C or D, should handle this ticket. "
    "Ticket: {doc}. Queue:",
    "Assign the ticket below to queue A, B, C or D. Ticket: {doc}. "
    "Queue:",
]
HELDOUT_B = [
    "Triage: send the ticket to team A, B, C or D. Ticket: {doc}. Queue:",
    "Triage: which team, A, B, C or D, owns this ticket? Ticket: {doc}. "
    "Queue:",
]

GENERAL_PROMPTS = [
    "The history of the steam engine begins in the first century, when",
    "To make a good omelette, first whisk the eggs with a pinch of",
    "The Amazon rainforest is home to roughly ten percent of all",
    "In a small village by the sea, the fishermen gathered every morning to",
    "The quarterly earnings report showed that revenue grew by",
    "Photosynthesis is the process by which plants convert sunlight into",
    "She opened the old wooden door and stepped into a room filled with",
    "The capital of Australia is Canberra, which was chosen because",
    "When learning a new language, the most effective strategy is to",
    "The orchestra began the symphony with a slow movement that",
    "Regular exercise improves cardiovascular health by strengthening",
    "The treaty was signed in 1919 and established a new order in which",
    "To assemble the bookshelf, you will need a screwdriver and",
    "The stock market fell sharply on Tuesday after the central bank",
    "Mount Everest, the highest peak on Earth, rises about",
    "The novel opens with a young woman who has just inherited",
    "In economics, supply and demand describe the relationship between",
    "The chef seasoned the soup with fresh herbs, including basil and",
    "Astronomers have discovered a new exoplanet orbiting a star that is",
    "The city council voted on Thursday to approve a plan that would",
    "Learning to play the piano requires patience, practice, and",
    "The Amazon river flows through South America and empties into",
    "When the train finally arrived at the station, the passengers",
    "The human brain contains approximately eighty-six billion",
    "She decided to study medicine because she wanted to",
    "The ancient Romans built roads that connected their empire from",
    "A healthy diet should include plenty of vegetables, whole grains, and",
    "The software update fixes several bugs and introduces a feature that",
    "During the winter months, bears in northern forests typically",
    "The museum's new exhibition features paintings from the nineteenth",
    "If you want to improve your writing, the first step is to",
    "The committee reached a decision after several hours of debate about",
    "Water is composed of two hydrogen atoms bonded to",
    "The marathon runners set off at dawn, cheered on by crowds who",
    "In the garden, tomatoes grow best when they receive at least",
    "The professor explained that the theory of evolution by natural",
    "He saved enough money over five years to finally buy",
    "The Pacific Ocean is the largest ocean on Earth, covering about",
    "Good leaders listen carefully to their teams and make decisions that",
    "The recipe calls for two cups of flour, a teaspoon of baking",
    "Shakespeare wrote many famous plays, including Hamlet, Macbeth, and",
    "The hikers reached the summit just before sunset and could see",
    "Electric vehicles are becoming more popular because they offer",
    "The children built a tall tower out of wooden blocks and then",
    "In mathematics, a prime number is a whole number greater than",
    "The old lighthouse had guided ships safely to shore for over",
    "When baking bread, it is important to let the dough rise until",
    "The scientist published her findings in a journal after years of",
    "Travelers visiting Paris often begin their trip by seeing",
    "The company's new policy allows employees to work from home on",
    "Bees play a crucial role in agriculture because they pollinate",
    "The detective examined the footprints in the mud and concluded that",
    "Learning a musical instrument as an adult can be challenging, but",
    "The Great Wall of China was built over many centuries to protect",
    "She practiced her presentation several times before the meeting so that",
    "The river had flooded its banks after three days of heavy",
    "In a democracy, citizens have the right to vote in elections that",
    "The photographer waited patiently for the perfect light to capture",
    "Coffee originated in Ethiopia, where legend says a goat herder noticed",
    "The library will extend its opening hours during exam week to",
    "Healthy forests provide habitat for wildlife and help to regulate",
    "The engineer designed a bridge that could withstand earthquakes by",
    "When the orchestra finished playing, the audience rose to",
    "The farmer planted rows of corn in the spring and hoped that",
]


def make_words(rng, syl, n, used):
    out = []
    while len(out) < n:
        w = rng.choice(syl) + rng.choice(syl) + rng.choice(SUF)
        if w not in used:
            used.add(w); out.append(w)
    return out


def build_task(seed, syl, templates, held_templates, used):
    rng = random.Random(seed)
    signals = [make_words(rng, syl, 4, used) for _ in range(4)]
    train_filler = make_words(rng, syl, 200, used)
    held_filler = make_words(rng, syl, 160, used)

    def make_example(label, difficulty, tmpl, filler):
        others = [c for c in range(4) if c != label]
        rng.shuffle(others)
        if difficulty == "easy":
            counts = {label: 6}
        elif difficulty == "medium":
            counts = {label: 4, others[0]: 2}
        else:
            counts = {label: 3, others[0]: 2, others[1]: 1}
        cues = []
        for cls, n in counts.items():
            cues += [rng.choice(signals[cls]) for _ in range(n)]
        doc_words = cues + rng.sample(filler, 4)
        rng.shuffle(doc_words)
        return dict(label=label, difficulty=difficulty,
                    text=rng.choice(tmpl).format(doc=" ".join(doc_words)))

    def make_set(n_per_class, tmpl, filler):
        out = []
        for label in range(4):
            for i in range(n_per_class):
                frac = i / n_per_class
                diff = ("easy" if frac < 0.30 else
                        "medium" if frac < 0.70 else "hard")
                out.append(make_example(label, diff, tmpl, filler))
        rng.shuffle(out)
        return out

    return (make_set(256, templates, train_filler),          # 1024 train
            make_set(64, held_templates, held_filler))       # 256 held-out


def build_data():
    used = set()
    train_a, held_a = build_task(20261216, SYL_A, TEMPLATES_A, HELDOUT_A,
                                 used)
    train_b, held_b = build_task(20261217, SYL_B, TEMPLATES_B, HELDOUT_B,
                                 used)
    return train_a, held_a, train_b, held_b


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
    train_a, held_a, train_b, held_b = build_data()
    assert len(GENERAL_PROMPTS) == 64
    RESULTS["data"] = dict(n_train_per_task=len(train_a),
                           n_heldout_per_task=len(held_a),
                           n_general_prompts=len(GENERAL_PROMPTS))
    log("data ready; held-out", len(held_a), len(held_b))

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
    label_ids = [tok.encode(" " + c, add_special_tokens=False)
                 for c in LABELS]
    assert all(len(x) == 1 for x in label_ids), label_ids
    label_ids = [x[0] for x in label_ids]
    RESULTS["label_tokens"] = [" " + c for c in LABELS]
    max_len = max(len(tok.encode(d["text"], add_special_tokens=False))
                  for d in train_a + held_a + train_b + held_b)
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
    RESULTS["params"] = dict(
        n_modules=len(targets),
        trainable_B_per_expert=sum(R * do for di, do in shapes.values()),
        total_B_coords=sum(R * do for di, do in shapes.values()))
    log("target modules", len(targets), RESULTS["params"])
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

    LOGITS_TO_KEEP = [None]     # probed on first forward

    def last_logits(prompts):
        ids, attn = encode(prompts)
        if LOGITS_TO_KEEP[0] is None:
            try:
                out = model(input_ids=ids, attention_mask=attn,
                            logits_to_keep=1)
                if out.logits.shape[1] == 1:
                    LOGITS_TO_KEEP[0] = True
                    return out.logits[:, -1, :].float()
            except Exception as e:
                log("logits_to_keep probe failed:", type(e).__name__, e)
            LOGITS_TO_KEEP[0] = False
            log("logits_to_keep unsupported, slicing full logits")
        if LOGITS_TO_KEEP[0]:
            out = model(input_ids=ids, attention_mask=attn,
                        logits_to_keep=1)
            return out.logits[:, -1, :].float()
        out = model(input_ids=ids, attention_mask=attn)
        return out.logits[:, -1, :].float()

    def label_logits(prompts):
        return last_logits(prompts)[:, label_ids]

    class AdapterLinear(nn.Module):
        """Shared frozen A; single B slot set per arm (None = base)."""
        def __init__(self, orig, di, do, seed):
            super().__init__()
            self.orig = orig
            self.in_features, self.out_features = di, do
            g = torch.Generator().manual_seed(seed)
            a = torch.empty(R, di)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            self.register_buffer("A", a)          # frozen, shared
            self.B = nn.Parameter(torch.zeros(do, R))
            self.enabled = False

        def forward(self, x):
            y = self.orig(x)
            if not self.enabled:
                return y
            delta = F.linear(F.linear(x.float(), self.A), self.B)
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

    def set_B(bdict):
        """bdict: name->CPU tensor, or None for base."""
        with torch.no_grad():
            for name, w in wrappers.items():
                if bdict is None:
                    w.enabled = False
                else:
                    w.B.copy_(bdict[name].cuda())
                    w.enabled = True

    def snapshot_B():
        return {n: w.B.detach().cpu().clone() for n, w in wrappers.items()}

    @torch.no_grad()
    def skill_acc(held):
        model.eval()
        preds = []
        for i in range(0, len(held), 64):
            chunk = held[i:i + 64]
            ll = label_logits([d["text"] for d in chunk])
            preds += ll.argmax(-1).int().cpu().tolist()
        gold = [d["label"] for d in held]
        return round(sum(int(p == g) for p, g in zip(preds, gold))
                     / len(gold), 4)

    base_logp = [None]          # CPU fp32 [64, vocab]

    @torch.no_grad()
    def drift_kl(store_base=False):
        """Mean KL(base || current arm) over general prompts.

        NOTE (bug fix, 2026-12-16): the first launch keyed storage on
        `base_logp[0] is None`, which is only true for the first chunk;
        chunks 2-4 were compared against uninitialized memory and base
        KL exploded (~4e6). Caught at base eval / expertA step 0, run
        stopped and relaunched with the explicit store_base flag below;
        no adapter result existed yet. Disclosed in README.
        """
        model.eval()
        kls = []
        for i in range(0, len(GENERAL_PROMPTS), 16):
            chunk = GENERAL_PROMPTS[i:i + 16]
            logp = F.log_softmax(last_logits(chunk), dim=-1)   # fp32
            if store_base:
                if i == 0:
                    base_logp[0] = torch.empty(
                        len(GENERAL_PROMPTS), logp.shape[1])
                base_logp[0][i:i + len(chunk)] = logp.cpu()
                kls += [0.0] * len(chunk)
            else:
                assert base_logp[0] is not None
                bp = base_logp[0][i:i + len(chunk)].cuda()
                kl = (bp.exp() * (bp - logp)).sum(dim=-1)
                kls += kl.cpu().tolist()
        kls_sorted = sorted(kls)
        return (round(sum(kls) / len(kls), 6),
                round(kls_sorted[len(kls) // 2], 6))

    def eval_arm(tag, bdict, store_base=False):
        set_B(bdict)
        model.gradient_checkpointing_disable()
        acc_a, acc_b = skill_acc(held_a), skill_acc(held_b)
        kl, kl_med = drift_kl(store_base=store_base)
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        ev = dict(acc_taskA=acc_a, acc_taskB=acc_b, kl_mean=kl,
                  kl_median=kl_med, elapsed_s=round(time.time() - T0))
        RESULTS["arms"][tag] = ev
        ROWS.append(dict(arm=tag, acc_taskA=acc_a, acc_taskB=acc_b,
                         kl_mean=kl, kl_median=kl_med,
                         elapsed_s=ev["elapsed_s"]))
        log("EVAL", tag, json.dumps(ev)); flush()
        return ev

    eval_arm("base", None, store_base=True)
    assert RESULTS["arms"]["base"]["kl_mean"] == 0.0

    steps = STEPS0

    def train_expert(tag, train):
        nonlocal steps
        with torch.no_grad():
            for w in wrappers.values():
                w.B.zero_(); w.enabled = True
        params = [w.B for w in wrappers.values()]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        rng = random.Random(777)
        losses = []
        model.train()
        t_step = time.time()
        step = 0
        while step < steps:
            for gp in opt.param_groups:
                gp["lr"] = LR * min(1.0, (step + 1) / 3)
            batch = [train[rng.randrange(len(train))] for _ in range(BATCH)]
            ll = label_logits([d["text"] for d in batch])
            gold = torch.tensor([d["label"] for d in batch], device="cuda")
            loss = F.cross_entropy(ll, gold)
            opt.zero_grad(); loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            losses.append(float(loss))
            if step in (0, 9, 19, 39, 63, steps - 1):
                log(tag, "step", step, "loss", round(losses[-1], 4),
                    "grad_norm", round(gn, 3))
            step += 1
            if tag == "expertA" and step == 6:
                sps = (time.time() - t_step) / 6
                # remaining: 2 experts' steps + 6 arm evals (~150s each)
                projected = (time.time() - T0) + sps * (2 * steps - 6) \
                    + 6 * 150 + 120
                RESULTS["pace"] = dict(s_per_step=round(sps, 2),
                                       projected_total_min=round(
                                           projected / 60, 1))
                log("PACE", json.dumps(RESULTS["pace"]))
                if projected > 85 * 60:
                    budget = int((85 * 60 - (time.time() - T0) - 1020)
                                 // (2 * sps))
                    new_steps = max(48, min(steps, budget))
                    if new_steps < steps:
                        RESULTS["amendments"].append(
                            f"pace rule: s/step={sps:.2f}, projected "
                            f"{projected/60:.1f}min > 85min; steps/expert "
                            f"{steps} -> {new_steps} (equal both experts, "
                            f"before any adapter held-out result)")
                        steps = new_steps
                        log("AMENDMENT", RESULTS["amendments"][-1])
                RESULTS["steps_actual"] = steps
                flush()
        RESULTS["losses"][tag] = dict(
            first5=round(sum(losses[:5]) / len(losses[:5]), 4),
            last5=round(sum(losses[-5:]) / len(losses[-5:]), 4),
            steps_run=len(losses), wall_s=round(time.time() - t_step))
        snap = snapshot_B()
        del opt
        torch.cuda.empty_cache()
        flush()
        return snap

    B_A = train_expert("expertA", train_a)
    eval_arm("expertA", B_A)
    B_B = train_expert("expertB", train_b)
    eval_arm("expertB", B_B)

    # --- merge-family arms ---------------------------------------------------
    names = list(wrappers.keys())
    merged = {n: B_A[n] + B_B[n] for n in names}

    def flat(bdict):
        return torch.cat([bdict[n].flatten() for n in names])

    fa, fb, fm = flat(B_A), flat(B_B), flat(merged)
    score = torch.where(fa * fb > 0,
                        torch.minimum(fa.abs(), fb.abs()),
                        torch.zeros_like(fa))
    diag = dict(
        norm_B_A=round(float(fa.norm()), 4),
        norm_B_B=round(float(fb.norm()), 4),
        norm_B_merged=round(float(fm.norm()), 4),
        cosine_B_A_B_B=round(float(F.cosine_similarity(
            fa, fb, dim=0)), 4),
        sign_agree_frac=round(float((fa * fb > 0).float().mean()), 4),
        nonzero_score_frac=round(float((score > 0).float().mean()), 4))
    for k in (0.05, 0.01):
        ka = torch.topk(fa.abs(), int(k * len(fa))).indices
        kb = torch.topk(fb.abs(), int(k * len(fb))).indices
        sa, sb = set(ka.tolist()), set(kb.tolist())
        diag[f"top{int(k*100)}pct_jaccard"] = round(
            len(sa & sb) / len(sa | sb), 4)
    RESULTS["diagnostics"] = diag
    log("DIAG", json.dumps(diag)); flush()

    def reverted(k):
        n_top = int(k * len(score))
        thresh = torch.topk(score, n_top).values[-1]
        mask = score >= thresh          # >= may include ties; record count
        out, off = {}, 0
        for n in names:
            sz = merged[n].numel()
            m = mask[off:off + sz].reshape(merged[n].shape)
            out[n] = torch.where(m, torch.zeros_like(merged[n]), merged[n])
            off += sz
        disp = float((flat(out) - fm).norm())
        return out, disp, int(mask.sum())

    eval_arm("merged", merged)
    rev5, disp5, n_rev5 = reverted(0.05)
    s5 = 1.0 - disp5 / float(fm.norm())
    uniform5 = {n: merged[n] * s5 for n in names}
    RESULTS["diagnostics"].update(
        reverted5_coords=n_rev5, reverted5_disp=round(disp5, 4),
        uniform5_scale=round(s5, 4))
    flush()
    eval_arm("reverted5", rev5)
    eval_arm("uniform5", uniform5)
    rev1, disp1, n_rev1 = reverted(0.01)
    RESULTS["diagnostics"].update(
        reverted1_coords=n_rev1, reverted1_disp=round(disp1, 4))
    flush()
    eval_arm("reverted1", rev1)

    # --- verdict -------------------------------------------------------------
    A = RESULTS["arms"]
    kl_a, kl_b = A["expertA"]["kl_mean"], A["expertB"]["kl_mean"]
    kl_m, kl_r, kl_u = (A["merged"]["kl_mean"], A["reverted5"]["kl_mean"],
                        A["uniform5"]["kl_mean"])
    ratio = kl_m / (kl_a + kl_b) if (kl_a + kl_b) > 0 else float("nan")
    learned = (A["expertA"]["acc_taskA"] >= A["base"]["acc_taskA"] + 0.20
               and A["expertB"]["acc_taskB"] >= A["base"]["acc_taskB"] + 0.20)
    retain_a = A["merged"]["acc_taskA"] >= A["expertA"]["acc_taskA"] - 0.10
    retain_b = A["merged"]["acc_taskB"] >= A["expertB"]["acc_taskB"] - 0.10
    crit_i = retain_a and retain_b
    crit_ii = ratio > 1.10
    crit_iii = (kl_r <= 0.70 * kl_m
                and A["reverted5"]["acc_taskA"] >= A["merged"]["acc_taskA"] - 0.05
                and A["reverted5"]["acc_taskB"] >= A["merged"]["acc_taskB"] - 0.05
                and kl_r < kl_u)
    collapse = ((not retain_a and not retain_b)
                or (A["merged"]["acc_taskA"] <= A["base"]["acc_taskA"] + 0.05
                    and A["merged"]["acc_taskB"] <= A["base"]["acc_taskB"] + 0.05))
    if not learned or (kl_a + kl_b) < 1e-4:
        verdict = "INCONCLUSIVE"
    elif crit_i and crit_ii and crit_iii:
        verdict = "SUPPORTED"
    elif crit_i and crit_ii:
        verdict = "PARTIAL"
    elif ratio <= 1.0 or collapse:
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    RESULTS["criteria"] = dict(
        experts_learned=learned, retain_taskA=retain_a,
        retain_taskB=retain_b, crit_i_retention=crit_i,
        drift_ratio=round(ratio, 4), crit_ii_superadditive=crit_ii,
        reversion_drift_cut_frac=round(1 - kl_r / kl_m, 4) if kl_m else None,
        crit_iii_reversion=crit_iii, skills_collapse=collapse)
    RESULTS["verdict"] = verdict
    RESULTS["steps_actual"] = steps
    RESULTS["wall_sec"] = round(time.time() - T0)
    RESULTS["peak_vram_gb"] = round(
        torch.cuda.max_memory_allocated() / 1e9, 2)
    RESULTS["logits_to_keep"] = bool(LOGITS_TO_KEEP[0])
    flush()
    log("SUMMARY", json.dumps(dict(verdict=verdict,
                                   criteria=RESULTS["criteria"])))
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    if "--local-check" in sys.argv:
        from collections import Counter
        ta, ha, tb, hb = build_data()
        for nm, ds in [("trainA", ta), ("heldA", ha),
                       ("trainB", tb), ("heldB", hb)]:
            print(nm, len(ds), Counter(d["label"] for d in ds),
                  Counter(d["difficulty"] for d in ds))
        print("general prompts", len(GENERAL_PROMPTS))
        for d in ta[:2] + tb[:2]:
            print(d)
    else:
        main()
