#!/usr/bin/env python3
"""MARPO (arXiv:2612.20757) bounded live test on Colab T4.

Paper claim tested: for RLVR on classification with a limited label space,
binary correctness rewards give insufficient discrimination and likelihood
rewards ignore label competition; MARPO (margin-aware reward = length-
normalized token-level likelihood difference between the gold label and the
top incorrect label, plus a margin-aware curriculum prioritizing samples
near the decision boundary) gives consistent gains over standard GRPO.

PREREGISTRATION (fixed before launch, 2026-12-15):
- Task: 4-way classification, single label token (" A"/" B"/" C"/" D"),
  short prompts (<=96 tokens), label-logit eval (no generation).
- Data (synthetic-but-controlled, disclosed): each class owns 4 nonce
  signal words (16 total) with an arbitrary signal->label mapping that
  must be learned. A document contains 6 signal cues (shuffled) plus
  filler nonce words; the label is the majority-cue class. Difficulty
  mix: easy 6-0 (30%), medium 4-2 (40%), hard 3-2-1 plurality (30%) --
  the mixed-cue examples sit near the decision boundary by construction.
  Train pool 1024 (256/class), held-out eval 384 (96/class) with
  disjoint templates and disjoint filler vocabulary, same signal
  mapping and same difficulty mix. Base acc expected ~25%.
- Arms (same LoRA init/seed/steps/batch/lr; only reward + prompt
  sampling differ). Per prompt, G=8 labels are sampled from the softmax
  over the 4 label logits (temperature 1); group-normalized advantage
  adv = (r - mean) / max(std, 0.1), adv=0 if std < 1e-6; REINFORCE loss
  = -mean(adv * logp(sampled label)) over prompts x samples. No entropy
  bonus, no KL term (disclosed simplification of GRPO).
  (a) binary-GRPO: prompts sampled uniformly from the train pool;
      reward 1 if sampled == gold else 0.
  (b) MARPO: margin-aware curriculum + margin-aware reward.
      Curriculum: each step, score 64 random candidate prompts with a
      no-grad forward, take the 8 smallest-margin prompts
      (margin m = logp_gold - logp_top-incorrect; single label token,
      so the length-normalized likelihood difference is the logp
      difference), greedy with a label-diversity guard (skip a prompt
      whose label already has >=3 seats in the batch, relax if the
      batch cannot fill). Reward, graded by decision-boundary distance:
        r(y=gold)  =  0.5 + 0.5*tanh(m/2)                 in (0,1)
        r(y!=gold) = -(0.5 + 0.5*tanh((logp_y-logp_gold)/2)) in (-1,0)
      i.e. a correct sample earns more when the gold label beats its
      top competitor by more, and a wrong sample is punished most when
      it is the competitor beating the gold label, least when it is a
      far-below-gold label. NOTE (design constraint): under group-std
      normalization any two-valued reward is exactly equivalent to the
      binary reward, so the margin reward must differentiate among
      wrong labels to have any effect at all; the formulation above
      does. The curriculum's extra no-grad candidate forwards are a
      disclosed compute asymmetry (no gradient flows from them).
  Plus base-model eval. No SFT arm (pace).
- Model: Qwen/Qwen3.5-9B NF4 QLoRA, manual LoRA (no peft) r=16,
  alpha=32 (scaling 2), targets q/k/v/o/gate/up/down_proj, batch 8
  prompts (G=8 sampled labels each, one forward per prompt), seq<=96,
  96 steps/arm, lr 2e-4 AdamW (3-step warmup, then constant), grad clip
  1.0. Latest feasible current-gen 8-9B, proven GREEN on T4
  2026-12-12..14. Preregistered pace rule: measure binary-arm s/step
  (steps 1-6); project total wall assuming MARPO steps cost 1.5x
  binary steps (candidate scoring); if projected > 80 min, shrink
  steps/arm equally (min 48) BEFORE any held-out adapter result
  exists; record the amendment in the results JSON. If the Qwen3.5-9B
  run ends BLOCKED (OOM/reclaim/provision), ONE automatic fallback
  attempt with Qwen/Qwen3-8B + shrink fixes in the same run; if that
  blocks too, record BLOCKED with resume state and stop (handled by
  the operator, MODEL_ID env override).
- Criteria (exactly one verdict):
  SUPPORTED = MARPO held-out acc >= binary + 3pp.
  NEGATIVE = MARPO held-out acc <= binary - 3pp.
  INCONCLUSIVE = between, or ceiling/floor (both arms >= 95%, or both
    <= base + 5pp, i.e. neither learned).
  PARTIAL/BLOCKED per carry-over if the run cannot complete.
- Driver prints TRAIN_DONE and writes /content/marpo_metrics.csv +
  /content/marpo_results.json INCREMENTALLY (after base eval, after
  each arm) so partial state survives reclamation.
"""
import csv, json, math, os, random, subprocess, sys, time, zlib

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV, OUT_JSON = "/content/marpo_metrics.csv", "/content/marpo_results.json"
BATCH, G, LR = 8, 8, 2e-4
STEPS0 = int(os.environ.get("STEPS", "96"))
CAND = 64                      # MARPO curriculum candidate pool per step
R, SCALING = 16, 2.0
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
           "gate_proj", "up_proj", "down_proj")
ARMS = ["binary", "marpo"]
T0 = time.time()
RESULTS = dict(model=MODEL, batch=BATCH, group=G, steps_planned=STEPS0,
               lr=LR, r=R, cand_pool=CAND, evals={}, losses={},
               amendments=[])
ROWS = []

# --- synthetic data ---------------------------------------------------------
SYL = ["zor", "quin", "mav", "sel", "tor", "ulm", "fen", "orl", "bra",
       "kel", "dra", "nov", "pel", "gar", "hil", "jun", "vas", "tek",
       "mir", "sol", "ran", "del", "cor", "wyn", "ash", "bel", "dal",
       "esk", "fal", "gor", "hal", "isk", "jor", "kal", "lom"]
SUF = ["a", "en", "ik", "or", "um", "esh", "alt", "und", "ire", "ost"]
LABELS = ["A", "B", "C", "D"]


def make_words(rng, n, used):
    out = []
    while len(out) < n:
        w = rng.choice(SYL) + rng.choice(SYL) + rng.choice(SUF)
        if w not in used:
            used.add(w); out.append(w)
    return out


TRAIN_TEMPLATES = [
    "Instruction: Classify this report into category A, B, C or D. "
    "Report: {doc}. Category:",
    "Instruction: Assign the following report to category A, B, C or D. "
    "Report: {doc}. Category:",
    "Instruction: Decide whether this report belongs to category A, B, C "
    "or D. Report: {doc}. Category:",
    "Instruction: Label this report as category A, B, C or D. "
    "Report: {doc}. Category:",
    "Instruction: Sort the report below into category A, B, C or D. "
    "Report: {doc}. Category:",
    "Instruction: Put this report in category A, B, C or D. "
    "Report: {doc}. Category:",
]
HELDOUT_TEMPLATES = [
    "Task: File the note under heading A, B, C or D. Note: {doc}. "
    "Category:",
    "Task: Which heading, A, B, C or D, fits this note? Note: {doc}. "
    "Category:",
    "Task: Route this note to heading A, B, C or D. Note: {doc}. "
    "Category:",
    "Task: Choose heading A, B, C or D for the note. Note: {doc}. "
    "Category:",
]


def build_data():
    rng = random.Random(20261215)
    used = set()
    signals = [make_words(rng, 4, used) for _ in range(4)]  # per class
    train_filler = make_words(rng, 200, used)
    held_filler = make_words(rng, 160, used)                # disjoint

    def make_example(label, difficulty, templates, filler):
        others = [c for c in range(4) if c != label]
        rng.shuffle(others)
        if difficulty == "easy":
            counts = {label: 6}
        elif difficulty == "medium":
            counts = {label: 4, others[0]: 2}
        else:  # hard 3-2-1 plurality
            counts = {label: 3, others[0]: 2, others[1]: 1}
        cues = []
        for cls, n in counts.items():
            cues += [rng.choice(signals[cls]) for _ in range(n)]
        doc_words = cues + rng.sample(filler, 4)
        rng.shuffle(doc_words)
        text = rng.choice(templates).format(doc=" ".join(doc_words))
        return dict(label=label, difficulty=difficulty, text=text)

    def make_set(n_per_class, templates, filler):
        out = []
        for label in range(4):
            for i in range(n_per_class):
                frac = i / n_per_class
                diff = ("easy" if frac < 0.30 else
                        "medium" if frac < 0.70 else "hard")
                out.append(make_example(label, diff, templates, filler))
        rng.shuffle(out)
        return out

    train = make_set(256, TRAIN_TEMPLATES, train_filler)    # 1024
    heldout = make_set(96, HELDOUT_TEMPLATES, held_filler)  # 384
    return train, heldout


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
    train, heldout = build_data()
    RESULTS["data"] = dict(n_train=len(train), n_heldout=len(heldout))
    log("train", len(train), "heldout", len(heldout))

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
                  for d in train + heldout)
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
        return logits[:, -1, :][:, label_ids]     # cols A,B,C,D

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
            # SAME init seed for every arm: only reward+sampling differ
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
    def evaluate(tag):
        # NOTE (post-run fix, 2026-12-15): the executed run called
        # evaluate(None) for base, so RESULTS["evals"] keyed it "null"
        # in JSON and the final verdict block raised KeyError('base')
        # AFTER both arms and all evals had completed and been banked
        # incrementally. Verdict was computed post-hoc from the banked
        # numbers under the preregistered criteria (see README). The
        # two lines below are the fix; no rerun was done.
        set_active(None if tag == "base" else tag)
        model.eval()
        preds, margins = [], []
        for i in range(0, len(heldout), 64):
            chunk = heldout[i:i + 64]
            ll = label_logits([d["text"] for d in chunk])
            logp = F.log_softmax(ll, dim=-1)
            preds += ll.argmax(-1).int().cpu().tolist()
            for j, d in enumerate(chunk):
                gold = logp[j, d["label"]]
                top_inc = max(logp[j, c] for c in range(4)
                              if c != d["label"])
                margins.append(float(gold - top_inc))
        gold = [d["label"] for d in heldout]
        ev = dict(acc=round(
            sum(int(p == g) for p, g in zip(preds, gold)) / len(gold), 4),
            mean_margin=round(sum(margins) / len(margins), 4),
            pred_dist=[round(sum(1 for p in preds if p == c)
                             / len(preds), 4) for c in range(4)])
        for diff in ("easy", "medium", "hard"):
            idx = [i for i, d in enumerate(heldout)
                   if d["difficulty"] == diff]
            ev[f"acc_{diff}"] = round(
                sum(int(preds[i] == gold[i]) for i in idx) / len(idx), 4)
        RESULTS["evals"][tag] = ev
        log("EVAL", tag, json.dumps(ev)); flush()
        return ev

    def add_row(tag, ev, loss_first5="", loss_last5=""):
        row = dict(arm=tag, acc=ev["acc"], acc_easy=ev["acc_easy"],
                   acc_medium=ev["acc_medium"], acc_hard=ev["acc_hard"],
                   mean_margin=ev["mean_margin"],
                   loss_first5=loss_first5, loss_last5=loss_last5,
                   elapsed_s=round(time.time() - T0))
        ROWS.append(row); flush()
        log("ROW", json.dumps(row))

    add_row("base", evaluate("base"))

    steps = STEPS0
    pace = {}

    def margins_of(batch):
        """No-grad margin m = logp_gold - logp_top-incorrect per prompt."""
        with torch.no_grad():
            ll = label_logits([d["text"] for d in batch])
            logp = F.log_softmax(ll, dim=-1)
            out = []
            for j, d in enumerate(batch):
                top_inc = max(float(logp[j, c]) for c in range(4)
                              if c != d["label"])
                out.append(float(logp[j, d["label"]]) - top_inc)
            return out

    def train_arm(tag):
        nonlocal steps
        set_active(tag)
        params = []
        for w in wrappers.values():
            params += list(w.arms[tag].parameters())
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        rng = random.Random(777)          # same seed stream every arm
        gen = torch.Generator(device="cuda").manual_seed(777)
        losses, p_golds, entropies, batch_margins = [], [], [], []
        model.train()
        t_step = time.time()
        for step in range(steps):
            for gp in opt.param_groups:
                gp["lr"] = LR * min(1.0, (step + 1) / 3)
            if tag == "binary":
                batch = [train[rng.randrange(len(train))]
                         for _ in range(BATCH)]
            else:  # MARPO curriculum: smallest-margin candidates
                cands = [train[rng.randrange(len(train))]
                         for _ in range(CAND)]
                model.eval()
                ms = margins_of(cands)
                model.train()
                order = sorted(range(CAND), key=lambda i: ms[i])
                batch, label_count = [], [0, 0, 0, 0]
                for i in order:           # diversity guard: <=3/label
                    if len(batch) == BATCH:
                        break
                    if label_count[cands[i]["label"]] >= 3:
                        continue
                    batch.append(cands[i])
                    label_count[cands[i]["label"]] += 1
                for i in order:           # relax guard if needed
                    if len(batch) == BATCH:
                        break
                    if cands[i] not in batch:
                        batch.append(cands[i])
                batch_margins.append(
                    round(sum(sorted(ms)[:BATCH]) / BATCH, 4))
            ll = label_logits([d["text"] for d in batch])
            logp = F.log_softmax(ll, dim=-1)              # [B,4]
            probs = logp.exp().detach()
            gold = torch.tensor([d["label"] for d in batch],
                                device="cuda")
            sampled = torch.multinomial(probs, G, replacement=True,
                                        generator=gen)    # [B,G]
            with torch.no_grad():
                lp = logp.detach()
                m = torch.empty(BATCH, device="cuda")
                for j in range(BATCH):
                    top_inc = max(float(lp[j, c]) for c in range(4)
                                  if c != int(gold[j]))
                    m[j] = float(lp[j, gold[j]]) - top_inc
                if tag == "binary":
                    rew = (sampled == gold[:, None]).float()
                else:
                    # r(gold) = .5+.5*tanh(m/2);
                    # r(y) = -(.5+.5*tanh((logp_y-logp_gold)/2))
                    r_gold = 0.5 + 0.5 * torch.tanh(m / 2)          # [B]
                    lp_y = lp.gather(1, sampled)                    # [B,G]
                    r_wrong = -(0.5 + 0.5 * torch.tanh(
                        (lp_y - lp.gather(1, gold[:, None])) / 2))
                    rew = torch.where(sampled == gold[:, None],
                                      r_gold[:, None], r_wrong)
                mean = rew.mean(dim=1, keepdim=True)
                std = rew.std(dim=1, keepdim=True)
                adv = torch.where(std < 1e-6, torch.zeros_like(rew),
                                  (rew - mean) / torch.clamp(std, min=0.1))
            logp_sampled = logp.gather(1, sampled)        # [B,G] w/ grad
            loss = -(adv * logp_sampled).mean()
            opt.zero_grad(); loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            losses.append(float(loss))
            p_golds.append(float(probs.gather(
                1, gold[:, None]).mean()))
            entropies.append(float(
                -(probs * logp.detach()).sum(dim=1).mean()))
            if step in (0, 9, 19, 39, 63, steps - 1):
                log(tag, "step", step, "loss", round(losses[-1], 4),
                    "p_gold", round(p_golds[-1], 4),
                    "entropy", round(entropies[-1], 4),
                    "grad_norm", round(gn, 3))
            if tag == ARMS[0] and step == 5:
                # preregistered pace rule, before any adapter eval
                sps = (time.time() - t_step) / 6
                pace["s_per_step_binary"] = round(sps, 2)
                projected = (time.time() - T0) + sps * (steps - 6) \
                    + 1.5 * sps * steps + 240
                pace["projected_total_min"] = round(projected / 60, 1)
                log("PACE", json.dumps(pace))
                if projected > 80 * 60:
                    budget = int((80 * 60 - (time.time() - T0) - 240)
                                 // (2.5 * sps))
                    new_steps = max(48, min(steps, budget))
                    if new_steps < steps:
                        RESULTS["amendments"].append(
                            f"pace rule: s/step={sps:.2f}, projected "
                            f"{projected/60:.1f}min > 80min; steps/arm "
                            f"{steps} -> {new_steps} (equal both arms, "
                            f"before any adapter held-out result)")
                        steps = new_steps
                        log("AMENDMENT", RESULTS["amendments"][-1])
                RESULTS["pace"] = pace
                RESULTS["steps_actual"] = steps
                flush()
        def avg(xs):
            return round(sum(xs) / len(xs), 4) if xs else None
        RESULTS["losses"][tag] = dict(
            first5=avg(losses[:5]), last5=avg(losses[-5:]),
            p_gold_first5=avg(p_golds[:5]), p_gold_last5=avg(p_golds[-5:]),
            entropy_last5=avg(entropies[-5:]),
            batch_margin_first5=avg(batch_margins[:5]),
            batch_margin_last5=avg(batch_margins[-5:]),
            steps_run=len(losses),
            wall_s=round(time.time() - t_step))
        ev = evaluate(tag)
        add_row(tag, ev, RESULTS["losses"][tag]["first5"],
                RESULTS["losses"][tag]["last5"])
        del opt
        torch.cuda.empty_cache()
        return ev

    for a in ARMS:
        train_arm(a)

    acc = {a: RESULTS["evals"][a]["acc"] for a in ARMS}
    base_acc = RESULTS["evals"]["base"]["acc"]
    if (acc["binary"] >= 0.95 and acc["marpo"] >= 0.95) or \
            (acc["binary"] <= base_acc + 0.05
             and acc["marpo"] <= base_acc + 0.05):
        verdict = "INCONCLUSIVE"          # ceiling / floor
    elif acc["marpo"] >= acc["binary"] + 0.03:
        verdict = "SUPPORTED"
    elif acc["marpo"] <= acc["binary"] - 0.03:
        verdict = "NEGATIVE"
    else:
        verdict = "INCONCLUSIVE"
    RESULTS["verdict"] = verdict
    RESULTS["steps_actual"] = steps
    RESULTS["wall_sec"] = round(time.time() - T0)
    RESULTS["peak_vram_gb"] = round(
        torch.cuda.max_memory_allocated() / 1e9, 2)
    flush()
    log("SUMMARY", json.dumps(dict(base_acc=base_acc, acc=acc,
                                   verdict=verdict)))
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    if "--local-check" in sys.argv:
        train, heldout = build_data()
        from collections import Counter
        print("train", len(train), Counter(d["label"] for d in train),
              Counter(d["difficulty"] for d in train))
        print("heldout", len(heldout), Counter(d["label"] for d in heldout),
              Counter(d["difficulty"] for d in heldout))
        for d in train[:3] + heldout[:2]:
            print(d)
    else:
        main()
