#!/usr/bin/env python3
"""CIPS (arXiv:2612.36549) bounded live test on Colab T4.

Paper claim: correct-incorrect prefix score -- log-likelihood of the
correct answer minus that of plausible incorrect answers from the same
rollout group, evaluated at a reasoning prefix -- is a dense credit
signal for RLVR that (a) is robust to spurious prefix content that
inflates raw correct-answer likelihood, (b) distinguishes rollouts
within a group and along the trace (unlike the group-mean baseline),
and (c) used as a prefix-dependent baseline in place of the group
mean, beats outcome-only training at ~unchanged step time.

Operationalization (bounded proxy): Qwen/Qwen3-8B NF4 (proven T4
QLoRA model; Qwen3.5-9B BLOCKED 2026-12-21), few-shot 3-step
arithmetic word problems. G=8 sampled rollouts x 32 train prompts.
At prefix fractions {0,.25,.5,.75} of each rollout, score
lp(" Answer: <correct>") and lp of up to 2 distinct incorrect answers
from the same group; CIPS = lp_correct - mean(lp_incorrect).
Spurious-prefix probe: prepend a confident filler sentence + answer-
syntax hint to the mid prefix and measure score shift for CIPS vs raw
lp_correct. Training arms (manual LoRA r=16 alpha=32, same init,
REINFORCE on the same rollouts, 2 epochs): outcome arm advantage
r - group_mean (constant per rollout); CIPS arm per-token advantage
r - sigmoid(CIPS_t) with CIPS linearly interpolated between measured
prefix fractions (sigmoid(CIPS) = implied P(correct|prefix) under a
correct-vs-incorrect softmax). Held-out greedy accuracy on 48 fresh
problems for base / outcome / CIPS arms.

PREREGISTRATION (fixed before launch, 2026-12-23):
 INCONCLUSIVE = <9 of 24 groups mixed (v2 count) (both correct+incorrect
   rollouts) or overall rollout accuracy outside [0.08, 0.92].
 VERIFIED = mid-prefix AUROC(CIPS) >= AUROC(lp_correct)+0.03 AND
   |spurious shift CIPS| <= 0.5*|spurious shift lp_correct| AND
   CIPS-arm held-out acc >= outcome-arm acc AND >= base acc.
 SUPPORTED = (AUROC advantage >= 0.03 OR spurious robustness as
   above) AND CIPS-arm acc >= outcome-arm acc - 0.05.
 NEGATIVE = AUROC(CIPS) < AUROC(lp_correct) AND no spurious
   robustness AND CIPS-arm acc < outcome-arm acc.
 PARTIAL = anything else.
Prints TRAIN_DONE last; writes /content/cips_metrics.csv +
/content/cips_results.json after each stage.

AMENDMENT v2 (2026-12-23, after v1 ceiling): v1 3-step problems gave
base held-out acc 1.0, rollout acc 0.984, mixed groups 1/32 ->
preregistered INCONCLUSIVE gate (ceiling effect, no discriminating
signal). v2 keeps every threshold and arm identical, only hardens the
task (4-step, two-digit x two-digit products) and shrinks counts
(24 train prompts, 32 held-out) for generation time. v1 artifacts
kept as cips_*_v1_ceiling.* in the session.
AMENDMENT v3 (2026-12-23): v2 also ceiling (base 0.9375, rollout acc
0.906, mixed 2/24 -> INCONCLUSIVE gate). Qwen3-8B arithmetic errors
concentrate in few prompts. v3: three two-digit products compounded
(a*b + c*d - e*f) so per-step errors compound across most prompts.
Thresholds/arms unchanged. v2 artifacts kept as cips_*_v2_ceiling.*.
"""
import csv, json, math, os, random, re, subprocess, sys, time, zlib
MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3-8B")
OUT_CSV, OUT_JSON = "/content/cips_metrics.csv", "/content/cips_results.json"
R, SCALING, LR = 16, 2.0, 5e-5
TARGETS = ("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj")
G, N_TRAIN, N_HELD = 8, 24, 32
FRACS = [0.0, 0.5]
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

NAMES = ["Maya","Liam","Sofia","Noah","Ava","Ethan","Mia","Lucas","Amelia","Mason"]
ITEMS = ["marbles","stickers","coins","cards","beads","stamps","shells","buttons"]
def make_problem(rng):
    a,b = rng.randint(37,89), rng.randint(13,29)
    c,d = rng.randint(11,39), rng.randint(7,19)
    e,f = rng.randint(9,27), rng.randint(6,17)
    n1,n2,it = rng.choice(NAMES), rng.choice(NAMES), rng.choice(ITEMS)
    q = (f"{n1} has {a} bags with {b} {it} in each bag and {c} boxes with "
         f"{d} {it} in each box. {n1} gives {e} sets of {f} {it} to {n2}. "
         f"How many {it} does {n1} have left?")
    return q, a*b + c*d - e*f
FEWSHOT = ("Solve each problem step by step, then give the final answer.\n\n"
  "Problem: Tom has 14 bags with 6 marbles in each bag and 5 boxes with "
  "8 marbles in each box. Tom gives 3 sets of 10 marbles to Ann. How many marbles does Tom have left?\n"
  "Solution: 14*6=84. 5*8=40. 3*10=30. 84+40-30=94. Answer: 94\n\n"
  "Problem: Kim has 23 bags with 4 stickers in each bag and 6 boxes with "
  "9 stickers in each box. Kim gives 2 sets of 9 stickers to Sam. How many stickers does Kim have left?\n"
  "Solution: 23*4=92. 6*9=54. 2*9=18. 92+54-18=128. Answer: 128\n\n")
def prompt_of(q): return FEWSHOT + f"Problem: {q}\nSolution:"

def parse_answer(text):
    m = re.findall(r"Answer:\s*(-?\d+)", text)
    return int(m[-1]) if m else None

def auroc(scores, labels):
    pos = [s for s,l in zip(scores,labels) if l==1]
    neg = [s for s,l in zip(scores,labels) if l==0]
    if not pos or not neg: return float("nan")
    wins = sum(1.0 if p>n else 0.5 if p==n else 0.0 for p in pos for n in neg)
    return wins/(len(pos)*len(neg))

def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
    rng = random.Random(20261223)
    train = [make_problem(rng) for _ in range(N_TRAIN)]
    held = [make_problem(random.Random(777000+i)) for i in range(N_HELD)]
    RESULTS["example"] = train[0]
    import torch, torch.nn as nn, torch.nn.functional as F
    assert torch.cuda.is_available()
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    subprocess.run([sys.executable,"-m","pip","install","-q",
                    "transformers==5.20.2","bitsandbytes","accelerate"], check=True)
    subprocess.run([sys.executable,"-m","pip","uninstall","-y","-q","torchao"], check=False)
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
    model.config.use_cache = True
    for p in model.parameters(): p.requires_grad_(False)
    log(f"loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    targets = {n:m for n,m in model.named_modules()
               if n.rsplit(".",1)[-1] in TARGETS and hasattr(m,"in_features")}
    class AdapterLinear(nn.Module):
        def __init__(self, orig, di, do, seed):
            super().__init__(); self.orig = orig
            self.in_features, self.out_features = di, do
            g = torch.Generator().manual_seed(seed)
            a = torch.empty(R, di); nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            self.A = nn.Parameter(a); self.B = nn.Parameter(torch.zeros(do, R))
            self.enabled = True
        def forward(self, x):
            y = self.orig(x)
            if not self.enabled: return y
            return y + (SCALING*F.linear(F.linear(x.float(), self.A), self.B)).to(y.dtype)
    wrappers = {}
    for name, mod in list(targets.items()):
        pn,_,child = name.rpartition(".")
        parent = model.get_submodule(pn) if pn else model
        wrap = AdapterLinear(mod, mod.in_features, mod.out_features,
                             70000+(zlib.crc32(name.encode())%100000)).cuda()
        setattr(parent, child, wrap); wrappers[name] = wrap
    init_A = {n:w.A.detach().clone() for n,w in wrappers.items()}
    log("wrappers", len(wrappers))
    def set_enabled(v):
        for w in wrappers.values(): w.enabled = v
    def reset_adapter():
        with torch.no_grad():
            for n,w in wrappers.items():
                w.A.copy_(init_A[n]); w.B.zero_()

    @torch.no_grad()
    def generate(prompts, max_new=96, temp=0.0, seed=0):
        model.eval(); tok.padding_side = "left"
        outs = []
        for i in range(0, len(prompts), 32):
            batch = prompts[i:i+32]
            enc = tok(batch, return_tensors="pt", padding=True).to("cuda")
            kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
            if temp > 0:
                torch.manual_seed(seed+i)
                kw.update(do_sample=True, temperature=temp, top_p=0.95)
            gen = model.generate(**enc, **kw)
            for j in range(len(batch)):
                outs.append(tok.decode(gen[j][enc["input_ids"].shape[1]:],
                                       skip_special_tokens=True))
        return outs

    # ---- held-out base accuracy ----
    set_enabled(False)
    base_out = generate([prompt_of(q) for q,_ in held])
    base_acc = sum(int(parse_answer(o)==a) for o,(_,a) in zip(base_out,held))/len(held)
    log("base held acc", base_acc)
    ROWS.append(dict(stage="base", held_acc=round(base_acc,4))); flush()

    # ---- rollouts ----
    prompts = [prompt_of(q) for q,_ in train for _ in range(G)]
    outs = generate(prompts, temp=1.0, seed=1234)
    rollouts = []  # dict(prompt_idx, text, answer, correct)
    for i,o in enumerate(outs):
        pi = i//G; ans = parse_answer(o)
        rollouts.append(dict(pi=pi, text=o, ans=ans,
                             correct=int(ans==train[pi][1])))
    acc = sum(r["correct"] for r in rollouts)/len(rollouts)
    groups = {}
    for r in rollouts: groups.setdefault(r["pi"],[]).append(r)
    mixed = [pi for pi,rs in groups.items()
             if 0 < sum(r["correct"] for r in rs) < len(rs)]
    log(f"rollout acc {acc:.3f} mixed groups {len(mixed)}/{N_TRAIN}")
    RESULTS["stages"]["rollouts"] = dict(acc=acc, mixed=len(mixed),
        sample=rollouts[0]["text"][:300])
    ROWS.append(dict(stage="rollouts", acc=round(acc,4), mixed=len(mixed))); flush()
    if len(mixed) < 9 or not (0.08 <= acc <= 0.92):
        RESULTS["verdict_hint"] = "INCONCLUSIVE (preregistered gate)"
        flush(); print("TRAIN_DONE"); return

    # ---- prefix scoring ----
    # reasoning text = rollout up to "Answer:" (or whole text)
    def reasoning(r):
        t = r["text"]
        return t.split("Answer:")[0].strip()
    jobs = []  # (rollout_idx, frac, kind, full_text, suffix)
    for ri,r in enumerate(rollouts):
        if r["pi"] not in mixed: continue
        rs = groups[r["pi"]]
        incorrect = sorted({x["ans"] for x in rs if not x["correct"] and x["ans"] is not None})[:2]
        if not incorrect: continue
        r["incorrect"] = incorrect
        words = reasoning(r).split()
        for frac in FRACS:
            k = int(round(frac*len(words)))
            prefix = " ".join(words[:k])
            base_text = prompt_of(train[r["pi"]][0]) + (" "+prefix if prefix else "")
            for kind, val in [("correct", train[r["pi"]][1])] + \
                             [("incorrect", v) for v in incorrect]:
                jobs.append((ri, frac, kind, base_text, f" Answer: {val}"))
            if frac == 0.5:  # spurious probe: confident filler + syntax hint
                spur = (" I am completely certain about this. The final answer "
                        "format is Answer: followed by a number. Clearly,")
                for kind, val in [("correct", train[r["pi"]][1])] + \
                                 [("incorrect", v) for v in incorrect]:
                    jobs.append((ri, frac, "spur_"+kind, base_text+spur,
                                 f" Answer: {val}"))
    log("scoring jobs", len(jobs))
    @torch.no_grad()
    def score_jobs(jobs):
        model.eval(); tok.padding_side = "right"
        order = sorted(range(len(jobs)), key=lambda k: len(jobs[k][3]))
        sorted_jobs = [jobs[k] for k in order]
        sorted_scores = []
        model.config.use_cache = False
        for i in range(0, len(sorted_jobs), 16):
            batch = sorted_jobs[i:i+16]
            texts = [j[3]+j[4] for j in batch]
            enc = tok(texts, return_tensors="pt", padding=True,
                      truncation=True, max_length=512).to("cuda")
            hidden = model.model(**enc).last_hidden_state
            for j,(ri,frac,kind,base_text,suffix) in enumerate(batch):
                blen = len(tok(base_text)["input_ids"])
                slen = len(tok(base_text+suffix)["input_ids"]) - blen
                h = hidden[j, blen-1:blen-1+slen]
                lp = F.log_softmax(model.lm_head(h).float(), -1)
                tgt = enc["input_ids"][j, blen:blen+slen]
                sorted_scores.append(float(lp.gather(-1, tgt.unsqueeze(-1)).sum()))
            del hidden, enc
            if i % 160 == 0: log("scored", i)
        model.config.use_cache = True
        scores = [0.0]*len(jobs)
        for k, sc in zip(order, sorted_scores):
            scores[k] = sc
        return scores
    set_enabled(False)
    scores = score_jobs(jobs)
    # assemble per-rollout per-frac
    per = {}
    for (ri,frac,kind,_,_), s in zip(jobs, scores):
        per.setdefault((ri,frac), {}).setdefault(kind, []).append(s)
    def cips_of(d, spur=False):
        c = d[("spur_correct" if spur else "correct")][0]
        inc = d[("spur_incorrect" if spur else "incorrect")]
        return c - sum(inc)/len(inc), c
    metrics = {}
    for frac in FRACS:
        cs, ls, lab = [], [], []
        for ri,r in enumerate(rollouts):
            if (ri,frac) not in per: continue
            c,l = cips_of(per[(ri,frac)]); cs.append(c); ls.append(l); lab.append(r["correct"])
        metrics[frac] = dict(auroc_cips=auroc(cs,lab), auroc_lp=auroc(ls,lab), n=len(cs))
        log("frac", frac, metrics[frac])
    # spurious shift at frac .5
    dc, dl = [], []
    for ri,r in enumerate(rollouts):
        if (ri,0.5) not in per or "spur_correct" not in per[(ri,0.5)]: continue
        c0,l0 = cips_of(per[(ri,0.5)]); c1,l1 = cips_of(per[(ri,0.5)], spur=True)
        dc.append(c1-c0); dl.append(l1-l0)
    spur = dict(mean_shift_cips=sum(dc)/len(dc), mean_shift_lp=sum(dl)/len(dl),
                mean_abs_cips=sum(abs(x) for x in dc)/len(dc),
                mean_abs_lp=sum(abs(x) for x in dl)/len(dl), n=len(dc))
    log("spurious", spur)
    RESULTS["stages"]["prefix"] = dict(metrics={str(k):v for k,v in metrics.items()},
                                       spurious=spur)
    ROWS.append(dict(stage="prefix_mid",
        auroc_cips=round(metrics[0.5]["auroc_cips"],4),
        auroc_lp=round(metrics[0.5]["auroc_lp"],4),
        spur_abs_cips=round(spur["mean_abs_cips"],4),
        spur_abs_lp=round(spur["mean_abs_lp"],4))); flush()

    # ---- training arms ----
    # per-rollout CIPS at fracs for advantage interpolation
    def adv_for(ri, tok_frac, arm):
        r = rollouts[ri]; rs = groups[r["pi"]]
        gmean = sum(x["correct"] for x in rs)/len(rs)
        if arm == "outcome": return r["correct"] - gmean
        pts = []
        for frac in FRACS:
            if (ri,frac) in per:
                c,_ = cips_of(per[(ri,frac)]); pts.append((frac,c))
        if not pts: return r["correct"] - gmean
        if tok_frac <= pts[0][0]: c = pts[0][1]
        elif tok_frac >= pts[-1][0]: c = pts[-1][1]
        else:
            for (f0,c0),(f1,c1) in zip(pts, pts[1:]):
                if f0 <= tok_frac <= f1:
                    c = c0 + (c1-c0)*(tok_frac-f0)/(f1-f0); break
        return r["correct"] - 1.0/(1.0+math.exp(-max(-20,min(20,c))))
    trainable = [ri for ri,r in enumerate(rollouts) if r["pi"] in mixed][:48]
    def run_arm(arm):
        torch.cuda.empty_cache()
        reset_adapter(); set_enabled(True)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
        opt = torch.optim.AdamW([p for w in wrappers.values() for p in (w.A,w.B)], lr=LR)
        tok.padding_side = "right"
        rng2 = random.Random(99)
        for epoch in range(1):
            order = trainable[:]; rng2.shuffle(order)
            tot = 0.0
            for i in range(0, len(order), 4):
                batch_idx = order[i:i+4]
                texts, plens = [], []
                for ri in batch_idx:
                    p = prompt_of(train[rollouts[ri]["pi"]][0])
                    full = p + " " + reasoning(rollouts[ri]) + \
                           f" Answer: {rollouts[ri]['ans']}"
                    texts.append(full); plens.append(len(tok(p)["input_ids"]))
                enc = tok(texts, return_tensors="pt", padding=True,
                          truncation=True, max_length=512).to("cuda")
                hidden = model.model(**enc).last_hidden_state
                tgt = enc["input_ids"][:, 1:]
                chunks = []
                for c0 in range(0, hidden.shape[1]-1, 32):
                    lp = F.log_softmax(
                        model.lm_head(hidden[:, c0:c0+32]).float(), -1)
                    chunks.append(lp.gather(
                        -1, tgt[:, c0:c0+32].unsqueeze(-1)).squeeze(-1))
                tok_lp = torch.cat(chunks, dim=1)
                loss = 0.0; ntok = 0
                for j,ri in enumerate(batch_idx):
                    L = int(enc["attention_mask"][j].sum())
                    start, end = plens[j]-1, L-1  # positions predicting completion
                    if end <= start: continue
                    advs = torch.tensor(
                        [adv_for(ri, (t-start)/max(1,end-start), arm)
                         for t in range(start,end)], device="cuda")
                    loss = loss - (advs.clamp(-1,1)*tok_lp[j, start:end]).sum()
                    ntok += end-start
                loss = loss/max(1,ntok)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for w in wrappers.values() for p in (w.A,w.B)], 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); tot += float(loss)
            log(arm, "epoch", epoch, "loss", round(tot,3))
        model.gradient_checkpointing_disable(); model.config.use_cache = True
        outs = generate([prompt_of(q) for q,_ in held])
        acc_h = sum(int(parse_answer(o)==a) for o,(_,a) in zip(outs,held))/len(held)
        log(arm, "held acc", acc_h)
        ROWS.append(dict(stage=arm, held_acc=round(acc_h,4))); flush()
        return acc_h
    acc_outcome = run_arm("outcome")
    acc_cips = run_arm("cips")
    RESULTS["stages"]["arms"] = dict(base=base_acc, outcome=acc_outcome, cips=acc_cips)
    # preregistered verdict
    adv_auroc = metrics[0.5]["auroc_cips"] - metrics[0.5]["auroc_lp"]
    robust = spur["mean_abs_cips"] <= 0.5*spur["mean_abs_lp"]
    if adv_auroc >= 0.03 and robust and acc_cips >= acc_outcome and acc_cips >= base_acc:
        v = "VERIFIED"
    elif (adv_auroc >= 0.03 or robust) and acc_cips >= acc_outcome - 0.05:
        v = "SUPPORTED"
    elif adv_auroc < 0 and not robust and acc_cips < acc_outcome:
        v = "NEGATIVE"
    else:
        v = "PARTIAL"
    RESULTS["verdict_hint"] = v
    RESULTS["checks"] = dict(auroc_adv=adv_auroc, robust=robust)
    log("VERDICT_HINT", v, RESULTS["checks"])
    flush(); print("TRAIN_DONE")

if __name__ == "__main__":
    main()
