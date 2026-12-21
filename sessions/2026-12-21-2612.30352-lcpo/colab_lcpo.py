#!/usr/bin/env python3
"""LCPO (arXiv:2612.30352) bounded live test on Colab T4.

Paper claim: DPO enlarges the implicit-reward margin
u = r_w - r_l but has no restoring force along the reward level
v = (r_w + r_l)/2, so both rewards drift down (reward degeneration).
LCPO adds a relational hinge penalty
  L = L_DPO + lambda * max(0, E[gamma * r_l - r_w]),
r = beta * log(pi/pi_ref), with paper defaults beta=0.1,
gamma=0.2, lambda=1 (gamma=0 is the zero-anchor ablation).
It should arrest level collapse while preserving margin growth.

Operationalization (bounded proxy): 128 synthetic arithmetic
preference pairs (chosen = correct templated answer, rejected =
same template with a wrong sum), 64 held-out pairs (new numbers).
Qwen/Qwen3.5-9B NF4 QLoRA, manual LoRA r=16 alpha=32, A frozen /
B trains (disclosed simplification, same as recent sessions).
Reference logps cached with adapter disabled. Arms, identical init
and data order: dpo, lcpo (gamma=0.2), lcpo_g0 (gamma=0, secondary).
30 steps x batch 8 pairs, AdamW lr 8e-4 (deliberate overtraining of
a small pair set to reach the degeneration regime in one session).
Trajectory on held pairs at steps 0/10/20/30: r_w, r_l, margin,
level, pair accuracy; plus direct-answer CE probe.

PREREGISTRATION (fixed before launch, 2026-12-21), held pairs, final:
 INCONCLUSIVE = DPO margin gain < 0.5 or DPO level drop < 0.5
   (degeneration regime not reached; test cannot discriminate).
 SUPPORTED = degeneration induced (above) AND LCPO level at least
   0.3 above DPO level AND LCPO margin >= 80% of DPO margin AND
   LCPO pair accuracy >= DPO accuracy - 0.05.
 NEGATIVE = degeneration induced AND (LCPO level <= DPO level + 0.1
   OR LCPO margin < 50% of DPO margin).
 PARTIAL = anything else.
Restart disclosure (2026-12-21): a first attempt at 80 steps/arm
measured ~17 s/step (batch 16 seqs, gradient checkpointing on),
projecting past the 3600 s monitor budget; its DPO arm already
showed degeneration at step 20 (level -6.40, margin 10.24). The
experiment was shrunk (30 steps/arm) per the standing
shrink-the-experiment rule; verdict criteria below unchanged, same
account/session day. Attempt 2 (gradient checkpointing off) OOMed
on the first training step (14.54/14.56 GiB; Qwen3.5 hybrid
fallback kernels) = BLOCKED, so the standing automatic-fallback
rule applies: attempt 3 uses Qwen/Qwen3-8B (MODEL_ID env) with
gradient checkpointing restored, same steps/criteria.
Prints TRAIN_DONE last; writes /content/lcpo_metrics.csv +
/content/lcpo_results.json after each arm.
"""
import csv, json, math, os, random, subprocess, sys, time, zlib

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV, OUT_JSON = "/content/lcpo_metrics.csv", "/content/lcpo_results.json"
BATCH, LR, STEPS = 8, 8e-4, 30
BETA, LAM = 0.1, 1.0
R, SCALING = 16, 2.0
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
           "gate_proj", "up_proj", "down_proj")
ARMS = [("dpo", None), ("lcpo", 0.2), ("lcpo_g0", 0.0)]
T0 = time.time()
RESULTS = dict(model=MODEL, batch=BATCH, steps=STEPS, lr=LR, r=R,
               beta=BETA, lam=LAM, arms={})
ROWS = []


def build_pairs(n, seed):
    rng = random.Random(seed)
    pairs = []
    seen = set()
    while len(pairs) < n:
        a, b = rng.randint(13, 89), rng.randint(13, 89)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        delta = rng.choice([-9, -7, -5, -3, 3, 5, 7, 9])
        prompt = f"Question: What is {a} + {b}? Answer:"
        chosen = f" {a} plus {b} equals {a+b}, so the answer is {a+b}."
        rejected = (f" {a} plus {b} equals {a+b+delta}, "
                    f"so the answer is {a+b+delta}.")
        pairs.append((prompt, chosen, rejected))
    return pairs


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def flush():
    if ROWS:
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
            w.writeheader()
            w.writerows(ROWS)
    json.dump(RESULTS, open(OUT_JSON, "w"), indent=2)


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF",
                          "expandable_segments:True")
    train_pairs = build_pairs(128, 20261221)
    held_pairs = build_pairs(64, 777001)
    RESULTS["data"] = dict(n_train=len(train_pairs),
                           n_held=len(held_pairs),
                           example=train_pairs[0])
    import torch, torch.nn as nn, torch.nn.functional as F
    assert torch.cuda.is_available(), "no CUDA"
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "bitsandbytes", "accelerate"],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q",
                    "torchao"], check=False)
    log("deps installed")
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    log(f"model loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")
    backbone, lm_head = model.model, model.lm_head
    targets = {n: m for n, m in model.named_modules()
               if n.rsplit(".", 1)[-1] in TARGETS
               and hasattr(m, "in_features")}
    assert len(targets) >= 100, len(targets)

    class AdapterLinear(nn.Module):
        def __init__(self, orig, di, do, seed):
            super().__init__()
            self.orig = orig
            self.in_features, self.out_features = di, do
            g = torch.Generator().manual_seed(seed)
            a = torch.empty(R, di)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            self.register_buffer("A", a)
            self.B = nn.Parameter(torch.zeros(do, R))
            self.enabled = False

        def forward(self, x):
            y = self.orig(x)
            if not self.enabled:
                return y
            return y + (SCALING * F.linear(F.linear(x.float(), self.A),
                                           self.B)).to(y.dtype)

    wrappers = {}
    for name, mod in list(targets.items()):
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrap = AdapterLinear(mod, mod.in_features, mod.out_features,
                             70000 + (zlib.crc32(name.encode()) % 100000)).cuda()
        setattr(parent, child, wrap)
        wrappers[name] = wrap
    params = [w.B for w in wrappers.values()]
    RESULTS["params"] = dict(n_modules=len(targets),
                             n_trainable=sum(p.numel() for p in params))
    log("wrappers", len(wrappers), "trainable",
        RESULTS["params"]["n_trainable"])
    flush()

    def encode(prompt, answer):
        p = tok.encode(prompt, add_special_tokens=False)
        a = tok.encode(answer, add_special_tokens=False)
        return p + a, len(p)

    def seqs_of(pairs):
        out = []
        for prompt, chosen, rejected in pairs:
            out.append(encode(prompt, chosen))
            out.append(encode(prompt, rejected))
        return out

    train_seqs = seqs_of(train_pairs)
    held_seqs = seqs_of(held_pairs)

    def logps(batch):
        """Sum logp over answer tokens for each (seq, prompt_len)."""
        maxlen = max(len(b[0]) for b in batch)
        ids = torch.full((len(batch), maxlen), tok.pad_token_id,
                         dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for i, (seq, plen) in enumerate(batch):
            ids[i, :len(seq)] = torch.tensor(seq)
            attn[i, :len(seq)] = 1
        hidden = backbone(input_ids=ids.cuda(),
                          attention_mask=attn.cuda()).last_hidden_state
        logits = lm_head(hidden[:, :-1]).float()
        lp = F.log_softmax(logits, dim=-1)
        out = []
        for i, (seq, plen) in enumerate(batch):
            tgt = torch.tensor(seq[plen:], device=lp.device)
            out.append(lp[i, plen - 1:len(seq) - 1].gather(
                1, tgt.unsqueeze(1)).sum())
        return torch.stack(out)

    @torch.no_grad()
    def all_logps(seqs):
        model.eval()
        vals = []
        for i in range(0, len(seqs), 16):
            vals.extend(float(x) for x in logps(seqs[i:i + 16]))
        return vals

    # reference logps (adapter disabled = base model)
    for w in wrappers.values():
        w.enabled = False
    ref_train = all_logps(train_seqs)
    ref_held = all_logps(held_seqs)
    log("ref logps done; held chosen-ref mean",
        round(sum(ref_held[0::2]) / 64, 3),
        "rejected-ref mean", round(sum(ref_held[1::2]) / 64, 3))
    flush()

    def eval_held(tag, step):
        for w in wrappers.values():
            w.enabled = True
        with torch.no_grad():
            model.eval()
            model.gradient_checkpointing_disable()
            pol = all_logps(held_seqs)
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        rw = [BETA * (pol[i] - ref_held[i]) for i in range(0, 128, 2)]
        rl = [BETA * (pol[i] - ref_held[i]) for i in range(1, 128, 2)]
        margin = sum(a - b for a, b in zip(rw, rl)) / 64
        level = sum((a + b) / 2 for a, b in zip(rw, rl)) / 64
        acc = sum(1 for a, b in zip(rw, rl) if a > b) / 64
        row = dict(arm=tag, step=step,
                   r_w=round(sum(rw) / 64, 4), r_l=round(sum(rl) / 64, 4),
                   margin=round(margin, 4), level=round(level, 4),
                   pair_acc=round(acc, 4),
                   elapsed_s=round(time.time() - T0))
        ROWS.append(row)
        RESULTS["arms"].setdefault(tag, {}).setdefault(
            "trajectory", []).append(row)
        log("EVAL", json.dumps(row))
        flush()
        return row

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    for tag, gamma in ARMS:
        with torch.no_grad():
            for w in wrappers.values():
                w.enabled = True
                w.B.zero_()
        eval_held(tag, 0)
        rng = random.Random(555)
        order = list(range(128))
        seq_order = []
        while len(seq_order) < STEPS * BATCH:
            rng.shuffle(order)
            seq_order.extend(order)
        seq_order = seq_order[:STEPS * BATCH]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        losses = []
        model.train()
        for step in range(1, STEPS + 1):
            idx = seq_order[(step - 1) * BATCH:step * BATCH]
            batch = []
            for i in idx:
                batch.append(train_seqs[2 * i])
                batch.append(train_seqs[2 * i + 1])
            ref = torch.tensor(
                [ref_train[2 * i + j] for i in idx for j in (0, 1)],
                device="cuda")
            for p in params:
                p.grad = None
            pol = logps(batch)
            rw = BETA * (pol[0::2] - ref[0::2])
            rl = BETA * (pol[1::2] - ref[1::2])
            loss = -F.logsigmoid(rw - rl).mean()
            if gamma is not None:
                loss = loss + LAM * torch.clamp(
                    (gamma * rl - rw).mean(), min=0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(round(float(loss.detach()), 4))
            if step % 10 == 0:
                eval_held(tag, step)
                model.train()
        RESULTS["arms"][tag]["gamma"] = gamma
        RESULTS["arms"][tag]["train_loss_first4"] = round(
            sum(losses[:4]) / 4, 4)
        RESULTS["arms"][tag]["train_loss_last4"] = round(
            sum(losses[-4:]) / 4, 4)
        log("ARM DONE", tag, losses[0], "->", losses[-1])
        flush()

    # verdict per preregistration
    def final(tag):
        return RESULTS["arms"][tag]["trajectory"][-1]

    def initial(tag):
        return RESULTS["arms"][tag]["trajectory"][0]

    dpo, lcpo = final("dpo"), final("lcpo")
    margin_gain = dpo["margin"] - initial("dpo")["margin"]
    level_drop = initial("dpo")["level"] - dpo["level"]
    if margin_gain < 0.5 or level_drop < 0.5:
        verdict = "INCONCLUSIVE"
    elif (lcpo["level"] >= dpo["level"] + 0.3
          and lcpo["margin"] >= 0.8 * dpo["margin"]
          and lcpo["pair_acc"] >= dpo["pair_acc"] - 0.05):
        verdict = "SUPPORTED"
    elif (lcpo["level"] <= dpo["level"] + 0.1
          or lcpo["margin"] < 0.5 * dpo["margin"]):
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    RESULTS["verdict"] = verdict
    RESULTS["dpo_margin_gain"] = round(margin_gain, 4)
    RESULTS["dpo_level_drop"] = round(level_drop, 4)
    log("VERDICT", verdict, "margin_gain", margin_gain,
        "level_drop", level_drop)
    flush()
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
