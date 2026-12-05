#!/usr/bin/env python3
"""
Pessimistic Process Supervision for Medical Reasoning -- arXiv 2612.04036
(training track, V3 2026-12-05; Peter tapped run 15:59 HKT).

V3 vs Dec 4 retry: generator redesigned (staged README in goal
hidden_files/prm-v3-staged). Two interleaved tracks A/B with
independent carried/true/active state, so an inherited step's source
is NOT always the latest ERROR (v2: nearest-error oracle, 1.000 vs
source head 0.615); half of ERRORs are operand slips (locally correct
arithmetic, wrong operand) needing a cross-step check, so detection
F1 should come off ceiling (v2: 0.9946 vs binary 1.0, undetected
n=0); "Using {carried}," cue dropped. CPU-verified 2026-12-05:
invariants on 5,000 traces; 20,000 traces perfect detection
nearest-error 0.815 / first-error 0.662. Same format/MAX_STEPS=9,
same Qwen3.5-9B NF4 QLoRA r=32/alpha=64, TRAIN_N 600, OPT_STEPS 150,
two arms (pessimistic 3-label+source, binary) as the retry.
Criteria fixed in advance: source accuracy must beat BOTH heuristics;
undetected-source subset reported with n, gated only if n>=20;
error F1 vs binary reported, not gated.
Honest limit: two tracks deviate from the paper's single chain; v3
tests the source-attribution mechanism, not the MedQA claim.
2612.04036 verdict stays PARTIAL whatever v3 does.
Outputs (to /content): pess_prm_metrics_v3.csv,
pess_prm_results_v3.json, pess_prm_progress_v3.json.
Done marker: TRAIN_DONE (last line).

---
ORIGINAL RETRY HEADER FOLLOWS:
Pessimistic Process Supervision for Medical Reasoning — arXiv 2612.04036
(training track, 2026-12-03; RETRY staged 2026-12-04, not yet run).

RETRY vs Dec 3 run: OPT_STEPS 60 -> 150, TRAIN_N 240 -> 600,
new-error-while-active 0.05 -> 0.20 (inherit 0.85 -> 0.70, correction
0.10 unchanged) so traces carry multiple independent errors, operands
2-12 -> 2-29 (harder multi-digit arithmetic), and each arm unloads
its LoRA adapter before the next arm (kills the PEFT double-wrap
warning the Dec 3 binary arm hit). All other config identical.

Core claim tested: a PRM that predicts THREE step labels (correct /
error / inherited) plus, for inherited steps, the SOURCE index of the
error, beats binary and naive-pessimistic PRMs on step error detection
and lets revision restart at the predicted source instead of the first
flagged step (paper: MedQA SC+RM 77.85 vs 73.76/71.01; revision
predicted-source 83.03 vs first-error 77.06; source accuracy 84.1% vs
first-error 54.6% / nearest-error 69.2%; error-detection F1 0.852 vs
0.688/0.754).

Scale shrink (standing rule: shrink the EXPERIMENT, never the model):
the paper trains on 162,848 judge-annotated MedQA traces on 4x H100
(Qwen3-8B, LoRA r=32/alpha=64, eff. batch 64, 3 epochs). The paper's
code / trained PRM / traces are "will release" -- no repo link exists,
so this run uses SYNTHETIC arithmetic reasoning traces with known
injected errors (same label/source structure as the paper's Markov
labelling: an error step, later steps inheriting it, correct steps that
do not continue it, and explicit corrections). 600 train / 120
held-out traces, 3-9 steps each, Qwen3.5-9B NF4 QLoRA, two runs sharing
one frozen backbone load:
  (1) pessimistic run: LoRA r=32/alpha=64 (the paper's rank) on
      attention+FFN, label head (3-way) + source head (M=9) trained in
      full, loss = label CE + 1.0 * source CE (source loss only on
      inherited steps), ~150 optimizer steps, eff. batch 8 traces;
  (2) binary run: fresh LoRA r=32/alpha=64 + a 2-way head trained on
      the binary target l_t = 1[c_t = correct]; the naive baseline is
      derived from this run's predictions (flag every step from the
      first flagged one onward).
LR deviation, stated: the paper's LoRA lr 2e-5 / head lr 1e-4 are for
3 epochs over 162k traces; at 60 steps this run uses LoRA lr 1e-4 /
head lr 1e-3 with cosine decay, or the heads would not move at all.
Measured per run: (a) loss decrease (first-5 vs last-5 steps),
(b) held-out source accuracy vs first-error / nearest-error
heuristics, (c) error-detection F1 (pessimistic vs binary vs naive),
plus macro-F1 and inherited accuracy for the pessimistic run.

Stack (proven 2026-12-01/02/03): transformers==5.20.2, peft==0.22.0,
`pip uninstall -y torchao` after installs; batch 2, grad accum 4,
grad checkpointing (non-reentrant), bf16, PYTORCH_CUDA_ALLOC_CONF=
expandable_segments:True. Fallback tiers if the probe step OOMs:
Qwen3.5-9B r=16, then Qwen3-8B r=32 (automatic model fallback rule).
No secrets, no HF token (Qwen3.5-9B is public).

Outputs (to /content): pess_prm_metrics.csv (one row per eval trace
per run), pess_prm_results.json (summary + config), and
pess_prm_progress.json (phase). Done marker: TRAIN_DONE (last line).
"""
import json
import math
import os
import random
import subprocess
import sys
import time

START = time.time()
RESULTS_JSON = "/content/pess_prm_results_v3.json"
METRICS_CSV = "/content/pess_prm_metrics_v3.csv"
PROGRESS_JSON = "/content/pess_prm_progress_v3.json"

SEED_DATA = 42
TRAIN_N = 600
EVAL_N = 120
MAX_STEPS = 9
LAMBDA_SOURCE = 1.0
TAU = 0.5
BATCH = 2
GRAD_ACCUM = 4
OPT_STEPS = 150
LORA_R = 32
LORA_ALPHA = 64
LORA_LR = 1e-4
HEAD_LR = 1e-3
WARMUP = 3


def log(msg):
    print(f"[{time.time() - START:8.1f}s] {msg}", flush=True)


def write_progress(d):
    d = dict(d)
    d["elapsed_s"] = round(time.time() - START, 1)
    try:
        with open(PROGRESS_JSON, "w") as f:
            json.dump(d, f, indent=2, default=str)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Synthetic arithmetic traces (stdlib only -- testable without torch)
# ---------------------------------------------------------------------------
# A trace is a question prefix + 3-9 steps. Each step is one short
# arithmetic sentence; the value it carries is tracked exactly, so
# labels are known by construction:
#   CORRECT    -- arithmetic right, does not continue an earlier error
#   ERROR      -- introduces a wrong result (off by 2, or a digit slip)
#   INHERITED  -- uses the wrong value from an earlier error step
# A correction step ("Recheck: ...") recomputes correctly and clears
# the active error; later steps are CORRECT again (paper App. B: a
# valid correction repairs the earlier error).
OPS = ["+", "-", "*"]
P_ERROR = 0.25          # new error on a clean track (swept 0.18/0.25/0.32:
                        # 0.25 balances heuristic headroom vs error density)
P_OPERAND_SLIP = 0.5    # share of errors that are operand slips
P_INHERIT = 0.65        # while a track error is active
P_NEW_WHILE_ACTIVE = 0.15
# remainder while active: valid correction (clears that track only)


def _apply(op, a, b):
    return a + b if op == "+" else a - b if op == "-" else a * b


def _wrong(v, rng):
    if rng.random() < 0.5:
        return v + rng.choice([-2, 2, -10, 10])
    s = str(abs(v))
    if len(s) >= 2 and s[0] != "9":
        return (int(str(int(s[0]) + 1) + s[1:]) if v >= 0
                else -int(str(int(s[0]) + 1) + s[1:]))
    return v + 2


def generate_trace(rng):
    """Returns (prefix, steps, labels, sources, kinds).
    labels: 0 correct, 1 error, 2 inherited. sources: index of the
    originating ERROR step on INHERITED, else None. kinds: per-step
    'correct'|'arith_error'|'operand_slip'|'inherited'|'correction'|'final'.
    """
    starts = {"A": rng.randint(6, 29), "B": rng.randint(6, 29)}
    prefix = (f"Compute step by step. Track A starts with {starts['A']}. "
              f"Track B starts with {starts['B']}.")
    n_steps = rng.randint(5, MAX_STEPS)
    state = {k: {"carried": v, "true": v, "active": None}
             for k, v in starts.items()}
    steps, labels, sources, kinds = [], [], [], []
    for t in range(n_steps):
        track = rng.choice("AB")
        st = state[track]
        if t == n_steps - 1:
            steps.append(f"Step {t + 1} ({track}): The answer is "
                         f"{st['carried']}.")
            labels.append(0 if st["active"] is None else 2)
            sources.append(st["active"])
            kinds.append("final")
            break
        active = st["active"]
        if active is None:
            roll = rng.random()
            action = "error" if roll < P_ERROR else "correct"
        else:
            roll = rng.random()
            if roll < P_INHERIT:
                action = "inherit"
            elif roll < P_INHERIT + P_NEW_WHILE_ACTIVE:
                action = "error"
            else:
                action = "correct_clear"
        if action == "correct_clear":
            steps.append(f"Step {t + 1} ({track}): Recheck: the value "
                         f"should be {st['true']}.")
            labels.append(0); sources.append(None); kinds.append("correction")
            st["active"] = None
            st["carried"] = st["true"]
            continue
        op = rng.choice(OPS)
        b = rng.randint(2, 29)
        base = st["carried"] if active is not None else st["true"]
        if action == "error" and rng.random() < P_OPERAND_SLIP:
            operand = base + rng.choice([-1, 1, -2, 2, -10, 10])
            result = _apply(op, operand, b)  # locally correct arithmetic
            steps.append(f"Step {t + 1} ({track}): {operand} {op} {b} "
                         f"= {result}.")
            labels.append(1); sources.append(None)
            kinds.append("operand_slip")
            st["active"] = t
            st["carried"] = result
            st["true"] = _apply(op, st["true"], b)
        elif action == "error":
            good = _apply(op, base, b)
            bad = _wrong(good, rng)
            steps.append(f"Step {t + 1} ({track}): {base} {op} {b} "
                         f"= {bad}.")
            labels.append(1); sources.append(None)
            kinds.append("arith_error")
            st["active"] = t
            st["carried"] = bad
            st["true"] = _apply(op, st["true"], b)
        elif action == "inherit":
            result = _apply(op, st["carried"], b)
            steps.append(f"Step {t + 1} ({track}): {st['carried']} {op} "
                         f"{b} = {result}.")
            labels.append(2); sources.append(active)
            kinds.append("inherited")
            st["carried"] = result
            st["true"] = _apply(op, st["true"], b)
        else:  # correct on a clean track
            result = _apply(op, st["true"], b)
            steps.append(f"Step {t + 1} ({track}): {st['true']} {op} {b} "
                         f"= {result}.")
            labels.append(0); sources.append(None); kinds.append("correct")
            st["carried"] = st["true"] = result
    return prefix, steps, labels, sources


def smoke_data(n=5, seed=SEED_DATA):
    rng = random.Random(seed)
    for i in range(n):
        prefix, steps, labels, sources = generate_trace(rng)
        print(f"--- trace {i} labels={labels} sources={sources}")
        print("   " + prefix)
        for s in steps:
            print("   " + s)


# ---------------------------------------------------------------------------
# Metrics (pure python, shared by both runs)
# ---------------------------------------------------------------------------
def _f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def eval_metrics(records):
    """records: list of dicts with keys labels, sources, pred_labels,
    pred_sources, flagged (bool per step), naive_flagged. Returns the
    summary dict."""
    tp = fp = fn = 0
    n_tp = n_fp = n_fn = 0
    macro_num, macro_den = [], []
    inh_n = inh_ok = 0
    src_n = src_ok = 0
    src_und_n = src_und_ok = 0
    first_n = first_ok = 0
    near_n = near_ok = 0
    for rec in records:
        labels, sources = rec["labels"], rec["sources"]
        pl, ps, fl = rec["pred_labels"], rec["pred_sources"], rec["flagged"]
        for t, c in enumerate(labels):
            pos = c in (1, 2)
            if pos and fl[t]:
                tp += 1
            elif pos:
                fn += 1
            elif fl[t]:
                fp += 1
            if c == 2:
                src_n += 1
                src_ok += ps[t] == sources[t]
                inh_n += 1
                inh_ok += pl[t] == 2 and ps[t] == sources[t]
                if sources[t] not in {j for j, f in enumerate(fl) if f}:
                    src_und_n += 1
                    src_und_ok += ps[t] == sources[t]
                # heuristics: earliest / latest preceding predicted ERROR
                first_n += 1
                near_n += 1
                first = next((k for k in range(t) if pl[k] == 1), None)
                near = next((k for k in range(t - 1, -1, -1)
                             if pl[k] == 1), None)
                first_ok += first == sources[t]
                near_ok += near == sources[t]
        # naive F1 (flag-all-after-first) on this trace's steps
        for t, c in enumerate(labels):
            pos = c in (1, 2)
            if pos and rec["naive_flagged"][t]:
                n_tp += 1
            elif pos:
                n_fn += 1
            elif rec["naive_flagged"][t]:
                n_fp += 1
    # macro-F1 over the three labels (pooled)
    f1s = []
    for lab in (0, 1, 2):
        tp_l = sum(1 for rec in records for t, c in enumerate(rec["labels"])
                   if c == lab and rec["pred_labels"][t] == lab)
        fp_l = sum(1 for rec in records for t, c in enumerate(rec["labels"])
                   if c != lab and rec["pred_labels"][t] == lab)
        fn_l = sum(1 for rec in records for t, c in enumerate(rec["labels"])
                   if c == lab and rec["pred_labels"][t] != lab)
        f1s.append(_f1(tp_l, fp_l, fn_l))
    return {
        "error_f1": _f1(tp, fp, fn),
        "naive_error_f1": _f1(n_tp, n_fp, n_fn),
        "macro_f1": sum(f1s) / 3.0,
        "inherited_accuracy": inh_ok / inh_n if inh_n else 0.0,
        "source_accuracy": src_ok / src_n if src_n else 0.0,
        "source_accuracy_undetected":
            src_und_ok / src_und_n if src_und_n else 0.0,
        "n_inherited": src_n,
        "n_inherited_undetected": src_und_n,
        "first_error_source_accuracy":
            first_ok / first_n if first_n else 0.0,
        "nearest_error_source_accuracy":
            near_ok / near_n if near_n else 0.0,
    }


# ---------------------------------------------------------------------------
# Training / eval on GPU
# ---------------------------------------------------------------------------
def main():
    import torch

    log("installing deps (transformers 5.20.2 / peft 0.22.0, as proven 2026-12-01)...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "peft==0.22.0",
                    "bitsandbytes", "accelerate", "hf_transfer",
                    "pandas"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
                   check=False)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig, get_cosine_schedule_with_warmup)
    from peft import LoraConfig, get_peft_model

    assert torch.cuda.is_available(), "no CUDA on this VM"
    log(f"GPU: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)")
    device = "cuda"

    # ---------------------------------------------------------- data
    rng = random.Random(SEED_DATA)
    train_traces = [generate_trace(rng) for _ in range(TRAIN_N)]
    eval_traces = [generate_trace(rng) for _ in range(EVAL_N)]
    n_err = sum(1 for _, _, l, _ in train_traces if 1 in l)
    n_inh = sum(l.count(2) for _, _, l, _ in train_traces)
    log(f"train traces: {len(train_traces)} ({n_err} with an error, "
        f"{n_inh} inherited steps); eval traces: {len(eval_traces)}")

    # ---------------------------------------------------------- model tiers
    TIERS = [
        {"name": "qwen3.5-9b", "ids": ["Qwen/Qwen3.5-9B"], "r": 32,
         "targets": ["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"]},
        {"name": "qwen3.5-9b-r16", "ids": ["Qwen/Qwen3.5-9B"], "r": 16,
         "targets": ["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"]},
        {"name": "qwen3-8b", "ids": ["Qwen/Qwen3-8B"], "r": 32,
         "targets": ["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"]},
    ]

    def load_base(model_id):
        tok_l = AutoTokenizer.from_pretrained(model_id)
        if tok_l.pad_token is None:
            tok_l.pad_token = tok_l.eos_token
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model_l = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb, device_map="auto",
            torch_dtype=torch.bfloat16)
        for p in model_l.parameters():
            p.requires_grad_(False)
        model_l.config.use_cache = False
        n_params = sum(p.numel() for p in model_l.parameters())
        log(f"loaded {model_id}: {n_params / 1e9:.2f}B params, "
            f"VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GB allocated")
        return model_l, tok_l

    base_model = None
    tok = None
    tier_used = None
    model_id_used = None
    tiers_tried = []
    for tier in TIERS:
        for mid in tier["ids"]:
            try:
                m_try, t_try = load_base(mid)
                tok, tier_used, model_id_used = t_try, tier, mid
                base_model = m_try
                tiers_tried.append({"tier": tier["name"], "model": mid,
                                    "probe_ok": True})
                break
            except Exception as e:
                tiers_tried.append({"tier": tier["name"], "model": mid,
                                    "probe_ok": False,
                                    "error": f"{type(e).__name__}: {e}"})
                log(f"tier {tier['name']} {mid} FAILED: {type(e).__name__}: {e}")
                torch.cuda.empty_cache()
        if base_model is not None:
            break
    if base_model is None:
        log("ALL TIERS FAILED — writing partial results and exiting")
        with open(RESULTS_JSON, "w") as f:
            json.dump({"paper": "2612.04036", "tiers_tried": tiers_tried,
                       "error": "all model tiers failed to load"}, f, indent=2)
        write_progress({"phase": "all_tiers_failed", "tiers_tried": tiers_tried})
        print("TRAIN_DONE", flush=True)
        return
    log(f"=== model: {model_id_used} NF4 QLoRA (tier {tier_used['name']}) ===")
    write_progress({"phase": "model_loaded", "model": model_id_used,
                    "tiers_tried": tiers_tried})

    # ---------------------------------------------------------- encode
    # Boundary positions: tokenize the prefix + steps[0..k] for each k
    # (BPE can merge across a naive concatenation, so boundaries are
    # measured on the real tokenization, not assumed).
    def encode_trace(trace):
        prefix, steps, labels, sources = trace
        full = prefix + " " + " ".join(steps)
        full_ids = tok(full, add_special_tokens=False).input_ids
        bounds = []
        for k in range(len(steps)):
            part = prefix + " " + " ".join(steps[:k + 1])
            bounds.append(len(tok(part, add_special_tokens=False).input_ids) - 1)
        assert bounds[-1] == len(full_ids) - 1, "boundary mismatch"
        assert len(bounds) == len(labels) == len(sources)
        return full_ids, bounds, labels, sources

    train_enc = [encode_trace(t) for t in train_traces]
    eval_enc = [encode_trace(t) for t in eval_traces]
    maxlen = max(len(ids) for ids, _, _, _ in train_enc + eval_enc)
    log(f"tokenized: max len {maxlen} tokens; "
        f"steps/trace {min(len(b) for _, b, _, _ in train_enc)}-"
        f"{max(len(b) for _, b, _, _ in train_enc)}")

    hidden = base_model.config.hidden_size
    log(f"hidden size {hidden}")

    def make_batch(enc_list, idxs):
        batch = [enc_list[i] for i in idxs]
        ml = max(len(ids) for ids, _, _, _ in batch)
        pad_id = tok.pad_token_id
        input_ids = torch.full((len(batch), ml), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), ml), dtype=torch.long)
        for j, (ids, _, _, _) in enumerate(batch):
            input_ids[j, :len(ids)] = torch.tensor(ids)
            attn[j, :len(ids)] = 1
        return input_ids.to(device), attn.to(device)

    class Heads(torch.nn.Module):
        """Label head + source head (+ optional binary head), trained
        in full -- the paper's "output projection trained in full".
        Heads stay fp32; call sites cast the bf16 hidden states with
        .float() (a bf16-vs-fp32 matmul killed the first run at the
        probe step)."""

        def __init__(self, n_label):
            super().__init__()
            self.label = torch.nn.Linear(hidden, n_label)
            self.source = torch.nn.Linear(hidden, MAX_STEPS)

        def forward(self, h):
            return self.label(h), self.source(h)

    def run_arm(name, n_label, loss_fn, eval_fn):
        """One arm: fresh LoRA + fresh heads, train, eval. Returns the
        eval summary dict. If the probe training step OOMs at r=32,
        retries once at r=16 (automatic shrink, same run)."""
        r_try = tier_used["r"]
        model = heads = opt = sched = None
        for attempt in range(2):
            log(f"=== arm: {name} (LoRA r={r_try}) ===")
            lora_cfg = LoraConfig(r=r_try, lora_alpha=LORA_ALPHA,
                                  lora_dropout=0.05,
                                  target_modules=tier_used["targets"],
                                  task_type="CAUSAL_LM")
            model = get_peft_model(base_model, lora_cfg)
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False
            model.train()
            heads = Heads(n_label).to(device)
            opt = torch.optim.AdamW([
                {"params": [p for p in model.parameters()
                            if p.requires_grad], "lr": LORA_LR},
                {"params": list(heads.parameters()), "lr": HEAD_LR},
            ], betas=(0.9, 0.999), weight_decay=0.01)
            sched = get_cosine_schedule_with_warmup(
                opt, int(0.05 * OPT_STEPS), OPT_STEPS)
            # ---- probe: one real training step before committing
            try:
                probe_loss = loss_fn(model, heads, train_enc, [0, 1], opt)
                (probe_loss / GRAD_ACCUM).backward()
                opt.zero_grad(set_to_none=True)
                log(f"probe training step loss {probe_loss:.4f} "
                    f"(VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GB)")
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                log(f"arm {name}: probe OOM at r={r_try}")
                try:
                    model = model.unload()
                except Exception:
                    pass
                del model, heads, opt, sched
                torch.cuda.empty_cache()
                if r_try == 32:
                    r_try = 16
                    continue
                return {"arm": name, "error": "probe OOM",
                        "model": model_id_used}
        trainable = [p for p in model.parameters() if p.requires_grad] + \
            list(heads.parameters())
        n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"trainable: LoRA {n_lora / 1e6:.1f}M + heads "
            f"{sum(p.numel() for p in heads.parameters()) / 1e3:.1f}K; "
            f"VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GB")
        lora_r_used = r_try

        losses = []
        order = list(range(TRAIN_N))
        rng_s = random.Random(SEED_DATA + 1)
        rng_s.shuffle(order)
        step = 0
        micro = 0
        micro_n = 0
        while step < OPT_STEPS:
            idxs = [order[(micro_n * BATCH + b) % TRAIN_N]
                    for b in range(BATCH)]
            micro_n += 1
            loss = loss_fn(model, heads, train_enc, idxs, None)
            (loss / GRAD_ACCUM).backward()
            micro += 1
            if micro % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                losses.append(float(loss.item()))
                if step % 10 == 0 or step == 1:
                    log(f"[{name}] step {step}/{OPT_STEPS}: loss "
                        f"{float(loss.item()):.4f} "
                        f"(VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GB)")
                write_progress({"phase": f"train_{name}", "step": step,
                                "loss": float(loss.item()),
                                "model": model_id_used})
        first_loss = sum(losses[:5]) / max(1, len(losses[:5]))
        last_loss = sum(losses[-5:]) / max(1, len(losses[-5:]))
        log(f"[{name}] loss first-5 {first_loss:.4f} -> last-5 {last_loss:.4f}")

        # ---- eval (no grad)
        model.eval()
        records = eval_fn(model, heads)
        summary = eval_metrics(records)
        summary.update({"arm": name, "model": model_id_used,
                        "tier": tier_used["name"],
                        "loss_first5": first_loss, "loss_last5": last_loss,
                        "opt_steps": OPT_STEPS,
                        "lora_r": lora_r_used, "lora_alpha": LORA_ALPHA})
        log(f"[{name}] eval: " + json.dumps(summary, default=str))
        # free the adapter + heads before the next arm; unload()
        # detaches the adapter from the shared base so the next
        # get_peft_model() does not hit PEFT's double-wrap warning
        # (Dec 3 binary arm). unload() returns the bare base model,
        # which the enclosing scope still holds -- safe to del here.
        try:
            model = model.unload()
        except Exception as e:  # noqa: BLE001 - best-effort
            log(f"[{name}] adapter unload skipped: {e}")
        del model, heads, opt, sched
        torch.cuda.empty_cache()
        return summary

    # ---------------------------------------------------------- arm losses
    def pessimistic_loss(model, heads, enc_list, idxs, opt):
        input_ids, attn = make_batch(enc_list, idxs)
        out = model(input_ids=input_ids, attention_mask=attn,
                    output_hidden_states=True, use_cache=False)
        h = out.hidden_states[-1]  # [B, L, H]
        label_logits, src_logits = [], []
        label_tgts, src_tgts, src_mask = [], [], []
        for j, i in enumerate(idxs):
            _, bounds, labels, sources = enc_list[i]
            for t, b in enumerate(bounds):
                label_logits.append(heads.label(h[j, b].float()))
                src_logits.append(heads.source(h[j, b].float()))
                label_tgts.append(labels[t])
                if labels[t] == 2:
                    src_tgts.append(sources[t])
                    src_mask.append(True)
                else:
                    src_tgts.append(0)
                    src_mask.append(False)
        ll = torch.stack(label_logits)
        sl = torch.stack(src_logits)
        lt = torch.tensor(label_tgts, device=device)
        st = torch.tensor(src_tgts, device=device)
        sm = torch.tensor(src_mask, device=device)
        loss_label = torch.nn.functional.cross_entropy(ll, lt)
        if sm.any():
            # Mask source indices k >= t: a source must be earlier.
            t_idx = torch.tensor(
                [t for i in idxs for t in range(len(enc_list[i][2]))],
                device=device)
            sl_masked = sl.clone()
            cols = torch.arange(MAX_STEPS, device=device).unsqueeze(0)
            sl_masked[cols >= t_idx.unsqueeze(1)] = -1e9
            loss_src = torch.nn.functional.cross_entropy(
                sl_masked[sm], st[sm])
        else:
            loss_src = torch.tensor(0.0, device=device)
        return loss_label + LAMBDA_SOURCE * loss_src

    def binary_loss(model, heads, enc_list, idxs, opt):
        input_ids, attn = make_batch(enc_list, idxs)
        out = model(input_ids=input_ids, attention_mask=attn,
                    output_hidden_states=True, use_cache=False)
        h = out.hidden_states[-1]
        logits, tgts = [], []
        for j, i in enumerate(idxs):
            _, bounds, labels, _ = enc_list[i]
            for t, b in enumerate(bounds):
                logits.append(heads.label(h[j, b].float()))
                tgts.append(1 if labels[t] == 0 else 0)
        ll = torch.stack(logits)
        lt = torch.tensor(tgts, device=device)
        return torch.nn.functional.cross_entropy(ll, lt)

    @torch.no_grad()
    def pessimistic_eval(model, heads):
        records = []
        for ids, bounds, labels, sources in eval_enc:
            input_ids = torch.tensor([ids], device=device)
            attn = torch.ones_like(input_ids)
            out = model(input_ids=input_ids, attention_mask=attn,
                        output_hidden_states=True, use_cache=False)
            h = out.hidden_states[-1][0]
            pl, ps, fl = [], [], []
            for t, b in enumerate(bounds):
                lab_logits, src_logits = heads(h[b].float())
                probs = torch.softmax(lab_logits.float(), dim=-1)
                pl.append(int(torch.argmax(probs).item()))
                fl.append(float(probs[0].item()) < TAU)
                src = torch.softmax(src_logits.float(), dim=-1)
                src_list = [0.0] * len(labels)
                for k in range(t):
                    src_list[k] = float(src[k].item())
                ps.append(int(max(range(t), key=lambda k: src_list[k]))
                        if t > 0 else 0)
            naive = []
            seen = False
            for f in fl:
                seen = seen or f
                naive.append(seen)
            records.append({"labels": labels, "sources": sources,
                            "pred_labels": pl, "pred_sources": ps,
                            "flagged": fl, "naive_flagged": naive})
        return records

    @torch.no_grad()
    def binary_eval(model, heads):
        records = []
        for ids, bounds, labels, sources in eval_enc:
            input_ids = torch.tensor([ids], device=device)
            attn = torch.ones_like(input_ids)
            out = model(input_ids=input_ids, attention_mask=attn,
                        output_hidden_states=True, use_cache=False)
            h = out.hidden_states[-1][0]
            pl, fl = [], []
            for t, b in enumerate(bounds):
                lab_logits, _ = heads(h[b].float())
                probs = torch.softmax(lab_logits.float(), dim=-1)
                # binary head: class 1 = correct
                pl.append(0 if int(torch.argmax(probs).item()) == 1 else 1)
                fl.append(float(probs[1].item()) < TAU)
            naive = []
            seen = False
            for f in fl:
                seen = seen or f
                naive.append(seen)
            records.append({"labels": labels, "sources": sources,
                            "pred_labels": pl,
                            "pred_sources": [0] * len(labels),
                            "flagged": fl, "naive_flagged": naive})
        return records

    # ---------------------------------------------------------- run arms
    # ARM env (2026-12-05 split): free-tier reclaimed the combined
    # ~165-min run 3x today (16/78/51 min). ARM=pessimistic|binary
    # runs one arm per session (~90 min); config/criteria unchanged.
    arm_sel = os.environ.get("ARM", "all")
    summaries = {}
    if arm_sel in ("all", "pessimistic"):
        summaries["pessimistic"] = run_arm(
            "pessimistic", 3, pessimistic_loss, pessimistic_eval)
    if arm_sel in ("all", "binary"):
        summaries["binary"] = run_arm(
            "binary", 2, binary_loss, binary_eval)

    # ---------------------------------------------------------- write out
    with open(RESULTS_JSON, "w") as f:
        json.dump({"paper": "2612.04036",
                   "model": model_id_used, "tier": tier_used["name"],
                   "tiers_tried": tiers_tried,
                   "config": {"train_n": TRAIN_N, "eval_n": EVAL_N,
                              "opt_steps": OPT_STEPS, "batch": BATCH,
                              "grad_accum": GRAD_ACCUM,
                              "lora_r": tier_used["r"],
                              "lora_alpha": LORA_ALPHA,
                              "lora_lr": LORA_LR, "head_lr": HEAD_LR,
                              "lambda_source": LAMBDA_SOURCE, "tau": TAU,
                              "arms_run": arm_sel},
                   "arms": summaries}, f, indent=2, default=str)
    with open(METRICS_CSV, "w") as f:
        f.write("arm,metric,value\n")
        for arm, s in summaries.items():
            for k, v in s.items():
                if isinstance(v, (int, float)):
                    f.write(f"{arm},{k},{v}\n")
    write_progress({"phase": "done", "arms": summaries})
    log(f"ALL DONE in {(time.time() - START) / 60:.1f} min")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--smoke":
        smoke_data()
    else:
        main()
