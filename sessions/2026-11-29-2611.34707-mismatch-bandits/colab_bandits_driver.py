#!/usr/bin/env python3
"""Mismatch-Corrected Bandits -- arXiv 2611.34707
("When the Proxy Is Wrong: Mismatch-Corrected Bandits for Adaptive
Data Sampling", Saadi, Mhanna, Feraud, Lecorve, submitted 25 Nov 2026).

Paper claim: data-allocation methods use a small proxy model to select
training data for a larger target model, but the proxy can rank data
differently from the target. Casting the choice as a multi-fidelity
bandit (each arm = a data intervention; proxy reward every round,
target reward only on rare paired audits of the same update), the
mismatch-corrected index p-hat + beta-hat (paired residuals) with a
query gate and audit pacing beats proxy-only and target-only
allocation. Theory: sliding-window pacing achieves regret
O(sqrt(Gamma_T T log T)); proxy-only can incur linear regret.
Experiment (closed-loop proof of concept, CivilComments-WILDS):
BERT-Small guides training of BERT-Large; mismatch correction
improves worst-group accuracy over a target-only policy with the
same target-model budget (+2.52 pts H64, Table 1); spreading audits
over training improves worst-group accuracy by 6.3-10.5 points at
the same audit count (Table 3).

Paper numbers used as reference (H64, 10 paired seeds, Table 1):
  Proxy-only       WGA-16 .6564  Acc .9111
  Sparse-Target    WGA-16 .6563  Acc .9099  (B=48)
  Static           WGA-16 .6658  Acc .9098
  MC-DUCB          WGA-16 .6815  Acc .9095  (B=48)

This run (bounded scale, Colab T4, single seed):
  proxy:  google/bert_uncased_L-4_H-512_A-8 (BERT-Small, 4 layers,
          512 hidden, 28.8M -- the paper's own proxy id, App. B)
  target: google-bert/bert-large-uncased (BERT-Large, 24 layers,
          1024 hidden, 335M -- the paper's own target id, App. B)
  dataset: CivilComments-WILDS via HF ("pietrolesci/civilcomments-wilds",
          verified at runtime; the canonical "civil_comments" bare id
          is invalid under datasets>=3 and "google/civil_comments"
          carries no identity columns). Binary toxicity.
  arms (B8): male, female, LGBTQ, christian, muslim,
          other religions, black, white. Each block: 256 examples
          (paper: 512) = 128 from the selected group, label-balanced
          (64 toxic / 64 non-toxic), + 128 from the natural pool.
  warm-up: 4 shared natural blocks (1024 examples) train BOTH
          models from pretrained weights; every arm then starts from
          that same warm-up checkpoint (paired comparison, App. D).
  controlled phase per arm: T=32 rounds (paper H64: 64), burn-in
          m0=1 per intervention (8 rounds, all audited, fixed order),
          then 24 adaptive rounds. Audit budget B=16 per arm
          (paper H64: B=48 of 64 rounds); discount half-life 64
          rounds (gamma=2^(-1/64)); gate threshold rho_q=1.
  arms:
    (a) mc_paced -- mismatch-corrected index (Eq. 9-14), query gate
        (Eq. 17), pacing pi_t = min(1, b_t/h_t) (Eq. 19).
    (b) proxy_only -- discounted UCB on proxy rewards only, no audits.
    (c) sparse_target -- discounted UCB on sparse target rewards
        only, audits on the paper's farthest-point fixed schedule
        (App. B), same B=16. This is the paper's "target-only policy
        with the same target-model budget": the target model is
        trained on every block in every arm; only the revealed
        target *information* is budgeted.
  rewards: decrease in class-balanced cross-entropy, proxy on a
          fixed 500-example proxy val set every round, target on a
          fixed 1000-example target val set on audited rounds only
          (paper: 2,001 / 20,005).
  primary metric: WGA-16 (worst-group accuracy over the 8 identities
          x 2 labels) on a fixed 6000-example validation slice, plus
          mean accuracy and macro-16 CE as guardrails. The official
          test set stays closed (App. D); validation only.
  training: BOTH models trained on every block (fp32 weights +
          fp32 AdamW, lr 2e-5, batch 32 proxy / 16 target,
          max_len 128). The 2026-11-28 WSP run showed pure bf16 +
          raw AdamW rounds lr-1e-5 updates to zero and collapses
          training -- fp32 here is load-bearing, not cosmetic.

Stated limits: T=32 rounds vs paper 64/520-1040; block 256 vs 512;
val sets 500/1000/6000 vs 2001/20005/24780; single seed (paper:
10/5 paired seeds); no long-regime (n0/n25/n100) pacing contrast,
so the pacing claim is tested only within the short H64-style
horizon via mc_paced vs sparse_target at equal audit count, not
against an unpaced MC arm; lr 2e-5 is a standard BERT default,
the paper does not state its training lr. If mc_paced does not
beat sparse_target / proxy_only on WGA-16 here, the verdict
follows the numbers -- the paper's claim is then untested at
full recipe scale, not refuted.

Outputs (written to /content, flushed after every round):
  /content/bandits_metrics.csv  - per-round rows (arm/round/rewards)
  /content/bandits_results.json - summary + config + per-arm WGA-16
Prints BANDITS_DONE as its last line on completion.
"""
import os, sys, json, math, csv, random, time, subprocess, gc

# ---------------- install (self-contained) ----------------
def sh(cmd):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        print(f"INSTALL FAILED rc={r.returncode}: {cmd}", flush=True)
        sys.exit(3)

PROXY_ID = os.environ.get("PROXY_ID", "google/bert_uncased_L-4_H-512_A-8")
TARGET_ID = os.environ.get("TARGET_ID", "google-bert/bert-large-uncased")
FALLBACK_PROXY_ID = "google/bert_uncased_L-2_H-128_A-2"
FALLBACK_TARGET_ID = "google/bert_uncased_L-24_H-1024_A-16"
sh("pip install -q 'transformers==5.20.2' datasets accelerate")

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import torch.nn.functional as F
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)
from datasets import load_dataset

# ---------------- config ----------------
SEED = 20261129
INTERVENTIONS = ["male", "female", "LGBTQ", "christian", "muslim",
                 "other_religions", "black", "white"]
K = len(INTERVENTIONS)
T_ROUNDS = 32          # controlled rounds per arm (paper H64: 64)
M0 = 1                 # burn-in plays per intervention (paper: 5)
T0 = K * M0            # 8 burn-in rounds
BUDGET = 16            # audits per arm incl. burn-in (paper H64: 48)
HALF_LIFE = 64         # discount half-life in rounds (paper H64)
GAMMA = 2.0 ** (-1.0 / HALF_LIFE)
RHO_Q = 1.0            # gate threshold (paper App. B)
SIGMA_P = 0.02         # sub-Gaussian scale bounds (paper Sec. 4.2:
SIGMA_B = 0.02         #   upper bounds, not empirical SDs; set for
SIGMA_R = 0.02         #   the CE-decrease reward scale here)
DELTA = 0.1            # confidence level 1-delta
BLOCK_N = 256          # examples per block (paper: 512)
GROUP_N = 128          # of them from the selected group (paper: 256)
GROUP_PER_LABEL = 64   # label-balanced within the group (paper: 128)
NATURAL_N = 128        # of them from the natural pool (paper: 256)
WARMUP_BLOCKS = 4      # shared natural blocks before the arms split
POOL_N = 40000         # train-pool subsample held in RAM
PROXY_VAL_N = 500      # fixed proxy val (paper: 2001)
TARGET_VAL_N = 1000    # fixed target val (paper: 20005)
WGA_EVAL_N = 6000      # fixed WGA eval slice (paper val: 24780)
MAX_LEN = 128
PROXY_BATCH = 32
TARGET_BATCH = 16
EVAL_BATCH = 64
LR = 2e-5
TIME_GATE_MIN = 100    # past this, skip remaining arms
HARD_STOP_MIN = 150    # skip remaining arms past this (record partial)
METRICS_CSV = "/content/bandits_metrics.csv"
RESULTS_JSON = "/content/bandits_results.json"
T0_TIME = time.time()

torch.manual_seed(SEED); random.seed(SEED)
DEVICE = "cuda"
print(f"CUDA: {torch.cuda.get_device_name(0)} {torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB", flush=True)
print(f"proxy={PROXY_ID} target={TARGET_ID}", flush=True)

# ---------------- PURE HELPERS (stdlib + numpy) ----------------
# Self-contained: this block is extracted and exec'd by
# tests/test_bandits_cpu.py, so every name it uses must be defined here.
import math as _math
import random as _random

INTERVENTIONS = ["male", "female", "LGBTQ", "christian", "muslim",
                 "other_religions", "black", "white"]
K = len(INTERVENTIONS)
ARM_NAMES = ("mc_paced", "proxy_only", "sparse_target")


def ell_value(k_arms, horizon, delta):
    """Paper Eq. (15-16) log factor: log(6 K T / delta)."""
    return _math.log(6.0 * k_arms * horizon / delta)


def confidence_radius(sigma, count, ell):
    """Paper Eq. (15-16): sigma * sqrt(2*ell / count).
    Zero count -> +inf (no observations: maximally uncertain)."""
    if count <= 0:
        return float("inf")
    return sigma * _math.sqrt(2.0 * ell / count)


def corrected_estimate(p_hat, beta_hat):
    """Paper Eq. (9) left side: r_k = p_k + beta_k, estimated by
    the proxy mean plus the paired-residual mean."""
    return p_hat + beta_hat


def control_variate_estimate(r_hat, p_hat, p_hat_audited):
    """Paper Eq. (9): r-hat + (p-hat - p-hat-audited). The target
    average corrected by the gap between the proxy average over
    all pulls and over the audited ones."""
    return r_hat + (p_hat - p_hat_audited)


def clipped_bounds(p_hat, beta_hat, r_hat, c_p, c_beta, c_r):
    """Paper Eq. (10-13): intersect the corrected interval
    [p+beta +/- (c_p + c_beta)] with the target interval
    [r +/- c_r] through their endpoints. Returns (L, U).
    With no audits, r_hat is None and the corrected interval
    stands alone."""
    lo_corr = p_hat + beta_hat - (c_p + c_beta)
    hi_corr = p_hat + beta_hat + (c_p + c_beta)
    if r_hat is None:
        return lo_corr, hi_corr
    lo_r = r_hat - c_r
    hi_r = r_hat + c_r
    return max(lo_corr, lo_r), min(hi_corr, hi_r)


def select_arm(upper_bounds):
    """Paper Eq. (14): play argmax U_t(k); ties -> lowest index."""
    best = 0
    for k in range(1, len(upper_bounds)):
        if upper_bounds[k] > upper_bounds[best]:
            best = k
    return best


def query_gate(lower_selected, upper_best_competitor,
               c_beta_selected, c_p_selected, rho_q):
    """Paper Eq. (17): audit only if the decision is uncertified
    (L(A_t) <= U(J_t)) AND mismatch uncertainty is at least rho_q
    times proxy uncertainty (c_beta >= rho_q * c_p)."""
    if lower_selected > upper_best_competitor:
        return False
    return c_beta_selected >= rho_q * c_p_selected


def pacing_pi(b_remaining, h_remaining):
    """Paper Eq. (19): pi_t = min(1, b_t / h_t); 0 if no budget."""
    if b_remaining <= 0 or h_remaining <= 0:
        return 0.0
    return min(1.0, b_remaining / h_remaining)


def farthest_point_schedule(n_rounds, n_audits):
    """Paper App. B fixed audit schedule: first audit at round 0,
    second at the last round, each subsequent audit in the middle
    of the largest remaining gap (successive halving). Returns a
    sorted list of 0-based round indices within the adaptive phase."""
    if n_audits <= 0 or n_rounds <= 0:
        return []
    if n_audits >= n_rounds:
        return list(range(n_rounds))
    if n_audits == 1:
        return [0]
    sched = [0, n_rounds - 1]
    while len(sched) < n_audits:
        sched_sorted = sorted(sched)
        best_gap, best_mid = -1, None
        for a, b in zip(sched_sorted, sched_sorted[1:]):
            gap = b - a
            if gap > best_gap:
                best_gap, best_mid = gap, (a + b) // 2
        if best_mid is None or best_mid in sched:
            break
        sched.append(best_mid)
    return sorted(sched)


def discounted_mean(values, gamma):
    """Discounted average with weight gamma**age (age 0 = most
    recent). Paper Sec. 6.3: weights 2**(-(t-s)/64). Empty -> 0.0."""
    if not values:
        return 0.0
    w_sum = 0.0
    v_sum = 0.0
    for age, v in enumerate(reversed(values)):
        w = gamma ** age
        w_sum += w
        v_sum += w * v
    return v_sum / w_sum if w_sum > 0 else 0.0


def class_balanced_ce(losses, labels):
    """Mean per-example loss averaged over the two classes
    (paper: class-balanced cross-entropy). Empty class -> skipped;
    both empty -> 0.0."""
    import numpy as np
    losses = np.asarray(losses, dtype=np.float64)
    labels = np.asarray(labels)
    means = []
    for c in (0, 1):
        m = labels == c
        if m.any():
            means.append(float(losses[m].mean()))
    return sum(means) / len(means) if means else 0.0


def wga16(cell_accs):
    """Worst-group accuracy: min over the 16 identity x label cells.
    cell_accs: dict (identity, label) -> accuracy (or None if the
    cell is empty). Empty cells are ignored; all empty -> 0.0."""
    vals = [v for v in cell_accs.values() if v is not None]
    return min(vals) if vals else 0.0


def per_cell_accuracy(preds, labels, group_flags):
    """Per-cell accuracy for WGA-16. preds/labels: lists of 0/1.
    group_flags: dict identity -> list of 0/1 (1 = example belongs
    to the identity group; groups may overlap). Returns dict
    (identity, label) -> accuracy or None when the cell is empty."""
    import numpy as np
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    out = {}
    for ident, flags in group_flags.items():
        flags = np.asarray(flags, dtype=bool)
        for y in (0, 1):
            m = flags & (labels == y)
            n = int(m.sum())
            if n == 0:
                out[(ident, y)] = None
            else:
                out[(ident, y)] = float((preds[m] == y).mean())
    return out


def cumulative_regret(chosen_rewards, best_mean):
    """Target pseudo-regret (paper Eq. 5): sum over rounds of
    (r* - r_{A_t}). chosen_rewards: realized per-round target
    rewards; best_mean: the target-optimal arm's mean reward."""
    return sum(best_mean - r for r in chosen_rewards)


def sample_block_indices(rng, group_by_label, natural_idx,
                         group_n, group_per_label, natural_n):
    """One training block (paper Sec. 6.2, bounded): group_n
    examples from the selected group, label-balanced
    (group_per_label per label), + natural_n from the natural pool.
    group_by_label: {0: [idx...], 1: [idx...]}; sampling is with
    replacement (pool indices are a subsample). Returns a shuffled
    list of pool indices."""
    out = []
    for y in (0, 1):
        pool = group_by_label[y]
        for _ in range(group_per_label):
            out.append(pool[rng.randrange(len(pool))])
    for _ in range(natural_n):
        out.append(natural_idx[rng.randrange(len(natural_idx))])
    rng.shuffle(out)
    return out


def simulate_pacing(horizon, budget, gate_flags, seed):
    """Simulate the MC-Paced audit rule (Eq. 19) on a fixed gate
    sequence: audit a gate-eligible round with probability
    pi_t = min(1, b_t/h_t). Returns the list of audited round
    indices. Used by the CPU test to check pacing spreads audits
    over the horizon instead of exhausting them early."""
    rng = _random.Random(seed)
    audited = []
    spent = 0
    for t, g in enumerate(gate_flags):
        if not g or spent >= budget:
            continue
        pi = pacing_pi(budget - spent, horizon - t)
        if rng.random() <= pi:
            audited.append(t)
            spent += 1
    return audited


def arm_table(arms):
    """Validate the arm list: distinct names, arm in
    (mc_paced, proxy_only, sparse_target)."""
    seen = set()
    for name in arms:
        assert name not in seen, "duplicate arm %s" % name
        seen.add(name)
        assert name in ARM_NAMES, name
    return len(arms)
# ---------------- END PURE HELPERS ----------------

# ---------------- metrics ----------------
metrics_f = open(METRICS_CSV, "w", newline="")
mw = csv.writer(metrics_f)
mw.writerow(["phase", "arm", "round", "intervention", "proxy_reward",
             "target_reward", "audited", "audits_used", "loss",
             "metric", "value", "n", "note"])
metrics_f.flush()

def log_row(*vals):
    mw.writerow(list(vals)); metrics_f.flush()
    print("METRIC", vals, flush=True)

results = {"paper": "arXiv:2611.34707", "seed": SEED,
           "proxy_requested": PROXY_ID, "target_requested": TARGET_ID,
           "config": {"interventions": INTERVENTIONS, "t_rounds": T_ROUNDS,
                      "m0": M0, "t0": T0, "budget": BUDGET,
                      "half_life": HALF_LIFE, "rho_q": RHO_Q,
                      "sigma_p": SIGMA_P, "sigma_b": SIGMA_B,
                      "sigma_r": SIGMA_R, "delta": DELTA,
                      "block_n": BLOCK_N, "group_n": GROUP_N,
                      "group_per_label": GROUP_PER_LABEL,
                      "natural_n": NATURAL_N,
                      "warmup_blocks": WARMUP_BLOCKS, "pool_n": POOL_N,
                      "proxy_val_n": PROXY_VAL_N,
                      "target_val_n": TARGET_VAL_N,
                      "wga_eval_n": WGA_EVAL_N, "max_len": MAX_LEN,
                      "proxy_batch": PROXY_BATCH,
                      "target_batch": TARGET_BATCH, "lr": LR},
           "datasets": {}, "arms": {}, "contrasts": {}}

def save_results():
    results["elapsed_min"] = round((time.time() - T0_TIME) / 60, 1)
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=1)

# ---------------- data ----------------
def load_civil():
    """Try candidate HF ids for CivilComments-WILDS in order.
    datasets>=3 removed script-based ids, so the canonical hub
    repo is tried first. Returns (dataset_dict, id_used) or
    (None, None). NOTE (attempt 1, 2026-11-29): the bare id
    "civil_comments" is invalid under datasets>=3 (HfUriError:
    repository id must be 'namespace/name'), "SetFit/civil_comments"
    does not exist, and "google/civil_comments" has no identity
    columns. The WILDS version with the B8 identity columns is
    "pietrolesci/civilcomments-wilds" (train 267,516, val 45,047,
    test 132,730; columns comment_text, toxicity, male, female,
    LGBTQ, christian, muslim, other_religions, black, white)."""
    for args in (("pietrolesci/civilcomments-wilds",),
                 ("google/civil_comments",),
                 ("shlomihod/civil-comments-wilds",)):
        try:
            ds = load_dataset(*args)
            print(f"civil_comments loaded via {args}: "
                  f"{ {k: len(v) for k, v in ds.items()} }", flush=True)
            return ds, str(args)
        except Exception as e:
            print(f"civil load {args} failed: {type(e).__name__}: {e}",
                  flush=True)
    return None, None


def build_identity_columns(ds_split):
    """Map a CivilComments split's columns onto the paper's B8
    identities. The WILDS/Jigsaw schema carries per-identity
    float columns (0/1 or proportion of annotators); LGBTQ and
    other_religions are unions of finer columns. Returns
    (texts, labels, group_flags) with group_flags[identity] a
    list of 0/1, or raises ValueError if the schema is unusable."""
    cols = ds_split.column_names
    print(f"civil columns: {cols}", flush=True)
    text_col = None
    for c in ("text", "comment_text"):
        if c in cols:
            text_col = c
            break
    label_col = None
    for c in ("toxic", "toxicity", "label"):
        if c in cols:
            label_col = c
            break
    if text_col is None or label_col is None:
        raise ValueError("no text/label column in %s" % cols)
    n = len(ds_split)
    col = ds_split
    def flag(names):
        """OR over the named columns (each >= 0.5 counts as present);
        missing columns are ignored; all missing -> None."""
        present = [c for c in names if c in cols]
        if not present:
            return None
        out = [0] * n
        for c in present:
            vals = col[c]
            for i, v in enumerate(vals):
                try:
                    if float(v) >= 0.5:
                        out[i] = 1
                except (TypeError, ValueError):
                    pass
        return out
    mapping = {
        "male": ["male"],
        "female": ["female"],
        "LGBTQ": ["lgbtq", "LGBTQ", "homosexual_gay_or_lesbian",
                  "bisexual", "transgender", "other_sexual_orientation"],
        "christian": ["christian"],
        "muslim": ["muslim"],
        "other_religions": ["other_religion", "other_religions",
                            "jewish", "hindu", "buddhist", "atheist"],
        "black": ["black"],
        "white": ["white"],
    }
    group_flags = {}
    for ident, names in mapping.items():
        f = flag(names)
        if f is None:
            raise ValueError("identity column missing for %s "
                             "(tried %s)" % (ident, names))
        group_flags[ident] = f
    texts = [str(t) for t in col[text_col]]
    labels = []
    for v in col[label_col]:
        try:
            labels.append(1 if float(v) >= 0.5 else 0)
        except (TypeError, ValueError):
            labels.append(int(v))
    return texts, labels, group_flags


ds, DS_ID = load_civil()
if ds is None:
    print("NO DATASET LOADED -- recording BLOCKED and exiting", flush=True)
    results["blocked"] = "civil_comments failed on all candidate ids"
    save_results()
    print("BANDITS_DONE", flush=True)
    sys.exit(0)

results["dataset_id"] = DS_ID
try:
    train_texts, train_labels, train_flags = build_identity_columns(ds["train"])
    val_texts, val_labels, val_flags = build_identity_columns(ds["validation"])
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"DATA SCHEMA FAILED: {e}", flush=True)
    results["blocked"] = "civil_comments schema unusable: %s" % e
    save_results()
    print("BANDITS_DONE", flush=True)
    sys.exit(0)

# Pool subsample (seeded) + per-identity x label index lists.
rng = random.Random(SEED)
pool_idx = list(range(len(train_texts)))
rng.shuffle(pool_idx)
pool_idx = sorted(pool_idx[:POOL_N])
POOL_TEXTS = [train_texts[i] for i in pool_idx]
POOL_LABELS = [train_labels[i] for i in pool_idx]
POOL_FLAGS = {k: [v[i] for i in pool_idx] for k, v in train_flags.items()}
NATURAL_IDX = list(range(len(POOL_TEXTS)))
GROUP_BY_LABEL = {}
for ident in INTERVENTIONS:
    per_label = {0: [], 1: []}
    for i, f in enumerate(POOL_FLAGS[ident]):
        if f:
            per_label[POOL_LABELS[i]].append(i)
    GROUP_BY_LABEL[ident] = per_label
    print(f"pool group {ident}: n0={len(per_label[0])} "
          f"n1={len(per_label[1])}", flush=True)
    if not per_label[0] or not per_label[1]:
        print(f"BLOCKED: group {ident} has an empty label cell",
              flush=True)
        results["blocked"] = ("pool group %s has an empty label cell"
                              % ident)
        save_results()
        print("BANDITS_DONE", flush=True)
        sys.exit(0)

# Fixed eval slices from the validation split (disjoint):
# proxy val 500, target val 1000 (superset of proxy val, paper:
# V_proxy subset V_target), WGA eval the next 6000.
PROXY_VAL = (val_texts[:PROXY_VAL_N], val_labels[:PROXY_VAL_N])
TARGET_VAL = (val_texts[:TARGET_VAL_N], val_labels[:TARGET_VAL_N])
WGA_TEXTS = val_texts[TARGET_VAL_N:TARGET_VAL_N + WGA_EVAL_N]
WGA_LABELS = val_labels[TARGET_VAL_N:TARGET_VAL_N + WGA_EVAL_N]
WGA_FLAGS = {k: v[TARGET_VAL_N:TARGET_VAL_N + WGA_EVAL_N]
             for k, v in val_flags.items()}
results["datasets"] = {
    "id": DS_ID, "train_pool": len(POOL_TEXTS),
    "train_toxic_rate": round(sum(POOL_LABELS) / len(POOL_LABELS), 4),
    "proxy_val": len(PROXY_VAL[0]), "target_val": len(TARGET_VAL[0]),
    "wga_eval": len(WGA_TEXTS),
    "wga_cell_sizes": {
        "%s/%d" % (k, y): int(sum(1 for f, lab in zip(v, WGA_LABELS)
                                 if f and lab == y))
        for k, v in WGA_FLAGS.items() for y in (0, 1)}}
print(f"pool={len(POOL_TEXTS)} proxy_val={len(PROXY_VAL[0])} "
      f"target_val={len(TARGET_VAL[0])} wga_eval={len(WGA_TEXTS)}",
      flush=True)
save_results()

# ---------------- models ----------------
tok = None
proxy_model = None
target_model = None
PROXY_ACTUAL = PROXY_ID
TARGET_ACTUAL = TARGET_ID
try:
    tok = AutoTokenizer.from_pretrained(PROXY_ID)
    proxy_model = AutoModelForSequenceClassification.from_pretrained(
        PROXY_ID, num_labels=2, torch_dtype=torch.float32).to(DEVICE)
    print(f"proxy loaded: {PROXY_ID}", flush=True)
except Exception as e:
    print(f"proxy load failed for {PROXY_ID}: {e}", flush=True)
    try:
        tok = AutoTokenizer.from_pretrained(FALLBACK_PROXY_ID)
        proxy_model = AutoModelForSequenceClassification.from_pretrained(
            FALLBACK_PROXY_ID, num_labels=2,
            torch_dtype=torch.float32).to(DEVICE)
        PROXY_ACTUAL = FALLBACK_PROXY_ID
        print(f"proxy loaded (fallback): {FALLBACK_PROXY_ID}", flush=True)
    except Exception as e2:
        print(f"fallback proxy load failed: {e2}", flush=True)
        results["blocked"] = ("proxy load failed for both %s and %s: %s"
                              % (PROXY_ID, FALLBACK_PROXY_ID, e2))
        save_results()
        print("BANDITS_DONE", flush=True)
        sys.exit(0)
try:
    target_model = AutoModelForSequenceClassification.from_pretrained(
        TARGET_ID, num_labels=2, torch_dtype=torch.float32).to(DEVICE)
    print(f"target loaded: {TARGET_ID}", flush=True)
except Exception as e:
    print(f"target load failed for {TARGET_ID}: {e}", flush=True)
    try:
        target_model = AutoModelForSequenceClassification.from_pretrained(
            FALLBACK_TARGET_ID, num_labels=2,
            torch_dtype=torch.float32).to(DEVICE)
        TARGET_ACTUAL = FALLBACK_TARGET_ID
        print(f"target loaded (fallback): {FALLBACK_TARGET_ID}", flush=True)
    except Exception as e2:
        print(f"fallback target load failed: {e2}", flush=True)
        results["blocked"] = ("target load failed for both %s and %s: %s"
                              % (TARGET_ID, FALLBACK_TARGET_ID, e2))
        save_results()
        print("BANDITS_DONE", flush=True)
        sys.exit(0)
results["proxy_actual"] = PROXY_ACTUAL
results["target_actual"] = TARGET_ACTUAL
if tok.pad_token is None:
    tok.pad_token = tok.eos_token or tok.sep_token
save_results()

# ---------------- train / eval primitives (fp32) ----------------
def batch_tensors(texts, labels, batch_size):
    """Yield (input_ids, attention_mask, labels) tensors."""
    for i in range(0, len(texts), batch_size):
        chunk_t = texts[i:i + batch_size]
        chunk_y = labels[i:i + batch_size]
        enc = tok(chunk_t, return_tensors="pt", padding=True,
                  truncation=True, max_length=MAX_LEN)
        yield (enc["input_ids"].to(DEVICE),
               enc["attention_mask"].to(DEVICE),
               torch.tensor(chunk_y, device=DEVICE))


@torch.no_grad()
def class_balanced_ce_eval(model, texts, labels, batch_size):
    """Class-balanced CE of a model on a fixed set (paper reward
    quantity). Per-example CE via reduction='none'."""
    import numpy as np
    model.eval()
    losses, labs = [], []
    for ids, attn, y in batch_tensors(texts, labels, batch_size):
        logits = model(input_ids=ids, attention_mask=attn).logits
        per = F.cross_entropy(logits.float(), y, reduction="none")
        losses.extend(per.cpu().tolist())
        labs.extend(y.cpu().tolist())
        del ids, attn, y, logits, per
        torch.cuda.empty_cache()
    return class_balanced_ce(losses, labs)


def train_block(model, optimizer, texts, labels, batch_size):
    """One block of gradient updates, fp32 weights + fp32 AdamW
    (see module docstring: pure bf16 collapsed the 2026-11-28
    WSP baselines). Returns mean loss."""
    model.train()
    losses = []
    for ids, attn, y in batch_tensors(texts, labels, batch_size):
        out = model(input_ids=ids, attention_mask=attn, labels=y)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())
        del ids, attn, y, out, loss
        torch.cuda.empty_cache()
    return sum(losses) / len(losses) if losses else 0.0


@torch.no_grad()
def predict_wga(model, texts, labels, flags):
    """Final WGA-16 + mean accuracy + macro-16 CE on the eval slice."""
    import numpy as np
    model.eval()
    preds, all_losses = [], []
    for ids, attn, y in batch_tensors(texts, labels, EVAL_BATCH):
        logits = model(input_ids=ids, attention_mask=attn).logits
        per = F.cross_entropy(logits.float(), y, reduction="none")
        preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
        all_losses.extend(per.cpu().tolist())
        del ids, attn, y, logits, per
        torch.cuda.empty_cache()
    cells = per_cell_accuracy(preds, labels, flags)
    acc = sum(int(p == g) for p, g in zip(preds, labels)) / len(labels)
    # macro-16 CE: mean per-example CE averaged over the 16 cells
    cell_ces = []
    losses = np.asarray(all_losses)
    labels_np = np.asarray(labels)
    for ident, fl in flags.items():
        fl = np.asarray(fl, dtype=bool)
        for y in (0, 1):
            m = fl & (labels_np == y)
            if m.any():
                cell_ces.append(float(losses[m].mean()))
    macro_ce = sum(cell_ces) / len(cell_ces) if cell_ces else 0.0
    return {"wga16": round(wga16(cells), 4),
            "mean_accuracy": round(acc, 4),
            "macro_ce16": round(macro_ce, 4),
            "n_eval": len(labels),
            "per_cell": {("%s/%d" % (k, y)): (round(v, 4) if v is not None else None)
                         for (k, y), v in cells.items()}}

# ---------------- shared warm-up ----------------
print("== shared warm-up: %d natural blocks ==" % WARMUP_BLOCKS, flush=True)
warm_rng = random.Random(SEED)
proxy_opt = torch.optim.AdamW(proxy_model.parameters(), lr=LR)
target_opt = torch.optim.AdamW(target_model.parameters(), lr=LR)
for b in range(WARMUP_BLOCKS):
    idxs = [warm_rng.randrange(len(POOL_TEXTS)) for _ in range(BLOCK_N)]
    b_texts = [POOL_TEXTS[i] for i in idxs]
    b_labels = [POOL_LABELS[i] for i in idxs]
    lp = train_block(proxy_model, proxy_opt, b_texts, b_labels, PROXY_BATCH)
    lt = train_block(target_model, target_opt, b_texts, b_labels, TARGET_BATCH)
    print(f"warmup block {b}: proxy_loss={lp:.4f} target_loss={lt:.4f}",
          flush=True)
    log_row("warmup", "", b, "natural", "", "", "", "",
            round(lt, 4), "", "", len(b_texts), "")
# Snapshot the warm-up checkpoint (CPU copies); every arm restarts here.
WARM_PROXY = {k: v.detach().cpu().clone()
              for k, v in proxy_model.state_dict().items()}
WARM_TARGET = {k: v.detach().cpu().clone()
               for k, v in target_model.state_dict().items()}
CE_PROXY_0 = class_balanced_ce_eval(proxy_model, *PROXY_VAL, PROXY_BATCH)
CE_TARGET_0 = class_balanced_ce_eval(target_model, *TARGET_VAL, EVAL_BATCH)
print(f"warm-up done: proxy CE={CE_PROXY_0:.4f} target CE={CE_TARGET_0:.4f}",
      flush=True)
results["warmup"] = {"proxy_ce": round(CE_PROXY_0, 4),
                     "target_ce": round(CE_TARGET_0, 4)}
save_results()

# ---------------- one arm ----------------
def run_arm(arm):
    """One closed-loop trajectory. Returns the arm's result dict."""
    import numpy as np
    print(f"== arm {arm} ==", flush=True)
    proxy_model.load_state_dict(WARM_PROXY)
    target_model.load_state_dict(WARM_TARGET)
    p_opt = torch.optim.AdamW(proxy_model.parameters(), lr=LR)
    t_opt = torch.optim.AdamW(target_model.parameters(), lr=LR)
    arm_rng = random.Random(SEED + hash(arm) % 1000)
    ell = ell_value(K, T_ROUNDS, DELTA)
    # Controller history (discounted): per-arm lists of proxy
    # rewards, paired residuals, target rewards, audited proxy
    # rewards (for the control-variate form).
    hist_p = {k: [] for k in range(K)}   # proxy rewards per pull
    hist_d = {k: [] for k in range(K)}   # paired residuals D = Z - Y
    hist_r = {k: [] for k in range(K)}   # target rewards (audits)
    hist_p_aud = {k: [] for k in range(K)}  # proxy rewards on audits
    ce_proxy_prev = CE_PROXY_0
    n_audits = 0
    # Farthest-point audit schedule for sparse_target (adaptive
    # rounds only; burn-in audits are separate).
    fp_sched = set(farthest_point_schedule(T_ROUNDS - T0,
                                           BUDGET - T0))
    trace = []
    for t in range(T_ROUNDS):
        # ---- choose intervention ----
        if t < T0:
            arm_k = t % K  # burn-in: balanced order, m0=1 each
            audit_planned = True
        else:
            us, ls = [], []
            for k in range(K):
                p_hat = discounted_mean(hist_p[k], GAMMA)
                b_hat = discounted_mean(hist_d[k], GAMMA)
                r_hat = (discounted_mean(hist_r[k], GAMMA)
                         if hist_r[k] else None)
                c_p = confidence_radius(SIGMA_P, len(hist_p[k]), ell)
                c_b = confidence_radius(SIGMA_B, len(hist_d[k]), ell)
                c_r = confidence_radius(SIGMA_R, len(hist_r[k]), ell)
                if arm == "proxy_only":
                    # UCB on the proxy only; no correction, no audits.
                    lo, hi = p_hat - c_p, p_hat + c_p
                elif arm == "sparse_target":
                    # UCB on sparse target rewards only.
                    if r_hat is None:
                        lo, hi = -float("inf"), float("inf")
                    else:
                        lo, hi = r_hat - c_r, r_hat + c_r
                else:  # mc_paced: corrected index, clipped (Eq. 10-13)
                    lo, hi = clipped_bounds(p_hat, b_hat, r_hat,
                                            c_p, c_b, c_r)
                ls.append(lo); us.append(hi)
            arm_k = select_arm(us)
            # ---- audit decision ----
            if arm == "proxy_only":
                audit_planned = False
            elif arm == "sparse_target":
                audit_planned = (t - T0) in fp_sched
            else:
                comp = max(us[j] for j in range(K) if j != arm_k)
                c_p_a = confidence_radius(SIGMA_P, len(hist_p[arm_k]), ell)
                c_b_a = confidence_radius(SIGMA_B, len(hist_d[arm_k]), ell)
                gate = query_gate(ls[arm_k], comp, c_b_a, c_p_a, RHO_Q)
                pi = pacing_pi(BUDGET - n_audits, T_ROUNDS - t)
                audit_planned = bool(gate and
                                     arm_rng.random() <= pi)
            if n_audits >= BUDGET:
                audit_planned = False
        ident = INTERVENTIONS[arm_k]
        # ---- build the block ----
        idxs = sample_block_indices(arm_rng, GROUP_BY_LABEL[ident],
                                    NATURAL_IDX, GROUP_N,
                                    GROUP_PER_LABEL, NATURAL_N)
        b_texts = [POOL_TEXTS[i] for i in idxs]
        b_labels = [POOL_LABELS[i] for i in idxs]
        # ---- rewards: CE decrease on the same update ----
        # Proxy: eval before (only needed on round 0 of the arm is
        # ce_proxy_prev) and after; reward = before - after.
        ce_p_before = ce_proxy_prev
        ce_t_before = None
        if audit_planned:
            ce_t_before = class_balanced_ce_eval(
                target_model, *TARGET_VAL, EVAL_BATCH)
        lp = train_block(proxy_model, p_opt, b_texts, b_labels, PROXY_BATCH)
        lt = train_block(target_model, t_opt, b_texts, b_labels, TARGET_BATCH)
        ce_p_after = class_balanced_ce_eval(proxy_model, *PROXY_VAL,
                                            PROXY_BATCH)
        y_reward = ce_p_before - ce_p_after
        ce_proxy_prev = ce_p_after
        z_reward = None
        if audit_planned:
            ce_t_after = class_balanced_ce_eval(
                target_model, *TARGET_VAL, EVAL_BATCH)
            z_reward = ce_t_before - ce_t_after
            n_audits += 1
        # ---- update controller statistics ----
        hist_p[arm_k].append(y_reward)
        if z_reward is not None:
            hist_d[arm_k].append(z_reward - y_reward)
            hist_r[arm_k].append(z_reward)
            hist_p_aud[arm_k].append(y_reward)
        row = {"round": t, "arm_k": arm_k, "intervention": ident,
               "proxy_reward": round(y_reward, 5),
               "target_reward": (round(z_reward, 5)
                                if z_reward is not None else None),
               "audited": bool(audit_planned)}
        trace.append(row)
        log_row("round", arm, t, ident, round(y_reward, 5),
                (round(z_reward, 5) if z_reward is not None else ""),
                bool(audit_planned), n_audits, round(lt, 4), "", "", "",
                "")
        print(f"[{arm}] t={t} {ident} Y={y_reward:+.5f} "
              f"Z={('%.5f' % z_reward) if z_reward is not None else '-'} "
              f"audits={n_audits}/{BUDGET}", flush=True)
    # ---- final WGA-16 on the frozen eval slice ----
    final = predict_wga(target_model, WGA_TEXTS, WGA_LABELS, WGA_FLAGS)
    print(f"[{arm}] FINAL WGA-16={final['wga16']:.4f} "
          f"acc={final['mean_accuracy']:.4f} "
          f"macroCE={final['macro_ce16']:.4f} audits={n_audits}",
          flush=True)
    log_row("eval", arm, "", "", "", "", n_audits, "", "",
            "wga16", final["wga16"], final["n_eval"], "")
    log_row("eval", arm, "", "", "", "", n_audits, "", "",
            "mean_accuracy", final["mean_accuracy"], final["n_eval"], "")
    res = {"wga16": final["wga16"],
           "mean_accuracy": final["mean_accuracy"],
           "macro_ce16": final["macro_ce16"],
           "n_eval": final["n_eval"],
           "per_cell": final["per_cell"],
           "rounds": T_ROUNDS, "audits_used": n_audits,
           "audits_planned": BUDGET,
           "trace": trace}
    return res

# ---------------- run ----------------
arm_table(list(ARM_NAMES))
results["arms"] = {}
save_results()
for arm in ARM_NAMES:
    elapsed = (time.time() - T0_TIME) / 60
    if elapsed > HARD_STOP_MIN:
        print(f"HARD STOP: elapsed {elapsed:.1f} min > {HARD_STOP_MIN}, "
              f"skipping {arm} and later arms", flush=True)
        results["arms"][arm] = {"wga16": None,
                                "skipped": "hard-stop time gate"}
        continue
    if elapsed > TIME_GATE_MIN and arm != ARM_NAMES[0]:
        print(f"TIME-GATE: elapsed {elapsed:.1f} min > {TIME_GATE_MIN}, "
              f"skipping {arm}", flush=True)
        results["arms"][arm] = {"wga16": None,
                                "skipped": "time-gate"}
        continue
    print(f"== arm {arm} ==", flush=True)
    try:
        results["arms"][arm] = run_arm(arm)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"ARM FAILED {arm}: {type(e).__name__}: {e}", flush=True)
        results["arms"][arm] = {"wga16": None,
                                "failed": "%s: %s" % (type(e).__name__, e)}
    save_results()

# ---------------- contrasts ----------------
def _wga(arm):
    r = results["arms"].get(arm, {})
    return r.get("wga16")
if _wga("mc_paced") is not None and _wga("sparse_target") is not None:
    results["contrasts"]["mc_minus_sparse_wga16_pts"] = round(
        100 * (_wga("mc_paced") - _wga("sparse_target")), 2)
if _wga("mc_paced") is not None and _wga("proxy_only") is not None:
    results["contrasts"]["mc_minus_proxy_wga16_pts"] = round(
        100 * (_wga("mc_paced") - _wga("proxy_only")), 2)
if _wga("sparse_target") is not None and _wga("proxy_only") is not None:
    results["contrasts"]["sparse_minus_proxy_wga16_pts"] = round(
        100 * (_wga("sparse_target") - _wga("proxy_only")), 2)
print("CONTRASTS", json.dumps(results["contrasts"]), flush=True)

save_results()
metrics_f.close()
print("RESULTS", json.dumps(
    {k: v for k, v in results.items() if k != "arms"}, indent=1),
    flush=True)
print("BANDITS_DONE", flush=True)
