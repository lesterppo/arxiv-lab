# Pessimistic Process Supervision for Medical Reasoning — arXiv:2612.04036

**Article:** https://arxiv.org/html/2612.04036v1 — Ghebriout, Guibon, Lerner,
Cerisara (LORIA), "Pessimistic Process Supervision for Medical Reasoning".
Additional run explicitly ordered by Peter 2026-12-03 ~18:56 HKT (same-day
override; today's earlier sessions 2612.00629 copula and 2612.02912
forgetting were NOT re-tested).

## Why picked

AGENT 4, TUNE 4. The mechanism — 3-label step supervision (correct /
error / inherited) plus a source index for inherited steps, with revision
restarting at the predicted source instead of the first flagged step —
generalises beyond medical reasoning to any multi-step agent reasoning
trace. The training side (LoRA PRM on an 8B backbone, loss = label CE +
source CE) is shrinkable to a T4; the paper's full 162,848-trace / 4x H100
run is not replicable, so the experiment is shrunk, never the model.

## What the paper claims

- Step labels: `correct` / `error` (introduces a new error) /
  `inherited` (continues an earlier error); inherited steps carry a
  source index pointing at the step where the error began. Correct steps
  can still follow an error.
- Score r_t = p_t(correct); flag when r_t < tau; trace score =
  min_t r_t. SC+RM sums trace scores by final answer. Revision inspects
  the LAST flagged step: error → restart at t; inherited → restart at
  argmax source. A later inherited prediction can redirect revision to
  an earlier source that was initially undetected.
- Paper numbers (MedQA, Qwen3-8B, LoRA r=32/alpha=64, lambda=1.0):
  error-detection F1 0.852 (binary 0.688, naive 0.754); macro-F1 0.812;
  inherited accuracy 79.8%; source accuracy 84.1% vs first-error 54.6% /
  nearest-error 69.2%; on initially-undetected sources 31.4% vs 0.0% /
  14.1%. MedQA SC+RM (N=32) 77.85% vs binary 73.76 / naive 71.01.
  Revision predicted-source 83.03% vs first-error 77.06% (+5.97, 95% CI
  3.8–7.8), initial trace 65.83%.
- Code / trained PRM / traces "will release" — no repo link in the
  paper, so all tests here use synthetic traces with known injected
  errors; no paper data is claimed.

## What was built

- **Agent track (primary):** `src/arxiv_lab/agent/pessimistic_prm.py`
  — the mechanism as a portable stdlib-only module (3-label scoring,
  source prediction, both restart rules, SC+RM, binary/naive target
  derivation, all paper metrics, revision simulator, synthetic-trace
  generator + simulated PRMs with stated detection parameters).
  CPU test `tests/test_pessimistic_prm_cpu.py` (E1–E6, deterministic).
- **Rust second stage:** `rust/` — pure-std port (`pessimistic-prm-rs`),
  `verify` binary mirroring E1–E6, 13 unit + 6 deep tests, Python-vs-
  Rust parity sweep (700 cases, 0 mismatches), 100k-trace soak. See
  `rust/README.md`.
- **Training track:** `colab_pessimistic_prm.py` — Colab T4 driver,
  Qwen3.5-9B NF4 QLoRA r=32/alpha=64 (paper's rank), two arms sharing
  one frozen backbone load: (1) pessimistic (3-label + source heads,
  loss = label CE + 1.0·source CE), (2) binary (2-way head on the
  binary target; naive derived by flag-all-after-first). Synthetic
  arithmetic traces (240 train / 120 held-out, 3–9 steps, labels
  verified independently against the arithmetic). LR deviation stated
  in the driver: LoRA 1e-4 / head 1e-3 (paper's 2e-5/1e-4 are for 3
  epochs over 162k traces; at 60 steps the heads would not move).

## Results

### Agent track — Python CPU test (tau=0.5, N=2000 traces)

| Experiment | Measured | Paper |
|---|---|---|
| E2 source acc. (overall / undetected) | PRM 0.736 / 0.401; first-error 0.459 / 0.000; nearest 0.519 / 0.000 | 0.841 / 0.314; 0.546 / 0.000; 0.692 / 0.141 |
| E3 error-detection F1 (pooled) | ours 0.868, binary 0.681, naive 0.741 | 0.852 / 0.688 / 0.754 |
| E4 macro-F1 / inherited acc. | 0.798 / 0.674 | 0.812 / 0.798 |
| E5 iterative revision (≤3 attempts) | predicted-source 0.719, first-error 0.688; undetected subset 0.512 vs 0.089 | answer acc. 83.03 vs 77.06 |
| E6 SC+RM (2000 q × 4 traces) | ours 0.765, binary 0.738, naive 0.720 | 0.7785 / 0.7376 / 0.7101 |

Every ordering in the paper reproduces: PRM source accuracy beats
both heuristics (incl. 0.401 vs 0.000 on initially-undetected
sources, the paper's key discriminator); F1 ordering ours > naive >
binary; revision gain concentrates on undetected sources.

### Rust second stage

`cargo test --release --offline`: 13 unit + 6 deep tests, all pass.
`pessprm-verify` passes on seeds 42 and 12345 with the same orderings
(E3 0.855/0.689/0.768; E5 0.717 vs 0.697; E2 PRM 0.749 > first 0.441 /
nearest 0.504). Parity sweep: 700 cases, **0 mismatches**, worst float
diff 1.11e-16. Soak: 100k traces. See `rust/README.md`,
`rust/results.json`.

### Training track — Colab T4 (DONE, `pessprm-1203d`, cyc236ha)

Qwen3.5-9B NF4 QLoRA r=32/alpha=64, 60 opt steps per arm, 240 train /
120 held-out synthetic arithmetic traces. Loss decreased in both arms
— the heads are learnable at this scale. Results in
`pess_prm_results.json` / `pess_prm_metrics.csv`.

| Metric (held-out, tau=0.5) | Pessimistic arm | Binary arm | Paper (MedQA) |
|---|---|---|---|
| loss first-5 → last-5 | 2.423 → 0.833 | 1.036 → 0.0001 | — |
| error-detection F1 | 0.979 | 1.0 (naive 0.958) | 0.852 / 0.688 / 0.754 |
| macro-F1 | 0.963 | 0.487* | 0.812 |
| inherited accuracy | 0.485 | 0.0* | 0.798 |
| source accuracy | **0.534** | 0.165* | 0.841 |
| first-error / nearest-error source acc. | 0.893 / 0.951 | 0.893 / 0.388 | 0.546 / 0.692 |
| source acc. on initially-undetected (n) | 0.667 (n=3) | 0.0 (n=0) | 0.314 (vs 0.0 / 0.141) |

\* Binary arm has no 3-label or source head (inherited acc. 0.0 and
source acc. 0.165 are structural, not learned — it predicts source 0
always); its macro-F1 is capped by the missing inherited class.

Two honest negatives at this scale:

1. **Source head loses to the heuristics (0.534 vs 0.893/0.951)** —
   opposite to the paper. Undertrained (60 steps, source head from
   scratch, combined loss still 0.833) AND the synthetic data makes the
   heuristics near-perfect: the generator's single-active-error chain
   means the nearest preceding error IS the active error by
   construction (nearest 0.951; the perfect-predictor check already
   showed first-error 0.899 on ground-truth labels). On MedQA the
   heuristics are weak (0.546/0.692) because real traces carry
   multiple independent errors and corrections. The training leg does
   not reproduce the paper's source-accuracy claim at this scale/data.
2. **Error-F1 comparison is at ceiling (0.979 vs 1.0)** — spotting
   wrong 2-digit arithmetic is trivial for a 9B base, so the paper's
   F1 discrimination (0.852 vs 0.688) does not reproduce here. Ceiling
   effect, not a refutation.

Binary-arm caveat: the driver reuses one backbone load for both arms
and the second `get_peft_model` raised PEFT's double-wrap warning
("modify a model with PEFT for a second time… call `.unload()`");
the binary probe loss (2.53) indicates a fresh adapter, but the arm
is not provably clean. The pessimistic arm ran first and is
unaffected. Retry must reload the base per arm (or `.unload()`).

Attempts 1–3: cyc236es and kyu009009 both PROVISION_FAILED
(auth-expired — two dead refresh tokens in the pool today, flagged
for Peter, fresh browser OAuth needed, not attempted here); attempt 2
on kyu008008 died on a bf16/fp32 dtype mismatch at the probe step,
fixed with `.float()` casts at the five head call sites. See
RUN_LOG.md and `train-run-1203*.json`.

## Verdict

**PARTIAL** — the mechanism as decision logic is SUPPORTED (agent
track + Rust leg reproduce every paper ordering, including the
initially-undetected-source discriminator), but the learned-PRM leg
does NOT reproduce the paper's claims at T4 scale: the trained source
head loses to the first-error/nearest-error heuristics (0.534 vs
0.893/0.951) and the error-F1 comparison is at ceiling (0.979 vs
1.0), with the causes identified (60-step undertraining; synthetic
arithmetic traces make the heuristics near-perfect and error-spotting
trivial). Resume state for a retry: driver
`colab_pessimistic_prm.py` is fixed and ready; raise OPT_STEPS to
~150 and TRAIN_N to ~600, make the synthetic data harder for the
heuristics (raise p_new_while_active so traces carry multiple
independent errors, and/or use harder multi-digit arithmetic), and
reload the base model per arm (or `.unload()`) to kill the PEFT
double-wrap. Needs a working Colab account/token; cyc236es and
kyu009009 refresh tokens appear dead (fresh browser OAuth needed).

### Retry 2026-12-04 — ran, verdict unchanged (PARTIAL)

Retry ran on cyc236ha (recorded fallback after 3 failed cyc236es
provisions; rotation untouched, Dec 5 daily pick kyu009009 intact):
150 steps, TRAIN_N 600, harder data, DONE in 164.5 min. Pessimistic
loss 2.284 -> 0.424, source acc. 0.615 (Dec 3: 0.534), inherited
acc. 0.615 (0.485) — the head improves, but both decision criteria
still fail: error F1 0.9946 vs binary 1.0 (ceiling holds) and source
acc. still loses to first-error 0.738 / nearest-error 1.0. The
nearest-error heuristic is a near-oracle on this generator by
construction (an inherited step's source IS the latest ERROR step),
and the undetected-source subset is n=0, so the design cannot
discriminate the paper's source claim at this scale. The `unload()`
fix held (no PEFT warning; binary arm clean). Token note corrected:
cyc236es's refresh token proved ALIVE on re-check (refresh
succeeded 22:30 HKT Dec 4) — its provision failures are a session-
creation issue, not a dead token; no fresh OAuth needed on this
evidence. See RUN_LOG.md "Retry 2026-12-04" for the full record.

### V3 2026-12-05 — ran, verdict unchanged (PARTIAL)

Peter tapped run 15:59 HKT. V3 generator (staged that morning):
two interleaved tracks A/B with independent state, half of ERRORs
operand slips, "Using {carried}," cue dropped; same format,
TRAIN_N 600, OPT_STEPS 150, Qwen3.5-9B NF4 QLoRA r=32/alpha=64.
Criteria fixed in advance: (a) source acc. beats BOTH heuristics;
(b) undetected-source subset reported with n, gated only if n>=20;
error F1 vs binary reported, not gated.

The combined two-arm run was reclaimed 3x (16/78/51 min) amid
capacity failures, so the arms were split into separate ~90-min
sessions (ARM env in the driver; config/criteria unchanged).
Pessimistic arm DONE on ppoppo205 (`pessprm-1205-v3p1`,
11:33–13:10 UTC): loss 3.757 -> 0.582; **source acc. 0.613 vs
first-error 0.601 / nearest-error 0.815** (n_inherited 173) —
criterion (a) FAILS: the head now beats first-error but not
nearest-error. Undetected-source subset n=0 again (criterion (b)
not gated). Error F1 0.970, naive F1 0.794, macro-F1 0.972,
inherited acc. 0.549.

Interpretation: the generator redesign worked as designed —
measured nearest-error 0.815 matches the perfect-detection
prediction (0.815), so nearest is no longer an oracle — but the
learned source head (0.613) still does not beat it at 150 steps /
600 traces. Operand slips did not create an undetected-source
subset: detection F1 0.970 means nearly every source step is
flagged. This is a negative result for the head at this scale,
not a test-design artifact this time. Two tracks deviate from
the paper's single chain, so v3 tests the source-attribution
mechanism, not the MedQA claim; verdict stays PARTIAL.

Binary arm BLOCKED: 19 provision attempts (b0-b18, 13:10-16:01 UTC,
ppoppo205/kyu008008 alternating) all gpu-unavailable/capacity, so
error F1 vs binary is unreported this run (reported-not-gated
criterion; pessimistic error F1 0.970 stands alone).

Files: `colab_pessimistic_prm_v3.py`,
`pess_prm_results_v3_pessimistic.json`,
`pess_prm_metrics_v3_pessimistic.csv`,
`pess_prm_progress_v3_pessimistic.json`,
`train-run-1205-v3-pessimistic.json`.

## Honest limits

- All CPU/Rust numbers use a SIMULATED PRM with stated detection
  parameters (error-step detection 0.75, inherited 0.90, source
  correctness 0.84 / 0.35 undetected, label confusion 0.35) — they
  validate the decision logic (scoring, restart rules, aggregation,
  metrics), not a learned PRM's quality. That is the training track's
  job.
- The simulated PRM's source accuracy (0.736) sits below the paper's
  0.841 because the sim's error-step detection (0.75) leaves 25% of
  sources initially undetected (paper: ~10–19% implied); inherited
  accuracy (0.674 vs 0.798) likewise. The ORDERINGS, not the absolute
  values, are the claim being tested here.
- The revision gain in simulation (+3.1 pts overall, +42 pts on the
  undetected subset) is smaller than the paper's +5.97, for the same
  reason: fewer undetected sources to rescue in the paper's data
  would widen the gap the other way; the structural result — the gain
  concentrates on initially-undetected sources — is what the
  mechanism predicts and what the test confirms.
- Training track uses synthetic arithmetic traces, not MedQA, and 240
  traces / 60 steps, not 162,848 traces / 3 epochs on 4x H100. A
  positive training result shows the head is learnable at this scale,
  not that it matches the paper's MedQA numbers.
- The trained source head UNDERPERFORMS the heuristics at this scale
  (0.534 vs first-error 0.893 / nearest-error 0.951), the reverse of
  the paper (0.841 vs 0.546/0.692): 60 steps undertrains a from-scratch
  source head, and the single-active-error synthetic chain makes the
  nearest-error heuristic near-perfect by construction. The error-F1
  comparison is at ceiling (0.979 vs 1.0) because spotting wrong
  2-digit arithmetic is trivial for a 9B base. These are limits of
  this shrink, not a refutation of the paper — but they are also not
  a reproduction, which is why the verdict is PARTIAL.
- The binary arm carries a PEFT double-wrap caveat (second
  `get_peft_model` without `.unload()`; probe loss 2.53 suggests a
  fresh adapter, but not provably clean). The pessimistic arm ran
  first and is unaffected.
- The naive baseline in the training track is derived from the binary
  run's predictions (flag-all-after-first), not a separately trained
  naive PRM as in the paper — stated shrink.
