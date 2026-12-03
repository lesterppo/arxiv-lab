# pessimistic-prm-rs

Rust port of the pessimistic process-supervision mechanism from
`lesterppo/arxiv-lab` (arXiv:2612.04036, "Pessimistic Process
Supervision for Medical Reasoning", Ghebriout et al., LORIA, 2026),
pure std, no external crates, no network, no model calls.

## What is ported

| Python (`arxiv_lab/agent/pessimistic_prm.py`) | Rust (`pessimistic_prm_rs`) |
|---|---|
| `CORRECT/ERROR/INHERITED`, `MAX_STEPS` | same constants |
| `step_score`, `trace_score`, `flagged_steps` | same names |
| `predicted_label`, `predicted_source` | same names |
| `restart_point` (both rules) | same name |
| `derive_binary_labels`, `derive_naive_labels` | same names |
| `error_detection_f1`, `macro_f1` | same names |
| `inherited_accuracy`, `source_accuracy` | same names |
| `heuristic_source`, `heuristic_source_accuracy` | same names |
| `scrm_select` | same name |
| `revise_trace`, `trace_is_clean` | same names |
| `generate_trace` | same name (label distribution only; no arithmetic text) |
| `simulate_prm`, `simulate_binary_prm`, `simulate_naive_prm` | same names, same stated parameters |
| `random.Random` | `Rng` (xorshift64*) |

## Build and test

```bash
cargo test --release --offline   # 13 unit tests + 6 deep tests
cargo build --release --offline
./target/release/pessprm-verify            # live-test verification (seed 42)
./target/release/pessprm-verify 12345      # second seed
python3 tests/parity_sweep.py              # Python-vs-Rust parity, 0 mismatches
```

The verify binary runs the full E1–E6 experiment set in ~0.1 s
(the Python CPU test takes ~1 s).

## Verify results (seed 42)

```
E1 units/edges: OK
E2 source accuracy (n=2147 inherited, 532 initially-undetected):
   PRM argmax-source : 0.749 overall / 0.421 undetected (paper 0.841 / 0.314)
   first-error heur. : 0.441 overall / 0.000 undetected (paper 0.546 / 0.000)
   nearest-error heur: 0.504 overall / 0.000 undetected (paper 0.692 / 0.141)
E3 error-detection F1 (pooled, 2000 traces): ours 0.855, binary 0.689, naive 0.768 (paper 0.852 / 0.688 / 0.754)
E4 macro-F1 0.788 (paper 0.812); inherited accuracy 0.677 (paper 0.798)
E5 iterative revision success (<=3 attempts) on 938 traces with an error: predicted-source 0.717, first-error 0.697 (paper answer acc 83.03 vs 77.06)
   on 244 traces whose error source was initially undetected: predicted-source 0.533, first-error 0.107
E6 SC+RM answer accuracy (2000 questions x 4 traces): ours 0.770, binary 0.766, naive 0.745 (paper MedQA 0.7785 / 0.7376 / 0.7101)
ALL PESSIMISTIC-PRM RUST CHECKS PASSED
```

Seed 12345 gives the same orderings (E3 0.862/0.692/0.760;
E5 0.707 vs 0.690; E2 PRM 0.751 > first 0.407 / nearest 0.467).
Full numbers in `results.json`.

## Parity

`tests/parity_sweep.py` compares Python vs Rust with 0 mismatches
required on 700 explicit cases (500 trace cases with random
label/source probability vectors incl. exact ties and tau edges, plus
200 SC+RM pools): flagged steps, predicted labels/sources, both
restart rules, trace score, error-detection tp/fp/fn, macro-F1,
inherited/source accuracy counts (ints exact, floats <1e-9), and the
SC+RM winner (exact). Result: **0 mismatches, worst float diff
1.11e-16**.

## Deliberate divergences from Python

- **RNG**: Python uses `random.Random` (Mersenne Twister); Rust uses
  xorshift64* (`Rng`). The two streams are NOT identical, so
  cross-language equality is checked by the parity sweep over
  explicit cases, not by shared seeds. The verify binary's experiment
  numbers therefore differ slightly from the Python CPU test's (same
  orderings, same thresholds).
- **Naive PRM simulation**: Python's `simulate_naive_prm` reuses the
  binary PRM's draws (it calls `simulate_binary_prm` then re-flags);
  Rust draws fresh per step with the same per-step flag probabilities
  (0.85 on error/inherited steps, 0.05 on correct steps) and the same
  flag-all-after-first rule. The outcome distribution is identical;
  only the RNG consumption differs.
- **Representational only**: predictions are plain structs (no
  dicts), answers are `char`, sources are `Option<usize>`.
  `revise_trace` takes `Option<usize>` for the restart instead of
  Python's `None`-able int. No mechanism difference.

## Deep tests

- `property_restart_matches_oracle_on_random_predictions`: 5,000
  random prediction vectors x 2 rules vs an independently written
  brute-force oracle, plus restart/trace-score/SC+RM invariants.
- `property_metrics_are_bounded_and_consistent`: 2,000 traces; F1 /
  precision / recall / macro-F1 / inherited / source accuracy in
  [0, 1]; tp+fn equals the positive count; inherited accuracy <=
  source accuracy; first-error heuristic is exactly 0 on the
  initially-undetected subset.
- `property_revision_never_changes_length_or_prefix`: 3,000 traces;
  revision preserves length and prefix; a failed repair puts the new
  error at the restart step.
- `property_label_derivations`: 3,000 traces; naive target is 1
  exactly until the first non-correct step; binary is 1 exactly on
  correct steps.
- `soak_100k_traces`: 100,000 traces through every mechanism
  function (~0.1 s), asserting expected error/inherited counts.
- `thread_identity_stateless_mechanism`: the same seeded experiment
  on 8 threads must agree exactly (the mechanism is stateless).
