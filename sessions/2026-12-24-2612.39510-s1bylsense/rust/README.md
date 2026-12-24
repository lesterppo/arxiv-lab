# S1bylSense Rust Second Stage (`s1bylsense_lab`)

Zero-dependency Rust port of the pure compute-investment and Investment Gate logic in `src/arxiv_lab/agent/s1bylsense.py` (`arXiv:2612.39510`).

## Verification Run

- `cargo test`: **6/6 passed** (`test_expected_improvement_and_cutoff`, `test_pointwise_regret_and_high_lambda`, `test_stopping_thresholds_and_crossing`, `test_gate_step_invariants`, `test_independent_seed_soak_30k`, `test_parity_digest_matches_python`).
- **Independent-seed soak** (`seed = 987654321`, `30,000` cases):
  - `prop21_violations`: `0`
  - `high_lam_violations`: `0`
  - `prop31_branch_mismatches`: `0`
  - `lam_mono_violations`: `0`
  - `pretest_bypasses`: `0`
  - `alpha_plus_mono_violations`: `1381` (== `theta_minus_oob`: `1381`)
  - `alpha_minus_mono_violations`: `1426` (== `theta_plus_oob`: `1426`)
  - `crossed_thresholds`: `21545`
- **Python-vs-Rust parity** (`SplitMix64`, `seed = 20261224`, `count = 2500`):
  - FNV-1a 64-bit digest: **`ef84775727884e45`** (exact match with Python; no exported parity JSON).

## Deliberate Divergences from Python

1. **Out-of-scope components:** `brier_decomposition_grouped`, `schervish_integrated_regret`, and the synthetic `simulate_grounding_episode` loop remain in Python only; the Rust crate ports the pure per-state math, stopping thresholds, and `gate_step` state transition logic.
2. **Error handling:** Invalid parameter guards (`a + b <= 0`, non-positive penalties, invalid `v_t`) use `assert!`/`panic!` instead of Python `ValueError`.
3. **Optional branch-specific rates:** `stopping_thresholds` in Rust uses symmetric `(a, b)` matching the primary Eq. (9) signature; Python additionally accepts optional `(a_minus, b_minus)`.
