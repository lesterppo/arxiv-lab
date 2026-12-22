# Rust second stage — `verification_loops` (arXiv:2612.35337)

Zero-dependency Rust port of `src/arxiv_lab/agent/verification_loops.py`.

## Contents

- `Cargo.toml` — zero external dependencies.
- `src/lib.rs` — `SplitMix64`, `LoopParams`, `fixed_round_*`,
  `accept_stop_*`, `ChainNode`, `eval_chain`, `chain_importance`,
  `greedy_allocate_rounds`, `DagNode`, `eval_dag_exact`,
  `check_dag_conditional_non_harm`, `pooled_prediction_audit`.
- `src/main.rs` — `verify` mode (default, independent seed
  `0x5EED_2612_3533_7001`) and `--parity` stdin/stdout mode.
- `tests/loop_tests.rs` — 4 unit/property tests covering Theorems 1–3,
  Propositions 1–2, Examples 1–3, Theorem 5, and `SplitMix64`.
- `parity.py` — 3,000-case Python-vs-Rust parity harness.
- `results.json` — recorded output of `verify` and `parity.py`.

## Measured results

- `cargo test`: **4/4 passed** (0 failed).
- `verify` (independent seed `0x5EED_2612_3533_7001`):
  - `thm2c_violations`: `0 / 8,000`
  - `thm2d_violations`: `0 / 2,000`
  - `non_additivity_hits`: `524 / 5,056` (`10.36%`)
  - `thm3_violations`: `0 / 1,000`
  - `marginal_only_harmful`: `286 / 1,000` (`28.6%`)
  - `greedy_violations`: `0 / 500` (`min_ratio = 1.000000`)
  - `pooled_violations`: `0 / 2,000` (`max_gap = 0.238492`)
- `parity.py` (`3,000` random cases: 600 each of `FR`, `AS`, `CH`, `DAG`, `POOL`):
  - `mismatches`: `0`
  - `max_abs_err`: `3.331e-16` (tolerance `1e-12`).

## Known divergences from Python

None in mechanism semantics. Rust uses fixed-length slices instead of
Python dicts for node-to-loop maps in hot loops, with identical IEEE-754
`f64` arithmetic.
