# Rust second stage — arXiv:2612.34839 (`recovery_eval`)

Zero-dependency Rust port of `src/arxiv_lab/agent/recovery_eval.py`.

## Files
- `Cargo.toml` / `Cargo.lock` — zero external crates.
- `src/lib.rs` — multiset scoring (`matched_and_extra`, `score_exact_match`, `score_precision`, `score_f1`), rule classifier `classify_rule_alpha`, gate `policy_pi_sigma_alpha`, `check_prop1`, `dual_score_episodes`, additive/ratio scorers, `reordering_bound`, `upper_left_hull`, `first_change_price`, `implied_ratio_price`, `match_additive_to_ratio`, `paper_table_panels`, and bit-exact `SplitMix64`.
- `src/main.rs` — `verify [seed]` mode and `parity` stdin/stdout mode.
- `tests/recovery_eval_tests.rs` — 5 integration tests including a 5,000-case random soak.
- `parity.py` — 2,500-case Python-vs-Rust parity harness (`1,250` Prop 1 + `1,250` Prop 2).

## Commands & Measured Results
- `cargo test`: **5 passed, 0 failed** (including 5,000-case soak in 0.03s).
- `cargo build --release && ./target/release/recovery_eval verify 998244353`:
  - `dual_zero_residual = true`
  - `indep_ok = 3/3`, `finite_ok = 13/13`, `prop2_viol = 0`
  - `matched_ok = 31722/31722`
  - `add_chg = 9/16`, `rat_chg = 4/16`, `med_imp_max = 0.121246`
  - `12,000` random sweep cases (`seed = 998244353`): `0` Prop 1, `0` Prop 2, `0` hull, `0` ratio-matching violations.
- `python3 parity.py` (`seed = 777666555`): **2,500 / 2,500 exact matches, 0 mismatches**.

## Known Divergences
- None. Both implementations use `f64`, identical `1e-12` tie-break tolerance, and identical `SplitMix64`.

## Verdict
**VERIFIED** (secondary Rust confirmation; Python remains primary verdict carrier).
