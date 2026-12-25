# audit_starvation (Rust second stage — arXiv:2612.41276)

Zero-dependency Rust implementation of the exact two-phase/single-phase Bland-rule simplex solver for Eq. 2 of [arXiv:2612.41276](https://arxiv.org/abs/2612.41276), plus `rank_policy`, `tv_distance`, SplitMix64 PRNG, and 64-bit FNV-1a parity hashing.

## Verification

```bash
cargo test --release
cargo run --release > results.json
```

- **Integration tests:** 5/5 passed (including exact Python parity digest match).
- **Python-vs-Rust parity:** 2,048 seed-generated LP problems (`0x9a8b7c6d41276001`), FNV-1a 64-bit digest `827dd5edb060d1c3` (matches Python exactly).
- **Independent-seed soak:** 25,000 random LP problems (`0x5eed41276c250001`):
  - `budget_ok`: 25,000 / 25,000
  - `bounds_ok`: 25,000 / 25,000
  - `lower_bound_ok` ($z^* \ge B$): 25,000 / 25,000
  - `vertex_ok` (fractional strata $\le T$): 25,000 / 25,000
  - `tv_ok` (total-variation robustness bound with $\kappa=0.05$): 500 / 500
