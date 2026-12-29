# Rust Second Stage — `kv_coverage` (arXiv:2612.42768)

Zero-dependency Rust (`rustc 1.100.1`, `cargo 1.100.1`, edition 2021) port of `src/arxiv_lab/agent/kv_coverage.py`.

## Verification Summary
- `cargo test --test integration`: **5/5 passed**
- Independent-seed soak (`0x5a17261242768001`, 25,000 cases):
  - `budget_failures`: `0`
  - `static_starve_failures`: `0`
  - `rotate_bound_failures`: `0`
  - `gini_order_failures`: `463` (confirms the Python finding that Gini is non-monotonic in short-horizon `k=1` regimes)
- Python-vs-Rust parity (2,000 seed-generated cases, FNV-1a 64-bit, `round_ties_even` aligned):
  - Digest: `a53c9cf04219ff50` (exact match)

## Running
```bash
cargo test
cargo run --quiet
```
