# Rust parity leg — arXiv:2612.40924

Zero-dependency crate mirroring `policy_metrics` / Theorem 1 checks from
`../checking_underpaid.py`. `cargo test` runs unit tests; `cargo run`
prints the FNV-1a digest over 3,000 deterministic LCG cases, which must
match `parity.fnv1a_digest` in `../results.json` (quantized to 1e-6).
