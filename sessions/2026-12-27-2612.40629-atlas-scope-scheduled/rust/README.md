# atlas-scope (Rust parity leg)

Zero-dependency Rust port of the pure core of `../atlas_scope.py`
(arXiv:2612.40629 ATLAS-Scope): `compile_scope`, `derive_scope`,
`dispatch_decision`, scope masks as `u128`.

Run: `cargo test` and `cargo run --release` (prints the 4,000-case
parity allow/deny counts and FNV-1a digest, which must match
`../results.json` `c7_parity_python`).
