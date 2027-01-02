# Rust leg — ProtoGuard (arXiv:2612.48936)

Zero-dependency port of the protocol validator + deterministic
pre-delivery monitor (`src/lib.rs`), unit tests in
`tests/test_protoguard.rs`, parity binary in `src/main.rs`.

Parity: 2,500 generated cases (same LCG case spec as Python
`experiment.parity_digest`), FNV-1a digest over validator defect mask +
monitor delivered/blocked/final state per case. Python and Rust digests
match (see session README / `results.json`); 0 mismatches by digest
equality over the full case stream.

Run: `cargo test --release && cargo run --release -- 2500`
