# Rust second stage — SeqPass (2612.50708)

Zero-dependency port of `../seqpass.py` estimators (pass_at_k, Chen
subset estimator, indicator, IPW first-success, endpoint-coverage
check, variance lower bound), mirroring Python operation-for-operation.

Live run (cargo 1.99.1, offline): `cargo test` 3/3 passed;
`cargo run` verify binary passed spot checks.

Parity: FNV-1a digest over 2,400 deterministic LCG cases (4 estimator
values each, quantized to a 1e-12 grid) identical in Python and Rust:
`07492dd82a9122a3`, 0 mismatches. Two quantization divergences were
found and fixed during the port, both documented in code: Python
banker's rounding vs Rust half-away, and scaled IPW weights above
2^52 where `f64::round` and `floor(x+0.5)` diverge — both sides now
use `floor(v*1e12 + 0.5)`. `pass_at_k` uses repeated multiplication
(not `pow`) on both sides for bit-identical floats.

No `target/` shipped. See `results.json`.
