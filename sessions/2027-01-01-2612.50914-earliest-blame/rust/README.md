# Rust port — EarliestBlame (2612.50914)

Zero-dependency port of `../earliest_blame.py`: same fact-mask workflow
model, same LCG case generator (call order is the parity contract),
same FNV-1a parity digest. No deliberate divergences.

Run in the Antigravity VM (cargo/rustc 1.100.0): `cargo test --release`
8/8 pass; `cargo run --release` verify binary: 25,000-case soak vs
backward-fixpoint oracle, 0 mismatches; 41/41 constructed aggregate
variants; parity digest over 2,500 cases `b9c39cf108508f7f`, identical
to Python. Results in `results.json` (elapsed-free), fetched
sha256-verified. No `target/` committed.
