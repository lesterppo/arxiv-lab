# Rust parity leg — Cyrene gate core (arXiv:2612.42782)

Zero-dependency port of the integer gate-decision core in `../cyrene.py`
(LCG case generation, allow/block/correct decision, FNV-1a digest).
`cargo test` 6/6 (incl. 25,000-case deterministic soak); `cargo run --release`
prints `results.json`: 2,500 cases, seed 424242, digest `467e1a35`,
counts [667,494,1339] — identical to Python, 0 mismatches.
No deliberate divergences. No `target/` shipped.
