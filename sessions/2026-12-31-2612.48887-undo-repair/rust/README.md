# Rust leg — undo repair (arXiv 2612.48887)

Zero-dependency crate mirroring `../undo_repair.py` and the
`../experiment.py` history generation exactly (same LCG, same RNG
consumption order, same candidate template order, same sign-off
example menu/tie-breaking). No deliberate divergences.

Run (cargo found at `~/.cargo/bin`, off PATH on this VM; target dir
kept outside the session so no `target/` is banked):

```bash
export PATH="$HOME/.cargo/bin:$PATH"
CARGO_TARGET_DIR=/tmp/undo-repair-target cargo test --release
CARGO_TARGET_DIR=/tmp/undo-repair-target cargo run --release
```

Measured 2026-12-31: cargo tests 5/5 passed (incl. 20,000-history
soak in `tests/parity.rs`); verify binary counts identical to Python
(final exact=5150 wrong=0 defer=14850; intermediate 4350/0/15650;
unique 966/0/19034); parity digest over first 2,000 cases
FNV-1a64 `8a5e63717b25b8b8`, matching Python `results.json`
(0 mismatches by digest over final/intermediate/unique/truth
encodings per case). See `results.json`.
