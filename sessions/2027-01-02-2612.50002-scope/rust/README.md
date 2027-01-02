# SCOPE — Rust second stage (arXiv:2612.50002)

Zero-dependency Rust port of the session's `scope.py` mechanism:
executable binary predicates over a hypothesis space, consistent-answer
set filtered by truthful replies, split-balance query selector
(maximize min(#true, #false), ties to lowest predicate id), stopping
exactly at a singleton consistent set.

## Run

```bash
cargo test --release          # 13 integration tests
cargo run --release > results.json   # regenerate results.json
```

## Parity with Python

- 2,000 seed-generated cases (symbolic-selector episodes,
  random-selector episodes, truthful evidence sequences; identical
  splitmix64 PRNG, predicate-pool order, and canonical line format):
  FNV-1a 64-bit digest `55e97c83c4b4bc76` in both Python
  (`../results.json`) and Rust (`results.json`) — 0 mismatches.
- Invariant sweep mirrored exactly (same seed/generation order):
  10,000 cases, 80,000 steps, 0 violations, 0 stop mismatches,
  0 selector violations, 4,688 cases ending singleton — identical
  counts in both languages.
- Exhaustive: symbolic selector solves all 256 codes, mean/max
  8/8 queries.

## Deliberate divergences from Python

- The noisy-stopping baseline is a Python-only simulation and is not
  ported; the Rust leg covers the solver mechanism itself (selector,
  consistent set, solver stopping, edge cases).
- Consistent set is a `Vec<usize>` of indices here vs a Python-int
  bitmask in `scope.py`; semantics identical, as the parity digest and
  sweep counts show.
- No other divergences known.
