# Rust second stage — defeasible-responsibility (`arXiv:2612.37674v1`)

Zero-dependency exact-rational (`Rat { num: i128, den: i128 }`) Rust port of the
Python module `src/arxiv_lab/agent/defeasible_responsibility.py`.

## Build & Run

```bash
cargo test
cargo run --release -- verify 25000
cargo run --release -- parity 2500
```

## Scope & Known Divergences

- Ports the exact-rational Shapley contribution, expected risk under reference
  model, scenario construction (including trust-failure fallback), adverse
  inference, Proposition 8 critical thresholds `(theta*, epsilon*)`, and the
  horizon-2 Proposition 5 decomposition soak.
- Parity sweep uses a shared `SplitMix64` PRNG (`seed = 0x123456789abcdef0`)
  and 64-bit `FNV-1a` digest over 2,500 generated horizon-1 adjudication cases
  (no large parity JSON exported).
- No deliberate numerical divergence: both Python (`fractions.Fraction`) and
  Rust (`Rat` with reduced `i128` numerator/denominator) compute exact
  rationals.
