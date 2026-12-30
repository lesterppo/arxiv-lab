# MnemBound Rust Second Stage (`arXiv:2612.46914`)

Zero-dependency Rust port of the boundary-integrity predicates (`Inv_B`, `Inv_E`),
`FragmentOnly`, `BcesvExact` / `BcesvNoisy` (Algorithm 1), and `BcesvReconstruct`
cohesion clustering.

## Run

```bash
cargo test
cargo run --release
```

- Soak sweep: 25,000 independent-seed Theorem 1 & Algorithm 1 invariant trials (0 violations).
- Parity suite: 2,500 SplitMix64 seed-generated cases checked against Python via FNV-1a 64-bit digest.
