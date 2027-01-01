# Rust Second Stage — `memory_instability` (arXiv:2612.49782)

Zero-dependency Rust port of the repeat-controlled decision instability estimators (Eq. 1–4), Edwards-corrected McNemar statistic, and exact category-adjusted hypergeometric convolution (Eq. 5–7) from Ray & Park (arXiv:2612.49782v1).

## Running
```bash
cargo test
cargo run --quiet
```

- Unit tests + exact Table 4 & Table C.3 verification
- Independent-seed soak test: `25,000` randomized cases
- Cross-language Python-vs-Rust parity: `2,500` SplitMix64-generated cases summarized via compact 64-bit FNV-1a digest (no exported parity JSON).
