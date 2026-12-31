# SAGA Rust Second Stage (`arXiv:2612.47508`)

Zero-dependency Rust port of Algorithm 1 (SAGA) from `arXiv:2612.47508v1`.

## Commands

```bash
cargo test
cargo run --release
```

`cargo run --release` executes a 25,000-case independent-seed soak sweep (`0x20261231CAFEBABE`) checking invariants and perfect-attacker safety. Passing `--parity-stdin` reads deterministic Python-generated instances from stdin and prints a compact FNV-1a 64-bit digest.
