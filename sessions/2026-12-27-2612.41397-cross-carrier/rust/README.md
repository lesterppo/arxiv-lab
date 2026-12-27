# cross-carrier (Rust second stage)

Zero-dependency Rust port of the deterministic CPU core of CrossCraft (`arXiv:2612.41397`).

## Run

```bash
cargo test
cargo run
```

- Independent-seed soak: seed `974139726`, `25,000` cases, `0` violations
- Python↔Rust parity: seed `20261227`, `2,000` cases, FNV-1a 64-bit digest `ea6c7fb987da54bb`
