# Rust Second Stage — counterfactual_audit (arXiv:2612.40487)

Zero-dependency Rust port of `../counterfactual_audit.py`.

## Run

```bash
cargo test
cargo run --release -- --parity   # 2,500-case Python-vs-Rust FNV-1a64 parity digest
cargo run --release -- --soak     # 25,000-case independent-seed invariant soak
```
