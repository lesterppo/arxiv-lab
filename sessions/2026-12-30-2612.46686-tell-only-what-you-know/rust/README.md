# Rust leg — arXiv:2612.46686 (Lane A)

Zero-dependency port of `../interrupted_call_report.py`: identical
knowledge/report codes, LCG case generator, Table-1 principled reporter,
naive reporters, and S/W/○ classifier (`judge`).

```bash
cargo test            # 10/10 (tests/mechanism.rs, incl. 25k soak)
cargo run             # verify binary: sweep counts + parity digest
```

Measured 2026-12-30 (cargo/rustc 1.99.1, local Muse VM):

- `cargo test`: **10/10 passed**.
- Verify binary sweep (seed 20261230, n=12,000) counts identical to Python:
  principled 0 violations; drop 12000 (W 12000); generic_failure 11912
  (S 11700/W 212); assert_cancelled 11473 (S 11141/W 332);
  bare_interrupted 12000 (S 4112/W 6311/○ 1577); cautious_no_warn 9405
  (S 4112/W 5293).
- Soak (seed 987654321, n=25,000): principled violations 0.
- **Parity**: FNV-1a digest over 3,000 seed-generated cases (knowledge +
  all 6 reporters' reports + judge masks), seed 424242:
  Rust `6708025672117948192` = Python `6708025672117948192`, **0 mismatches**.

No deliberate divergences from Python. `target/` is not committed.
