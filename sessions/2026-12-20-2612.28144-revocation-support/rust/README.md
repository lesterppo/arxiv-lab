# Rust second stage — revocation support sets (arXiv:2612.28144)

Port of `src/arxiv_lab/memory/revocation.py` (three stores +
`revocation_errors`), std-only, no divergences from Python.

Live extensive test (2026-12-20):
- `cargo test --release`: 5 passed (writer-only errs both ways,
  support-set exact, fused leaks only, 500-scenario sweep,
  thread identity across 8 threads).
- `verify 2000`: aggregate counts identical to Python `parity.py 2000`
  (8,002 revocation trials; writer-only [12699, 59854, 22630, 256231],
  support-set [0, 0, ...], fused [20665, 0, ...]) — parity exact,
  0 mismatches. Same LCG scenario stream in both implementations.
- `verify 50000` soak: 200,012 trials, support-set errors 0,
  writer-only over-retention 318,342 / over-redaction 1,502,446,
  fused over-retention 514,956 / over-redaction 0. 7.6 s.
