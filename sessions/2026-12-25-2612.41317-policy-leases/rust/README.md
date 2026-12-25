# Rust parity leg — budgeted policy leases (arXiv:2612.41317)

Zero-dependency crate porting the Python mechanism's exact brute-force
solver, symmetric-coverage certification, enforced-update blocking and
false-authorization counting. Encoding per module: 0 = no lease,
1 = lease-to-0, 2 = lease-to-1. Canonical tie-break identical to Python
(max value, min cost, lexicographically smallest encoding); integer
arithmetic only, no divergences.

- `cargo test --release`: 9/9 unit tests (VM and local).
- `lease-parity <parity_cases.json>`: prints per-case
  {value, encoding, cert_allow, cert_deny, blocked, false_auth}.
  Parity sweep: 2,400 shared deterministic cases, 0 mismatches vs Python
  (experiment.py leg C6, run in the Antigravity VM and re-run locally with
  byte-identical results.json).
