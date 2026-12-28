# Rust port — arXiv:2612.40743 (Lane A second stage)

Zero-dependency crate porting the meet algebra, meet-capsule construction,
independent claimed-capsule checker, and the deterministic parity-case
generator from `../auth_context.py`. No `target/` committed; build with
`CARGO_TARGET_DIR=/tmp/... cargo test --release`.

- cargo tests: 4/4 (meet algebra, capsule+checker mutants, 10,000-case
  non-amplification sweep, parity samples for seeds 0/1/2499).
- Parity: `cargo run --release` prints the 2,500 parity lines joined by
  `\n` (no trailing newline); byte-identical to the Python output
  (diff clean, 0 mismatches), sha256
  `98dc7360be213acebedc29a05bf691220ca10e266d347d50203580e41050b1a3`,
  matching `results.json` c6_parity.digest in the session root.
- Divergences from Python: none in the ported core. The request gate,
  outbox, response/effect certificates and migration live only in Python;
  the Rust leg covers the meet/checker core the parity spec exercises.
