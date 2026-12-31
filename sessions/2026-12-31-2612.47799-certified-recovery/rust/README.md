# Rust leg — 2612.47799 certified recovery

Zero-dependency Rust port of the session Python mechanism (fixed
write-plan validity depends on belief set B solely through (L(B), H(B))).
Run in the Antigravity VM (cargo/rustc 1.100.0); no local cargo on the
driver machine.

- `cargo test --release`: 8/8 passed.
- `cargo run --release` (verify binary, writes `results.json`):
  exhaustive n≤3 all belief sets × all plans len≤3 = 5,224,620 pairs,
  0 mismatches vs direct simulation; 30,000-case randomized soak
  (n=5..12) 0 mismatches; Python parity 2,500 shared-LCG cases,
  FNV-1a digest `70e2115f588ce7dc` identical to Python, 0 mismatches.
- Known divergence from Python: none in mechanism semantics. One bug
  found and fixed during the parity leg: FNV-1a prime literal initially
  typed with an extra zero digit; digest mismatch caught it, fix
  verified by sha256-identical source across VM/local and matching
  digest. Empty belief set panics (Python raises ValueError) — same
  contract, different error channel.
- `results.json` fetched from the VM sha256-verified. No `target/`.
