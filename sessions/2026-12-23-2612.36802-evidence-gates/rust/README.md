# Rust Port — Three-Layer Evidence Gates (`arXiv:2612.36802`)

Zero-dependency Rust port of `src/arxiv_lab/agent/evidence_gates.py` (core Layer 1–3 deterministic predicates, Eq. 1–4, Observation 1, Proposition 1, Algorithm 2 sequential action gates, and Algorithm 3 blind-reference grading).

## Verification Results

- **Toolchain:** `rustc 1.100.1` / `cargo 1.100.1` (zero external crates).
- **`cargo test`:** `5 passed; 0 failed` (`tests/integration.rs`).
- **Independent-seed verify soak (`seed=90902612`, `n=20,000`):**
  - `floor` (Eq. 4 soundness): `0` violations
  - `obs1` (Observation 1 suppression): `0` violations
  - `prop1_i` (fixed-look nesting): `0` violations
  - `prop1_ii` (rejection-only boundary at $\tau = \varepsilon$): `0` violations
  - `prop1_iii` witnesses: `early_tau_gt_eps=true`, `abstain_tau_lt_eps=true`
- **Python-vs-Rust parity sweep (`seed=20261223`, `n=2,000`, shared SplitMix64 PRNG):**
  - FNV-1a digest: `1853316c5587cbe2` (exact match with Python)
  - Counts: `pass_floor=204`, `suppressed=726`, `added_reject=696` (0 mismatches)

## Known Divergences from Python

- The Rust crate omits `AuditHarness` SHA-256 hashing and the stdlib incomplete-beta `student_t_ppf` solver to keep `Cargo.toml` strictly zero-dependency and minimal; it uses the published multipliers for `U3R`/`P3R`/`LD_OBF`/`LD_POCOCK` and verifies all Layer 1–3 decision boundaries, sequential stopping rules, and grading logic identically.
