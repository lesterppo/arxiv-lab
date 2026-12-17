# Rust second stage — stale-authority tool approval (arXiv:2612.25397)

Std-only Rust port of `arxiv_lab.harness.tool_approval` (Python verdict
carrier: SUPPORTED, see `../README.md`). The Rust leg never replaces the
Python verdict.

## What is ported

JSON-Schema-subset validator, widening-witness search (single-deviation
candidates from a new-valid baseline, each verified against both
schemas), and the three approval policies (name-keyed, hash-bound,
widening-aware).

## Deliberate divergences from Python

- Fingerprint is FNV-1a over a canonical string, not SHA-256 over
  canonical JSON. Policy decisions identical; hash values differ.
- Schema `items` (array element spec) is not modelled; array values
  only type-check. Python parity cases use no `items` specs.
- `Value::Int(i64)` vs `Value::Num(f64)` mirrors Python int vs float
  type checks (needed for integer→number widening witnesses; first
  parity run had 5 mismatches without it, 0 after).

## Live extensive test (all run 2026-12-17)

- `cargo test --release`: 4 unit tests pass (validator, witness
  soundness, policies, fingerprint).
- `cargo run --release --bin verify`:
  - Python parity: 400 generated cases (`parity_cases.txt`, from
    `../gen_parity.py`), decisions for all three policies + witness
    existence: **0 mismatches**.
  - Random-evolution soak: 4000 cases with oracle enumeration
    (multi-property combos, broader than the witness search):
    widening cases 1030, name-keyed stale-allow 1.0000,
    widening-aware stale-allow 0.0000, widening-aware ask on
    non-widening 0.0000, hash ask on non-widening 0.4873,
    widening-aware ask on description-only 1.0000.
  - Every witness found is asserted sound (new accepts, old rejects).
- Results in `results.json`. No `target/` or binaries uploaded.
