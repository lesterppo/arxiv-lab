# Rust second stage — AGER / AskCert (arXiv:2612.07766)

Std-only Rust port of `src/arxiv_lab/agent/askcert.py`: formula AST,
ROBDD compile/restrict/residual-vars, Dec/Rel, AskCert with
greedy-deletion subset-minimal certificate, Ground/Revise/Commit with
quotation substring check + provenance + targeted default, and the
Algorithm 1 pipeline (`run_ager` taking extractor/verifier/resolver
closures). The Python version stays the primary verdict carrier; this
leg only checks that the mechanism ports faithfully.

## Layout

- `Cargo.toml` — package `askcert-rs`, lib `askcert_rs`, bin `askcert`; no dependencies (offline build)
- `src/lib.rs` — mechanism + SplitMix64 RNG + formula generators + enumeration oracle
- `src/bin/askcert.rs` — `verify` binary mirroring the Python experiments
- `tests/unit.rs` — 8 unit tests, one per mechanism (Dec/Rel/certificate, irrelevant atoms, Ground, Revise, Commit, pipeline flip, pipeline resolve-with-defaults, formula parser)
- `tests/deep.rs` — 4 deep tests (below)
- `parity_cases.txt` — 600 Python-generated pipeline cases with expected decision/certificate/K/provenance/revisited
- `results.json` — measured numbers from the runs below
- `target/` exists locally after building and is **excluded** from upload (no binaries committed)

## Run

```bash
cargo test --release
cargo run --release -- verify parity_cases.txt
```

## Results (2026-12-07, release build)

- Unit tests: 8/8 pass. Deep tests: 4/4 pass.
- `verify` exactness sweep: 3000 random formulas (8–12 atoms; tree/DNF/CNF/nested/threshold) vs brute-force enumeration oracle — decided 1205, unknown 1795, **0 mismatches** on Dec, Rel, certificate sufficiency + subset-minimality, and final pipeline state.
- `verify` asymmetry checks: 8/8 pass.
- `verify` noisy-reader sim (6000 cases, same parameters as Python: drop 0.30, flip 0.12, quote-pass 0.90, 12-atom DNF cards, equal-error reinspection): none 75.30%, **AGER 81.48%** revisiting 2.42 atoms, exhaustive 82.12% revisiting 12.00, random-subset control 76.12% revisiting 2.42. AGER − exhaustive = −0.63pp, 79.8% fewer atoms revisited. All four pre-registered sim criteria (S1–S4) asserted in the binary and passing.
- Python-vs-Rust parity: 600/600 cases, **0 mismatches** (decision, certificate, final K, provenance, revisited list).

Deep tests (`tests/deep.rs`):

- `property_sweep_vs_oracle` — 2000 random formulas (8–12 atoms) vs enumeration oracle: Dec, Rel, certificate sufficiency/minimality.
- `random_pipeline_sequences_end_decided` — 800 pipelines with random quoted/unquoted verifier+resolver returns: final state always decided with oracle-valid certificate (Prop. 2).
- `soak_20_atoms_bdd_checked` — 2000 cards at 20 atoms (beyond the Python exactness scale of 14): certificate sufficiency/minimality via Dec; assigning all Rel atoms always decides.
- `thread_identity` — identical AskCert signatures from 8 threads × 200 cases (mechanism is stateless per `RuleCard`).

## Deliberate divergences from Python

- **RNG**: SplitMix64 here vs `random.Random` in Python, so simulated
  cases differ and sim numbers differ slightly (AGER 81.48% here vs
  80.54% in Python); parameters, arms, and criteria are identical.
- **Oracle**: Rust enumerates assignments; Python uses truth-table big
  ints. Rust exactness is therefore capped at 12 atoms (Python 14);
  the 20-atom BDD-checked soak covers scale beyond both.
- **No stage trace**: Python `AgerResult.stages` has no Rust
  counterpart; decision/certificate/K/provenance/revisited are
  identical (parity-verified).
- **Caching**: both cache Dec per card; Python additionally caches
  BDD restrict results, Rust does not (no semantic difference).
- **AST representation**: Rust `Formula` enum vs Python tuples; the
  parity encoding (`and(var(a);not(var(b)))` etc.) is parsed by
  `parse_formula` in Rust and emitted by `encode_formula` in Python.
- Atom order is lexicographic in both (`a10` < `a2`), which fixes the
  ROBDD variable order and the greedy-deletion order identically —
  this is load-bearing for parity, since certificates are not unique.
