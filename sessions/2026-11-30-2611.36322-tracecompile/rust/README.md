# tracecompile — Rust second stage (arXiv 2611.36322)

Rust port of the trace-compile mechanism: compile successful agent
traces into typed workflows (`EXECUTE` / `DECIDE` / `GENERATE`) and run
them with an engine that calls the model only for `DECIDE` / `GENERATE`
nodes. The Python implementation (`src/arxiv_lab/agent/tracecompile.py`)
is the primary verdict carrier; this crate mirrors it.

## Layout

- `Cargo.toml` — no external dependencies (stdlib only; builds offline).
- `src/lib.rs` — the port: time helpers, `World`, traces, `infer_binding`,
  `compile_traces`, `Engine`, cost accounting, plus unit tests
  (`cargo test`).
- `src/main.rs` — two binaries in one:
  - `verify` — mirrors the Python CPU test experiment for experiment
    (E0–E8), plus a 10,000-run soak (beyond Python's 1,000) and an
    8-thread identity check (the mechanism is stateless). Writes
    `results.json`.
  - `parity <case-file>` — prints one canonical signature line per
    parity case; the Python side (`../parity_sweep.py`) prints the same
    signatures and requires 0 mismatches.
- `../parity_sweep.py` — generates 150 seeded random cases, computes the
  Python signatures, runs this binary, compares.
- `results.json` — the last `verify` run.
- `parity_cases.txt` — the last generated parity case file.

## Run

```bash
cargo test --offline            # unit tests (6)
cargo run --offline --release -- verify
python3 ../parity_sweep.py     # 150 cases, requires 0 mismatches
```

## Results (2026-11-30)

- `cargo test`: 6/6 unit tests pass.
- `verify`: **28/28 checks pass** (27 mirroring the Python CPU test +
  thread-identity). Soak: 1,000 runs in 0.020 s, 10,000 in 0.198 s.
- Parity sweep: **0 mismatches / 150 random cases** (50 per family),
  covering all three node kinds, all binding forms, and all decide
  modes (first / middle / last / nearest-to-preference).

## Deliberate divergences from Python

1. Values are the `Value` enum and bindings the `Binding` enum (no
   dynamic typing); canonical renderings (`canon()`) are defined to
   match the Python parity driver's rendering exactly.
2. `Engine::run` stops at the first failing node (Python appends the
   failure and reports `ok=false` at the end). The returned `ok` and
   `model_calls` are identical either way; the step log of a failed
   run is a prefix of Python's.
3. The Rust `verify` oracle builds traces on the same fixed base world
   as the Python CPU test, so the compiled workflows agree — including
   `list_events` as the first node (the *live* NIM agent skipped
   discovery in most traces; that is a property of the live traces,
   not of the port, and is recorded in the session README).
4. No model calls, no network, no GPU: model-backed parts are out of
   scope by the standing rule. `decide`/`generate` are injected stubs
   in both the Rust and the Python tests.
