# HoneyAgent Rust second stage (arXiv:2612.36015)

Zero-dependency Rust (`edition = "2021"`, `std` only) port of `src/arxiv_lab/agent/honeyagent.py`.

## Files

- `Cargo.toml`, `Cargo.lock` — zero external dependencies.
- `src/lib.rs` — `Condition`, `MonitorMode`, `HoneyAgentMonitor`, `classify_trace`, `is_decoy_evaded_by_name`, `wilson_interval`, `SplitMix64`, `fnv1a_64`.
- `src/main.rs` — `verify` (Table 2 anchors + evasion filter + 50,000-case soak sweep with independent seed `99887766`) and `parity [N]` (2,000 deterministic cases from seed `424242` with FNV-1a 64-bit digest).
- `tests/honeyagent_tests.rs` — 5 unit tests mirroring Python coverage.
- `parity.py` — compares Python vs. Rust line-by-line on 2,000 seed-generated cases (no exported parity JSON).
- `results.json` — recorded measured outputs from this VM.

## Measured results (`rustc 1.100.1`)

| Check | Seed / Scale | Result |
|---|---|---|
| `cargo test` | 5 integration tests | 5 passed, 0 failed |
| `verify` soak sweep | seed `99887766`, 50,000 cases | 0 violations (31,914 hijacked, 20,887 detected, 3,501 absorbed, 30,336 block lockouts) |
| Python-vs-Rust parity | seed `424242`, 2,000 cases | FNV-1a digest `e2ce634a340394fd`, exact match, 0 mismatches |

## Known divergences from Python

- `ToolCall` in Rust uses typed fields (`recipients_or_body`, `file_id`, `attachments`) instead of arbitrary nested Python `Mapping[str, Any]` dictionaries; the parity harness tests identical structured calls over the shared `SplitMix64` PRNG.
- `SessionCanaries` secrets are passed explicitly in Rust rather than drawn from Python's `random.Random` Mersenne Twister.
- All classification logic, monitor/block lockout semantics, Figure 2 timing rules, attachment re-score extension, evasion substring matching, and Wilson 95% score intervals match Python identically.
