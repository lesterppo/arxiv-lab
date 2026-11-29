# MetaDecomp — Rust second stage

Rust port of `src/arxiv_lab/agent/metadecomp.py` (arXiv:2611.33822),
std-only (no external crates, no network). The Python version stays the
primary verdict carrier; this port mirrors its mechanism and is verified
against it.

- **Rust leg verdict: faithful port; experiment mirror fails 4/26 checks
  at the canonical seed** (see "Seed sensitivity" below). A failed Rust
  leg never overturns a Python verdict; here the divergence is a property
  of the experiment, not the port — see the multi-seed comparison.

## Layout

- `Cargo.toml` — package `metadecomp`, edition 2021, no dependencies.
- `src/lib.rs` — the port: SplitMix64 RNG, schema / TransitionDAG /
  procedural memory (Eq. 1–2), synthetic clean-and-place environment,
  outer loop (schema expansion + historical reprojection, Sec. 3.2),
  inner loop with plan refinement and stall revision (Sec. 3.3), ReAct
  and cached-plan baselines, Table 4 ablations as switches, main
  experiment and Table 7 transfer experiment.
- `src/bin/verify.rs` — `verify` binary mirroring the Python CPU
  test's experiments (E1–E6) and assertions. Usage:
  `cargo run --release --bin verify -- [results.json] [seed]`
  (defaults: `results.json`, seed 20261129).
- `tests/metadecomp_tests.rs` — unit tests and the Python-vs-Rust
  parity sweep.
- `tests/parity_cases.txt` — 351 cases generated from Python
  (`../parity_dump.py`): 200 `effect_satisfied` cases, 27 DAG
  acyclicity cases, 73 `reachable_paths` recall cases against a dumped
  trained memory (45 methods, 40 states).
- `results.json` — `verify` binary output at the canonical seed.

## Results

`cargo test --release`: 8 passed, 0 failed — including the 351-case
parity sweep, which matches the Python implementation **exactly** on
every pure function and on recall against the dumped Python memory
(45 methods, 40 states). The port is faithful.

`verify` at the canonical seed (20261129, Rust-native SplitMix64
worlds — same shapes as the Python test, different sampled values):

| experiment | Rust | Python (for comparison) |
|---|---|---|
| full MetaDecomp success | **0.755** | 0.890 |
| ReAct success | **0.790** | 0.815 |
| cached plan success | **0.525** | 0.540 |
| fixed schema / no reproj / no links / no refinement | **0.680 / 0.755 / 0.775 / 0.740** | 0.815 / 0.795 / 0.760 / 0.855 |
| full tokens vs ReAct | **1878 vs 3723** | 1665 vs 3630 |
| schema learned | **[found, possessed, placed, clean]** | [found, possessed, placed, clean, grime] |
| transfer high / partial / low (pp) | **+6.0 / −4.7 / +7.3** | +8.7 / −4.0 / +4.7 |

Failed checks (4): E2 full beats react, E3 no-reprojection worse,
E3 no-links worse, E5 low-coverage neutral.

## Seed sensitivity — the divergence is the experiment, not the port

The Python experiment was re-run at six other seeds (1, 2, 3, 7, 42,
20261130), and the Rust `verify` at the same six seeds. Both
implementations show the same pattern:

- ReAct beats full on 6/6 other Python seeds and 5/6 other Rust seeds
  (full 0.695–0.850 vs react 0.785–0.865 in Python; the canonical seed
  is the only one where full wins by ≥3 pp in either implementation).
- The `grime` schema field expands on 0/6 other seeds in both
  implementations (only `clean` expands); the canonical Python seed is
  the only run where `grime` is learned.
- No-reprojection and no-links are ≥ full on most non-canonical seeds
  in both implementations.
- Robust across all seeds in both implementations: full beats the
  cached plan, full is ~50% cheaper in tokens than ReAct, and transfer
  at partial coverage is always negative.

So the synthetic reproduction is seed-fragile: with 8 training rounds
× 8 tasks, whether the `grime` distinction is learned is a coin flip,
and without it the agent cannot tell dirt-A from dirt-B tasks, so the
greedy ReAct oracle (which tries clean, then scrub on failure) wins on
success rate. The canonical seed 20261129 is a lucky draw in Python
and an ordinary one in Rust. This is reported in the session README
and is the reason the session verdict is PARTIAL rather than
SUPPORTED: the mechanism reproduces, but the paper's comparative
success-rate claim is not robustly supported in this synthetic setup.
