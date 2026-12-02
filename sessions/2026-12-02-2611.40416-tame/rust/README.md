# tame-rs

Rust port of the TAME acceptance model from `lesterppo/arxiv-lab`
(arXiv:2611.40416), pure std, no external crates, no network, no
model calls.

## What is ported

| Python (`arxiv_lab/loops/tame.py`) | Rust (`tame_rs`) |
|---|---|
| `SplitMix64` | `SplitMix64` (identical u64 arithmetic) |
| `_propose` | `propose` (same draw order) |
| `run_loop` | `run_loop` (same draw order, same decisions) |
| `decide` (margin + anchor, inlined in Python) | `decide` (factored out for oracle tests) |
| `_loss_flags` | `loss_flags` |
| `run_experiment` | `run_experiment` (same seeds, same metrics) |
| `_fsum` / `_mean` | `fsum` / `mean` (plain left-to-right) |

## Build and test

```bash
cargo test --release --offline   # 10 unit tests + 6 deep tests
cargo build --release --offline
./target/release/tame verify   # live-test verification
```

The binary runs the full 30-run experiment in ~0.07 s (the Python
test takes ~16 s).

## CLI (agent-facing, JSON out)

```bash
# Live-test verification (mirrors the Python CPU test's experiments
# and assertions, including the exact headline-number ranges)
tame verify
# -> ALL CHECKS PASSED + RESULTS_JSON {...}

# Parity subcommands (machine-readable output for tests/parity_sweep.py)
tame parity rng <seed> <n>
tame parity propose <seed>
tame parity loop <seed> <rule> <margin 0|1> <n_held>
tame parity experiment <seed0> <n_seeds> <n_held>
```

## Parity

`tests/parity_sweep.py` compares Python vs Rust with 0 mismatches
required: RNG streams (3 seeds x 1000 draws, exact u64), proposer
outputs (100 seeds), single loops (160 cases: all rules x margin
on/off x n_held 8/32, every deployed state's floats), and full
experiments (30 runs + 15 runs at a second seed). Result: **0
mismatches** (see the sweep output in `RUN_LOG.md`).

Exactness rests on the shared float discipline documented in the
Python module: SplitMix64 with identical u64 arithmetic,
Irwin-Hall-12 normals (addition only, no libm transcendentals), and
plain left-to-right float sums (CPython 3.12+ `sum()` compensates
and can differ by 1 ulp).

## Deliberate divergences from Python

None in the mechanism. The only differences are representational:
results are plain structs (no dicts), the CLI prints JSON by hand
(no `serde`), and the acceptance decision is factored into a `decide`
function (same logic, called from `run_loop`) so the deep tests can
check it against an independent oracle. The `parity experiment`
subcommand takes seed offsets relative to `CANONICAL_SEED`, matching
how Python's `run_experiment` offsets its `seeds` argument.

## Soak

`soak_results.json` is a 300-seed experiment (10x the Python test's
scale) via `tame parity experiment 20261202 300 32`: no-anchor loss
141/300 (47%), incumbent 79/300 (26%), start 19/300 (6.3%), record
1/300 (0.3%); start/record guaranteed-bound losses 0/300; gains stay
positive everywhere. The headline pattern holds at 10x scale; the
strict-threshold start rate (6.3%) is the honest limit noted in the
session README -- the paper's 0/30 is a small-sample figure, and the
theorem's actual statement (tolerance + estimation error) holds
exactly.
