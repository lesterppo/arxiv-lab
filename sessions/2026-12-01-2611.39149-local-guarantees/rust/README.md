# shared-resource-rs

Rust port of the shared-resource orchestrator from
`lesterppo/arxiv-lab` (arXiv:2611.39149), pure std, no external
crates, no network, no model calls.

## What is ported

| Python (`arxiv_lab/harness/shared_resource.py`) | Rust (`shared_resource_rs`) |
|---|---|
| `SplitMix64` | `SplitMix64` (identical u64 arithmetic) |
| `generate_request`, `Request` | same types, same draw order |
| `estimate_cost`, `sample_estimates` | same (Irwin-Hall-12 normals) |
| `_item_stats`, `_mean_sd` | `item_stats`, `mean_sd` |
| `greedy_plan` | same (ratio desc, index tiebreak) |
| `sequential_compose` | same (fair-share-of-remainder allotment) |
| `slack_gate` | same (margin on the joint total) |
| `joint_solve`, `always_joint` | same (3 / 6 component calls) |
| `certify`, `resimulate` | same (fresh scenarios, Z_CERT = 2.5) |
| `trim_plan` | same (drop lowest utility/mean-cost first) |
| `orchestrate` | same (gate + joint-if-at-risk + cert + trim) |
| `exhaustive_optimum` | same DP knapsack on true costs |
| `run_experiment` | same (same draw order, same metrics) |

## Build and test

```bash
cargo test --release --offline   # 10 unit tests + 6 deep tests
cargo build --release --offline
./target/release/shared-resource verify   # live-test verification
```

The binary runs the full 300-request experiment in ~0.3 s (the
Python test takes ~10 s).

## CLI (agent-facing, JSON out)

```bash
# Live-test verification (mirrors the Python CPU test's experiments
# and assertions, including the exact headline-number ranges)
shared-resource verify
# -> ALL CHECKS PASSED + RESULTS_JSON {...}

# Parity subcommands (machine-readable output for tests/parity_sweep.py)
shared-resource parity rng <seed> <n>
shared-resource parity request <seed>
shared-resource parity experiment <seed> <n>
shared-resource parity case <seed>
```

## Parity (verified live, 2026-12-01)

`python3 tests/parity_sweep.py` — **0 mismatches**:

- SplitMix64 streams: 3 seeds x 1,000 draws, exact u64 equality.
- Request generation: 3 seeds, exact budget + items.
- One-request mechanism outputs (`parity case`, seeds 1..100):
  plans, calls, gate decisions, certification, re-simulation,
  exhaustive optima — all exact; the three gate floats
  (slack/sd/se) agree to <1e-12 (bit-identical in practice).
- Full experiments: seed 20261201 x 300 requests and seed 777 x 150
  requests — all 22 metrics, ints exact, floats <1e-12.

Soak: `cargo test --release --offline --test deep soak_5000_requests`
runs 5,000 requests (a scale the Python test does not reach) and
writes `soak_results.json`: overrun 0.169, resim-fail 0.173,
orchestrator resim 0.000, recovery 0.9994, gap 0.0419, call ratio
0.588 — every headline range holds.

## Deliberate divergences from Python

None in behaviour: the port is exact (see the parity sweep). The
following are implementation-level notes, not behavioural differences:

- **Float sums are plain left-to-right folds on both sides.** The
  Python module uses a `_fsum` helper because CPython 3.12+
  built-in `sum()` uses Neumaier compensated summation for floats
  and can differ by 1 ulp from a naive fold — 1 ulp was enough to
  flip a borderline greedy decision (found 2026-12-01 on seed 49:
  the always-joint plan differed on one request before the fix).
  Rust's `Iterator::sum` is a naive fold, so Python was changed to
  match Rust, not the other way round.
- **Rounding is round-half-up** (`(x + 0.5) as i64` / `int(x + 0.5)`)
  in both ports, because Python's `round()` is banker's rounding
  and Rust's `f64::round` is half-away-from-zero.
- **Normals use Irwin-Hall-12** (sum of 12 uniforms minus 6) in
  both ports, so no log/cos/sin is ever called: those libm results
  need not match bit for bit across languages, while +, -, *, /
  and sqrt are correctly rounded in both.
- **Sorts use an explicit index tiebreak** (ratio desc, index asc),
  matching Python's `sorted(key=(-ratio, index))`.
- **DP and trim minima use first-win tie-breaking**: the DP keeps
  the first plan on a utility tie (strict `>` on update, first
  maximum on the final scan), matching Python's `max`; trim drops
  the first minimum on a ratio tie, matching Python's `min`. (Rust's
  `Iterator::max_by`/`min_by` return the *last* extremum, so both
  are hand-rolled loops here.)
- **`exhaustive_optimum` skips items costing more than the budget**,
  matching Python's empty `range(budget - cost, -1, -1)`; without
  the skip, `budget - cost` underflows as `usize` (caught by the
  brute-force deep test, 2026-12-01).
- Output formatting only: `verify` prints metrics as a hand-built
  JSON object (floats with 17 significant digits); the Python test
  prints plain text plus `results.json`.
