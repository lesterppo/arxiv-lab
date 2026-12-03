# copula-rs

Rust port of the Copula sharing mechanism from `lesterppo/arxiv-lab`
(arXiv:2612.00629), pure std, no external crates, no network, no
model calls.

## What is ported

| Python (`arxiv_lab/harness/copula.py`) | Rust (`copula_rs`) |
|---|---|
| `SplitMix64` | `SplitMix64` (identical u64 arithmetic) |
| `_fresh` (node draw) | `fresh` (same draw order) |
| `run_dag` | `run_dag` (same policies, keys, costs) |
| `run_ab_pair` | `run_ab_pair` (same seeds) |
| `run_replicate_set` | `run_replicate_set` (same seeds) |
| `experiment_distribution/ab/replicates/savings/nonmodel` | same names, same seeds |
| `analytic_ab_var_ratio`, `analytic_replicate_ratio` | same |
| `ks_statistic` | `ks_statistic` (same counts) |
| `_fsum` / `_mean` / `_var` | `fsum` / `mean` / `var` (plain left-to-right) |

## Build and test

```bash
cargo test --release --offline   # 15 unit tests + 6 deep tests
cargo build --release --offline
./target/release/copula verify   # live-test verification
./target/release/copula soak     # 200k A/B pairs + 100k replicate sets
```

The binary runs the full 5000-run experiment in ~0.1 s (the Python
test takes ~10 s).

## CLI (agent-facing, JSON out)

```bash
# Live-test verification (mirrors the Python CPU test's experiments
# and assertions, including the exact headline-number ranges)
copula verify
# -> ALL CHECKS PASSED + RESULTS_JSON {...}

# Soak at a scale the Python test does not reach
copula soak
# -> SOAK_JSON {"ab_200k": {...}, "replicates_100k": {...}}

# Parity subcommands (machine-readable output for tests/parity_sweep.py)
copula parity rng <seed> <n>
copula parity run <seed> <policy> [dag] [plan idx...]
copula parity ab <seed> <policy>
copula parity replicates <seed> <policy> <n_rep>
copula parity experiment <dist|ab|replicates|savings|nonmodel> <seed0> <n>
```

## Parity

`tests/parity_sweep.py` compares Python vs Rust with 0 mismatches
required (exact equality on ints, bools, and floats): RNG streams
(3 seeds x 1000 draws, exact u64/uniform/normal), single runs (4
policies x 4 DAGs x 10 seeds x 2 plans: values, call values, output,
costs, executed flags, hits), A/B pairs (200 seeds x shared /
independent), replicate sets (50 sets x 4 policies x 8 replicates),
and full experiments (dist/ab/replicates at n=200, savings,
nonmodel). Result: **0 mismatches** (see the sweep output in
`RUN_LOG.md`).

Exactness rests on the shared float discipline documented in the
Python module: SplitMix64 with identical u64 arithmetic,
Irwin-Hall-12 normals (addition only, no libm transcendentals),
plain left-to-right float sums (CPython 3.12+ `sum()` compensates
and differs by 1 ulp), and cache keys built from exact float bits
(`f64::to_bits`; Python uses `struct.pack(">d", v)`).

## Deliberate divergences from Python

None in the mechanism. The only differences are representational:
results are plain structs (no dicts), the CLI prints JSON by hand
(no `serde`), and invalid inputs panic in Rust where Python raises
`ValueError` (unknown policy/purpose, node executed before its
dependency, DAG with a forward dependency). The seeding rule from
the Python module docstring is implemented identically: run seeds
are offset by 1000003 from the store seed and spaced by 7919 per
replicate in `run_replicate_set`.

## Soak

`soak_results.json` is a 200,000-pair A/B experiment and a
100,000-set replicate experiment (40x / 20x the Python test's
scale) via `copula soak`: A/B Var(D) ratio 0.5741 (analytic
0.5714), matched-precision cost 0.3588; replicate-mean ratios
numbered 6.99 (analytic 7.0), shared 8.01 (analytic 8.0),
replicate 1.00. The headline pattern holds at soak scale, and the
measured ratios converge onto the analytic values -- the soak is
what caught a seeding artifact in the first build (see
`RUN_LOG.md`: a run seeded like its store re-drew the store's
first sample, and consecutive replicates seeded as set+r made
neighbouring sets share 7 of 8 replicate seeds).
