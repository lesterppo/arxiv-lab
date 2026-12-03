# Copula: Sound Sharing of Stochastic Nodes Across Runs of Agentic Systems (arXiv:2612.00629) — session record

**Article:** "Copula: Sound Sharing of Stochastic Nodes Across Runs
of Agentic Systems", https://arxiv.org/abs/2612.00629 (v1,
2026-12-02).

**Verdict: SUPPORTED** — the mechanism reproduces directionally at
bounded scale with stated limits (see "Honest limits"). All
experiments below were run live on CPU; nothing is a theater run.

## Why picked (AGENT 5, TUNE 1)

Rerun caching is directly reusable in the local agent harness: the
Hermes AgentRunner and the arxiv-lab daily runs re-execute the same
DAGs after edits, as replicates, and after crashes, and today they
either re-pay every stochastic node or share blindly. "Sharing never
changes the distribution one run sees, only the correlation between
runs -- so key sharing by purpose" is a drop-in cache policy for
that stack: share freely for single runs and A/B comparisons,
never for replicate means, and cache non-model nodes too. No
training track: the paper is a mechanism paper, tested here in the
VM's local agent stack. Repo fit: `arxiv-lab` mechanism library
(harness area); the graduated module is
`src/arxiv_lab/harness/copula.py`.

## What was built

- `src/arxiv_lab/harness/copula.py` (graduated) +
  `tests/test_harness_copula_cpu.py` (copy in this session): a
  deterministic DAG-run simulator with stochastic nodes (seeded
  RNG), a numbered-cache baseline (the k-th identical call reads
  the k-th stored sample, model calls only), and the Copula
  purpose-keyed sharing policy (single-run output / A-B
  comparison -> share; replicate-mean -> independent; non-model
  stochastic nodes also cached/shared). A cache key is (node
  index, version, the exact float bits of the node's dependency
  values), so a downstream node's key changes exactly when its
  inputs change and an edit bumps the version of the nodes it
  changes. The store's own RNG draws every stored sample. Stdlib
  only, no model calls, no network. Determinism flows through
  SplitMix64, implemented identically in the Rust port.
- `rust/` — Rust second stage (std only): full port + `verify`
  binary, unit + deep tests, parity sweep, soak. See `rust/README.md`.

## Results (measured vs paper)

Seed 20261203, 5000 runs / pairs / sets (Python CPU test, ~10 s;
Rust `verify` reproduces every number in ~0.1 s):

| metric | measured | paper |
|---|---|---|
| single-run output, shared vs independent: KS | 0.0088 | sharing never changes the distribution one run sees |
| single-run output: mean shared vs independent | 0.0299 vs 0.0104 | same distribution |
| single-run output: var ratio shared/independent | 0.995 | 1.0 |
| two runs sharing one store identical; 2nd run cost | yes; 0 tokens, 4 hits | sharing is a pure saving |
| A/B Var(difference) ratio, shared vs independent | 0.580 (analytic 0.571) | 0.51–0.59 of CPU/tokens |
| A/B mean difference, shared vs independent (true 0.5) | 0.492 vs 0.445 | effect preserved |
| A/B pairs needed at matched precision | 0.580x | 0.51–0.59 |
| A/B cost per pair, shared vs independent | 0.625x (5 vs 8 node executions) | — |
| A/B matched-precision cost ratio (total) | 0.363 | 0.51–0.59 |
| Var(mean of 8 replicates) ratio: numbered cache | 6.92 (analytic 7.0) | replicates re-read earlier samples |
| Var(mean of 8 replicates) ratio: Copula share | 8.03 (analytic 8.0) | sharing raises Var(mean) |
| Var(mean of 8 replicates) ratio: Copula replicate | 1.00 | independent draws |
| replicate sets all-identical: shared / replicate | 1.0 / 0.0 | — |
| pipeline edit: token ratio / speedup | 0.444 / 2.25x | 0.39–0.49 / 2.8x sooner |
| code-repair edit: token ratio / CPU ratio | 0.35 / 0.40 | 0.34 / 0.39 |
| non-model node: 2nd-run cost, numbered vs Copula | 1.0x vs 0.0x | numbered re-runs downstream; Copula shares |

Paper vs measured:

- **Sharing never changes the distribution one run sees.** The
  shared and independent output samples are indistinguishable
  (KS 0.0088 at n=5000, var ratio 0.995), while two runs sharing
  one store are bit-identical -- the marginal is unchanged and
  the correlation is total. That is exactly the paper's key
  observation, in both halves.
- **Sharing lowers the variance of the A/B difference.** Var(D)
  ratio 0.580, inside the paper's 0.51–0.59 band, and within
  noise of the analytic 4/7 = 0.571 (the edited node carries half
  the output variance; everything else cancels). The effect
  itself is preserved (mean difference 0.49 vs 0.45, true 0.5).
- **Sharing raises the variance of the replicate mean.** With
  R=8 replicates the ratio is 8.03 for full sharing and 6.92 for
  the numbered cache (analytic 7.0: model nodes shared, the
  non-model node fresh) against 1.00 for the Copula replicate
  purpose -- the numbered cache has the paper's flaw, and the
  purpose keying fixes it.
- **Savings land in the paper's bands.** The pipeline edit costs
  0.444 of a full rerun's tokens (paper 0.39–0.49); the
  code-repair edit costs 0.35 tokens / 0.40 CPU (paper 0.34 /
  0.39). The pipeline speedup is 2.25x against the paper's 2.8x
  (see limits).
- **The non-model node is the numbered cache's blind spot.** Under
  the numbered cache (model calls only) the second run re-draws
  the code-execution node, the downstream model call's request
  changes, and it re-executes at full cost (ratio 1.0). Under
  Copula the second run costs nothing (ratio 0.0).

## Honest limits

- **The total matched-precision A/B cost (0.363) beats the
  paper's 0.51–0.59 band.** The decomposition is honest: the
  variance ratio 0.580 sits inside the band, and a shared pair
  costs 0.625x an independent pair (base 4 executions + edit 1
  changed node, vs 4 + 4). The product is 0.363. The paper's
  real edits re-execute more of the graph than this synthetic
  single-node edit (their changed-node fraction is larger), so
  their total sits higher. The variance claim -- the paper's
  central quantitative result -- reproduces; the total-cost
  figure is a property of this world's edit size, not a refutation.
- **The pipeline speedup is 2.25x, not the paper's 2.8x.** Time
  here is proportional to tokens (speedup = 1 / token ratio);
  the paper's pipelines also save queueing/parallelism time the
  synthetic world does not model. Direction and token ratio
  reproduce; the time multiple is a lower bound.
- **Synthetic world, not the paper's LLM runs.** No model calls
  were made: node outputs are seeded Irwin-Hall normals, not LLM
  samples, and "tokens" are per-node cost accounting, not
  measured tokenizer output. The reproduction is of the mechanism
  and its variance/cost arithmetic, at bounded scale -- the
  paper's LLM-backed numbers (prompt optimizers 0.42–0.69 of GPU
  cost) are not reproduced here, only the structural claims
  behind them. The A/B mean difference under independent runs
  (0.445 vs true 0.5) is a 1-SE fluctuation at n=5000, not a bias.
- **One deliberate modelling choice:** Copula sharing returns
  one sample per key, so a repeated identical call *within* one
  run also shares; the numbered cache keeps repeats independent
  by design. A repeat that must be independent (e.g. a
  self-consistency vote) is a replicate purpose and must use the
  replicate policy -- documented in the module docstring and
  covered by unit tests. The paper keys sharing by purpose
  across runs; within-run repeats are its numbering's job.
- **Seeding discipline matters and bit us once.** Two artifacts
  found and fixed during this session (see `RUN_LOG.md`): a run
  seeded like its store re-draws the store's first sample, and
  replicates seeded as set+r make neighbouring sets share 7 of 8
  replicate seeds. Both are fixed by the documented seeding rule
  (run seeds offset by 1000003, spaced by 7919 per replicate)
  and guarded by unit tests. The first soak caught the
  artifacts; the final soak converges onto the analytic values.
- Rust parity is exact (0 mismatches over RNG streams, 320
  single runs, 400 A/B pairs, 200 replicate sets, and full
  experiments) -- but exactness rests on the shared float
  discipline documented in `rust/README.md` (plain left-to-right
  `_fsum`: CPython 3.12+ `sum()` compensates and differs by 1 ulp;
  cache keys from exact float bits).
- Soak (Rust, 200k A/B pairs / 100k replicate sets): Var(D)
  ratio 0.5741 (analytic 0.5714), matched-precision cost 0.3588;
  replicate ratios numbered 6.99, shared 8.01, replicate 1.00
  (`rust/soak_results.json`).

## Files in this session

- `README.md` — this record.
- `test_harness_copula_cpu.py` — the CPU test (copy of the
  graduated `tests/test_harness_copula_cpu.py`); run it here to
  regenerate `results.json`.
- `results.json` — the Python experiment's metrics (5000
  runs/pairs/sets).
- `RUN_LOG.md` — calibration, the two seeding artifacts found and
  fixed, commands run and timings.
- `rust/` — Rust second stage: `Cargo.toml`, `Cargo.lock`,
  `src/lib.rs`, `src/bin/copula.rs`, `tests/unit.rs`,
  `tests/deep.rs`, `tests/parity_sweep.py`, `README.md`,
  `results.json` (Rust `verify` output), `soak_results.json`.
  No `target/`, no binaries, no secrets — the parent pushes only
  source, tests, Cargo files, READMEs and results.
