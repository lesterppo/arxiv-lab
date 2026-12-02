# TAME: A Unified Acceptance Model for Self-Improvement Loops with Statistical Guarantees (arXiv:2611.40416) — session record

**Article:** "TAME: A Unified Acceptance Model for Self-Improvement
Loops with Statistical Guarantees",
https://arxiv.org/abs/2611.40416 (v1, 2026-11-30).

**Verdict: SUPPORTED** — the mechanism reproduces directionally at
bounded scale with stated limits (see "Honest limits"). All
experiments below were run live on CPU; nothing is a theater run.

## Why picked (AGENT 5, TUNE 2)

Acceptance rules for self-improvement loops are directly reusable in
the local agent harness: the Hermes AgentRunner already iterates
propose-evaluate-deploy, and "decide on held-out data the proposer
never saw, require a margin above estimation noise on the average,
and anchor every category to its start or best level" is a drop-in
acceptance policy for that loop — cheaper than re-evaluating
everything, safer than keep-if-better on the selection set. No
training track: the paper is a mechanism paper, tested here in the
VM's local agent stack. Repo fit: `arxiv-lab` mechanism library
(loops area); the graduated module is
`src/arxiv_lab/loops/tame.py`.

## What was built

- `src/arxiv_lab/loops/tame.py` (graduated) +
  `tests/test_loops_tame_cpu.py` (copy in this session): a
  deterministic synthetic self-improvement loop — five task
  categories starting at 70 points; each round the proposer generates
  3 candidates (mostly small average gains, per-category spread,
  50% trade-offs that sacrifice one category by 2–3 points, 25%
  repairs of the weakest category), picks the best by a noisy
  seen-data estimate (16 items/category, winner's curse), and the
  acceptance rule decides on fresh held-out data the proposer never
  saw (32 items/category) — with the incumbent re-evaluated on that
  same fresh data (paired evaluation; comparing against the stale
  estimate that deployed the incumbent ratchets the bar upward,
  because that estimate won by passing the margin and is
  upward-biased). Rules compared: no anchor / incumbent / start /
  record, each with or without a margin on the average score. The
  anchor check is conservative: the held-out estimate must clear the
  tolerance (eta = 3) by one standard error — the per-category
  analogue of the margin. The start state is evaluated once on 400
  items/category so the anchor reference itself is precise. Stdlib
  only, no model calls, no network. Determinism flows through
  SplitMix64, implemented identically in the Rust port.
- `rust/` — Rust second stage (std only): full port + `verify`
  binary, unit + deep tests, parity sweep, soak. See `rust/README.md`.

## Results (measured vs paper)

30 runs, seed 20261202, 120 rounds each (Python CPU test, ~16 s;
Rust `verify` reproduces every number in ~0.07 s):

| metric | measured | paper |
|---|---|---|
| no-anchor category lost at some deployed state, avg risen | 16/30 | 13/30 |
| incumbent anchor, same | 11/30 | "does neither" |
| start anchor, same | 1/30 | 0/30 |
| record anchor, same | 0/30 | 0/30 |
| no-anchor loss below guaranteed bound (start−eta−2·SE) | 5/30 | — |
| start/record loss below guaranteed bound | 0/30 | 0 (theorem) |
| no-anchor final-state loss | 3/30 | 0/30 |
| start/record final-state loss | 0/30 | 0/30 |
| mean final average gain: none / start / record | +6.7 / +4.4 / +1.1 | loop still improves |
| mean accepted updates: none / start / record | 21.6 / 12.9 / 2.3 | fewer accepted updates |
| eval items per accepted update: none / start / record | 1,867 / 3,132 / 17,314 | more evaluation data |
| worst average dip: with margin / without | −0.26 / −0.60 | margin keeps avg from falling |
| runs where average ever fell below start: with / without margin | 14/30 / 22/30 | margin keeps avg from falling |
| deepest category shortfall (mean): none / start / record | −4.0 / −1.8 / −1.3 | anchor bounds the loss |
| small samples (n_held=8): no-anchor loss any / final | 24/30 / 14/30 | each missing component fails |
| small samples: start accepts per run | 1.4 | loop stalls |

Paper vs measured:

- **Without an anchor, a category is lost at some deployed state in
  16/30 runs while the average rises** (paper 13/30) — the headline
  failure reproduces, and losses concentrate at intermediate states
  (16 any vs 3 final).
- **The incumbent anchor does neither: 11/30** — substantial losses,
  close to no-anchor. Losses accumulate step by step because the
  floor follows the current level down.
- **Start/record anchors: 1/30 and 0/30** on the strict threshold,
  and **exactly 0/30 below the guaranteed bound
  (start−eta−2·SE)** — the theorem's actual statement ("within
  tolerance + estimation error") holds exactly.
- **The loop still improves under the guaranteed rules** (+4.4 start,
  +1.1 record), at the cost of far fewer accepted updates (record
  accepts 2.3 vs none's 21.6) and far more evaluation data per
  accepted update (record 17,314 items vs none's 1,867).
- **The margin bounds the average's fall**: worst dip −0.26 with vs
  −0.60 without; runs where the average ever fell below start 14/30
  vs 22/30.
- **Small samples break the guarantee the way the paper says**:
  at n_held=8 the no-anchor rule loses a category in 24/30 runs and
  at the final state in 14/30, while the start/record rules accept
  ~1 update per run — the loop stalls instead of improving.

## Honest limits

- **Two small misses vs the paper's 0/30 figures.** The start anchor
  shows 1/30 strict-threshold losses (paper 0/30): a single-step
  punch-through in which estimation noise lets one trade-off through.
  The no-anchor rule shows 3/30 final-state losses (paper 0/30):
  in this world the repair tendency is too weak to always clean up
  before the last round. Both are small-number deviations, and the
  soak (below) quantifies them: at 300 runs the start strict rate
  is 6.3% and the no-anchor final-state rate is 5.7% — nonzero but
  small, and the ordering (none ≫ incumbent ≫ start > record) is
  unchanged.
- **The guaranteed bound, not the strict threshold, is the theorem's
  statement.** The paper's guarantee is "within tolerance +
  estimation error"; on that bound start/record are exactly 0/30
  (0/300 in the soak). The strict threshold (start−eta) sits one
  standard error above the anchor floor, so small punch-throughs are
  possible by construction; the test asserts the guaranteed bound
  exactly and the strict counts as bands.
- **The incumbent's deep-loss rate is low** (1/30 below the
  guaranteed bound): the incumbent fails on the strict threshold
  (11/30) but its per-step losses are bounded by eta + error, so
  deep accumulation is slow. The paper's "does neither" is
  reproduced on the headline (strict) metric, not on the deep bound.
- **The record anchor barely improves the loop** (+1.1 points over
  120 rounds, 2.3 accepts): the record floor rises with the best
  levels reached, so it is the most conservative rule — the cost of
  the strongest guarantee. The final average ends below start in
  6/30 record runs (vs 0/30 for none/start): with so few accepts the
  final average is a coin flip around start.
- Synthetic world, not the paper's LLM runs: 30 LLM runs with real
  proposer behavior are not reproduced here — no model calls were
  made. The reproduction is of the mechanism and its direction, at
  bounded scale. Calibration choices, all documented in the module:
  5 categories at 70, eta = 3, z_anchor = 1.0 (conservative: the
  estimate must clear the tolerance by 1 SE), z_margin = 1.0,
  sigma_item = 10, n_seen = 16, n_held = 32, n_start = 400, 120
  rounds, 3 candidates, base gain N(0, 0.2), per-category sd 1.0,
  trade-off probability 0.5 with victim loss U(2, 3), repair
  probability 0.25 with boost U(0.5, 1.5). The calibration sweeps
  that led here are in `RUN_LOG.md`: the key findings were that the
  anchor must decide on the lower confidence bound (a point-estimate
  anchor systematically permits losses in the band below the
  tolerance), and that the incumbent must be re-evaluated on fresh
  held-out data each round (comparing against the stale deploying
  estimate ratchets the bar upward until nothing passes).
- Rust parity is exact (0 mismatches over RNG streams, 100 proposer
  outputs, 160 single loops, and 2 full experiments) — but exactness
  rests on the shared float discipline documented in `rust/README.md`
  (plain left-to-right `_fsum`: CPython 3.12+ `sum()` compensates and
  differs by 1 ulp).
- Soak (Rust, 300 seeds): no-anchor loss 141/300 (47%), incumbent
  79/300 (26%), start 19/300 (6.3%), record 1/300 (0.3%);
  start/record guaranteed-bound losses 0/300; gains stay positive
  everywhere (`rust/soak_results.json`).

## Files in this session

- `README.md` — this record.
- `test_loops_tame_cpu.py` — the CPU test (copy of the graduated
  `tests/test_loops_tame_cpu.py`); run it here to regenerate
  `results.json`.
- `results.json` — the Python experiment's metrics (30 runs).
- `RUN_LOG.md` — calibration sweeps, commands run and timings.
- `rust/` — Rust second stage: `Cargo.toml`, `Cargo.lock`,
  `src/lib.rs`, `src/bin/tame.rs`, `tests/unit.rs`,
  `tests/deep.rs`, `tests/parity_sweep.py`, `README.md`,
  `results.json` (Rust `verify` output), `soak_results.json`.
  No `target/`, no binaries, no secrets — the parent pushes only
  source, tests, Cargo files, READMEs and results.
