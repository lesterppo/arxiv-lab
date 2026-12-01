# When Local Guarantees Do Not Compose (arXiv:2611.39149) — session record

**Article:** "When Local Guarantees Do Not Compose: Orchestrating
Agentic Workflows under Shared Resource Constraints",
https://arxiv.org/abs/2611.39149 (v1, 2026-11-28). Authors: Himel Dev,
Tanmoy Sen, Sabid Bin Habib Pias, Madhusudan Basak, Joy Ghosh, Bashima
Islam.

**Verdict: SUPPORTED** — the mechanism reproduces directionally at
bounded scale with stated limits (see "Honest limits"). All
experiments below were run live on CPU; nothing is a theater run.

## Why picked (AGENT 5, TUNE 1)

Composing separately-built agent components under a shared resource
is directly reusable in a local agent harness: the Hermes AgentRunner
already chains planners/tools that draw on shared budgets (money,
tokens, time), and "gate on the joint total, solve jointly only when
at risk, certify every release on fresh scenarios" is a drop-in
orchestration policy for that loop — cheaper than always solving
jointly, safer than naive sequential composition. No training track:
the paper is a mechanism paper, tested here in the VM's local agent
stack. Repo fit: `arxiv-lab` mechanism library (harness area); the
graduated module is `src/arxiv_lab/harness/shared_resource.py`.

## What was built

- `src/arxiv_lab/harness/shared_resource.py` (graduated) +
  `tests/test_harness_shared_resource_cpu.py` (copy in this session):
  a deterministic synthetic travel world — each request has a money
  budget (U$900–1600) and three component menus (itinerary 8 items,
  budget 6, packing 8; utility U{5,30}, true cost by component);
  planners see only noisy cost estimates (scenarios, 15% relative
  noise). Sequential composition runs each component on its own
  2-scenario sample against its fair share of the remaining budget,
  so the winner's curse on the samples pushes the true joint total
  over the budget. The orchestrator gates the sequential plan on one
  joint 24-scenario cost model (at risk iff the joint slack is below
  0 standard errors, i.e. the independent evaluation already shows
  no slack), solves jointly (one greedy pass, margin 1 sd) only when
  at risk, and certifies every release on 32 fresh scenarios
  (mean + 2.5 SE within budget), repairing failures by trimming the
  lowest-value items (guided by the gate sample, zero component
  calls) rather than re-solving. Always-joint baseline: 2-pass
  coordinate descent (6 calls). Oracle: exact DP knapsack on true
  costs. Stdlib only, no model calls, no network. Determinism flows
  through SplitMix64, implemented identically in the Rust port.
- `rust/` — Rust second stage (std only): full port + `verify`
  binary, unit + deep tests, parity sweep, soak. See `rust/README.md`.

## Results (measured vs paper)

300 requests, seed 20261201 (Python CPU test, ~10 s; Rust `verify`
reproduces every number in ~0.3 s):

| metric | measured | paper |
|---|---|---|
| sequential overrun (true total > budget) | 0.167 | 0.207 |
| sequential re-simulation failure w/o certification | 0.187 | 0.22 |
| sequential plans failing certification | 0.337 | — |
| always-joint overrun (no certification) | 0.147 | — |
| orchestrator re-simulation rejection | 0.000 | 0 |
| orchestrator true overrun | 0.000 | 0 |
| orchestrator recovery (plan wherever exhaustive finds one) | 1.000 | 1.0 |
| mean utility gap vs exhaustive | 0.042 | 0.0067 |
| orchestrator component calls (mean) | 3.58 | — |
| always-joint component calls (mean) | 6.00 | — |
| orchestrator call ratio | 0.597 | ~0.5 |
| gate at-risk rate | 0.193 | — |
| gate flagged / safe sequential overrun | 0.793 / 0.017 | — |
| released plans over budget at +10% true costs | 0.753 | — |

Paper vs measured:

- **Sequential composition breaks the shared limit: 16.7%** of
  feasible requests (paper 20.7%). The failure is the winner's curse
  on the components' own samples, not allocation: with the
  fair-share allotment used here the sequential plan's own utility
  gap is 0.036 (vs 0.193 under the naive telescoping allotment, where
  the first component hogs the whole budget) — and it still overruns.
- **22% lesson reproduced almost exactly: 18.7% of raw sequential
  plans fail a fresh re-simulation** (paper: 22% of releases fail
  without certification), while 33.7% fail the stricter certification
  check — certification does real work.
- **Orchestrator releases no plan an independent re-simulation
  rejects: 0.000**, and 0.000 true overrun, with recovery 1.000.
- **Call ratio 0.597** (3.58 vs 6.00 calls): about half, as claimed.
  The gate fires on 19.3% of requests; the safe path costs 3 calls
  (trim repair is free), the at-risk path 6.
- **The gate discriminates**: flagged requests overrun at 0.793 vs
  0.017 for safe ones (46x), and the gate itself costs no component
  call (lesson 4: the check must be cheap).
- **Certification corrects sampling error but not model error**
  (lesson 3): at +10% on every true cost, 75.3% of released plans
  break the budget, vs 0.0% unshifted.
- **Joint solving without certification is not the safety**:
  always-joint still overruns 14.7% — certification, not jointness,
  is what makes releases safe.

## Honest limits

- **Utility gap is the one headline not matched: 0.042 vs the
  paper's 0.0067.** Diagnosis (measured, not guessed): the joint
  greedy on true costs has gap 0.0047 against the same exhaustive
  oracle — matching the paper — so the gap is not the orchestrator's
  joint leg. It is the value of cross-component reallocation in this
  synthetic world: the global knapsack oracle reallocates dollars
  across components by ratio, while the sequential composition (and
  its trims) cannot. The paper's components evidently leave almost
  no such reallocation value. A component-constrained oracle would
  close the gap; the global oracle was kept as the stricter test.
- Synthetic world, not the paper's data: 2,728 requests over 88 real
  trips, frontier-LLM orchestrators (15–30% overrun even with a
  verifier), and the paper's 32–41% certified-recovery for LLMs are
  not reproduced here — no model calls were made. The reproduction
  is of the mechanism and its direction, at bounded scale.
- Calibration choices, all documented in the module: `K_COMPONENT =
  2` (noisier per-component samples are what make the winner's curse
  bite — at 16 scenarios the same world overruns only ~0.05);
  components take a fair share of the remaining budget (the naive
  telescoping allotment lets the first component hog the budget and
  puts the sequential utility gap at 0.19); `Z_GATE = 0.0`,
  `Z_CERT = 2.5`, `JOINT_Z = 1.0`, `TRIM_ZS = (2.5, 3.0, 3.5, 4.0)`.
- The `verify` ranges in the tests are the calibrated bands, not the
  paper's exact numbers: overrun/resim-fail in [0.10, 0.30], call
  ratio in [0.45, 0.75], gap < 0.10, recovery >= 0.95.
- Rust parity is exact (0 mismatches over RNG streams, request
  generation, 100 one-request mechanism cases, and 2 full
  experiments) — but exactness rests on the shared float discipline
  documented in `rust/README.md` (plain left-to-right `_fsum`:
  CPython 3.12+ `sum()` compensates and differs by 1 ulp, which
  flipped one always-joint plan on seed 49 before the fix).
- Soak (Rust, 5,000 requests): overrun 0.169, resim-fail 0.173,
  orchestrator resim 0.000, recovery 0.9994, gap 0.0419, ratio 0.588
  — every headline range holds at 16x the Python test's scale
  (`rust/soak_results.json`).

## Files in this session

- `README.md` — this record.
- `test_shared_resource_cpu.py` — the CPU test (copy of the graduated
  `tests/test_harness_shared_resource_cpu.py`); run it here to
  regenerate `results.json`.
- `results.json` — the Python experiment's metrics (300 requests).
- `RUN_LOG.md` — commands run and timings.
- `rust/` — Rust second stage: `Cargo.toml`, `Cargo.lock`,
  `src/lib.rs`, `src/bin/shared_resource.rs`, `tests/unit.rs`,
  `tests/deep.rs`, `tests/parity_sweep.py`, `README.md`,
  `results.json` (Rust `verify` output), `soak_results.json`.
  No `target/`, no binaries, no secrets — the parent pushes only
  source, tests, Cargo files, READMEs and results.
