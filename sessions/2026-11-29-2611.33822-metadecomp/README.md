# MetaDecomp — session 2026-11-29

**Article:** [arXiv:2611.33822](https://arxiv.org/abs/2611.33822) —
"MetaDecomp: Adaptive Task Decomposition via Meta-Learned Procedural
Memory" (Wang et al.), v1.

**Verdict: PARTIAL** — the mechanism reproduces and all 26 checks pass
at the pre-registered canonical seed, but the paper's comparative
success-rate claim does not survive resampling: see "Seed sensitivity"
below. The token advantage, the win over the cached plan, and the
transfer direction are robust; the win over ReAct and the ablation
orderings are not.

## Why picked

AGENT 4 / TUNE 2. The agent mechanism — jointly learning a task-progress
state space (schema) and reusable procedures (transition DAGs) from
successful executions, then refining plans from that procedural memory —
is CPU-testable with a deterministic rule-based actor. TUNE 2 because
the paper's training is LLM fine-tuning (Qwen3-4B/8B on ALFWorld /
ScienceWorld), which cannot run in this VM; the training leg is
therefore replaced by outer-loop training on the synthetic task family.

## Paper claims (as reported)

- Table 1, ALFWorld (134 tasks): Qwen3-4B MetaDecomp **86.3%** vs MPO
  79.9% vs ReAct 69.4%; Qwen3-8B **94.5%** vs MPO 90.3% vs ReAct 79.6%.
  ScienceWorld (Table 2): 8B **57.1** vs MPO 51.8, ReAct 48.3.
- Table 3b, tokens/task (ALFWorld, 4B): MetaDecomp **53.80K** vs ReAct
  57.22K, AutoRefine 64.75K, MPO 48.34K.
- Table 4 ablations (ALF 4B / SW 9B): full 88.81 / 72.20; fixed schema
  79.10 / 65.02; no reprojection 82.84 / 62.92; no state–procedure
  links 81.34 / 66.29; no initial refinement 79.10 / 56.92.
- Table 7 transfer: visible memory helps at high coverage (+12.05 pp),
  hurts at partial coverage (−3.02 pp), ~neutral at low (+0.76 pp).

## What was built

- `src/arxiv_lab/agent/metadecomp.py` — stdlib-only implementation of
  the outer loop (schema expansion by coarse-state conflict, historical
  reprojection, Sec. 3.2) and inner loop (plan refinement from memory,
  exact-state path recall, stall revision, Sec. 3.3), plus ReAct and
  cached-plan (MPO analogue) baselines and the Table 4 ablations as
  switches. Synthetic clean-and-place task family: fields found /
  possessed / placed / clean (+ `grime` = observable dirt type, learned
  as a schema field; `open` = observed but deliberately never in the
  schema, an unmodelled precondition for container tasks). Ops: search,
  take, clean, scrub, heat, open, place. Cached base plan is
  [search, take, place] / [search, take, clean, place], label wrong on
  30% of tasks.
- `tests/test_metadecomp_cpu.py` — deterministic CPU test (seed
  20261129, n=200): E1 units, E2 main prediction, E3 ablations,
  E4 schema expansion, E5 transfer, E6 determinism.
- `rust/` — std-only Rust second stage (see `rust/README.md`).
- `parity_dump.py` — generates the Rust parity cases from Python.
- `results.json` — canonical run numbers (Python).

Two implementation details worth recording: (1) `_replan` must filter
recalled operations by satisfied effects, not just the remaining plan
— otherwise a coarse-schema recall re-inserts an already-completed
operation and the agent loops on it until the step budget dies (this
broke the transfer experiment before the fix). (2) Schema expansion is
delayed: a distinction is adopted only after it separates a
coarse-state conflict in two separate updates, so early experience
accumulates under the coarse schema — this is what makes historical
reprojection load-bearing. 8 training rounds (not 6) are needed for
the `grime` distinction to be learned at the canonical seed.

## Results — canonical seed 20261129, n=200 (Python)

| method | success | mean tokens | mean steps |
|---|---|---|---|
| **MetaDecomp (full)** | **0.890** | 1665 | 4.89 |
| ReAct | 0.815 | 3630 | 5.66 |
| cached plan (MPO analogue) | 0.540 | 1336 | 4.47 |
| fixed schema | 0.815 | 2262 | 5.31 |
| no reprojection | 0.795 | 1922 | 5.34 |
| no state–procedure links | 0.760 | 4362 | 5.65 |
| no initial refinement | 0.855 | 1741 | 5.37 |

Learned memory: schema [found, possessed, placed, clean, grime]
(expansions: clean, grime), 45 methods, 40 states (no-reprojection
memory: 39 methods). Full beats ReAct by +7.5 pp and the cached plan
by +35.0 pp, at 54% fewer tokens than ReAct; every ablation is worse
than full (fixed −7.5, no-reprojection −9.5, no-links −13.0,
no-refinement −3.5 pp).

Transfer (n=150 per family, Table 7 analogue): high coverage visible
0.940 vs hidden 0.853 (**+8.7 pp**, tokens 1711 vs 1435); partial
0.607 vs 0.647 (**−4.0 pp**, tokens 2528 vs 1677 — visible costs
more); low 0.347 vs 0.300 (**+4.7 pp**, neutral).

CPU test: **ALL CHECKS PASSED (26 checks).**

Rust second stage (canonical seed): `cargo test --release` 8 passed,
including a 351-case parity sweep matching Python exactly on every
pure function and on recall against a dumped Python memory (45
methods, 40 states) — the port is faithful. But `verify` fails 4/26
checks at the canonical seed: full 0.755 vs react 0.790, no-links
0.775 > full, no-reprojection 0.755 = full, transfer low +7.3 pp.
See `rust/results.json` and `rust/README.md`.

## Seed sensitivity — why the verdict is PARTIAL, not SUPPORTED

The Rust divergence prompted a robustness check: the Python
experiment was re-run at six other seeds (1, 2, 3, 7, 42, 20261130)
and the Rust `verify` at the same six seeds. Both implementations
agree:

| seed | Python full / react | Rust full / react | grime learned? |
|---|---|---|---|
| 20261129 (canonical) | 0.890 / 0.815 | 0.755 / 0.790 | Python yes, Rust no |
| 1 | 0.780 / 0.785 | 0.760 / 0.830 | no / no |
| 2 | 0.800 / 0.865 | 0.815 / 0.860 | no / no |
| 3 | 0.830 / 0.860 | 0.755 / 0.825 | no / no |
| 7 | 0.695 / 0.815 | 0.760 / 0.825 | no / no |
| 42 | 0.850 / 0.865 | 0.840 / 0.845 | no / no |
| 20261130 | 0.795 / 0.825 | 0.800 / 0.790 | no / no |

ReAct beats full on 6/6 non-canonical Python seeds and 5/6
non-canonical Rust seeds; `grime` expands on 0/6 non-canonical seeds
in either implementation; no-reprojection and no-links are ≥ full on
most non-canonical seeds in both. With 8 training rounds × 8 tasks,
whether the `grime` distinction is learned is a coin flip, and
without it the agent cannot tell dirt-A from dirt-B tasks, so the
greedy ReAct oracle (try clean, then scrub on failure) wins on
success rate. The canonical seed is a lucky draw in Python and an
ordinary one in Rust.

Robust across all 14 runs in both implementations: full beats the
cached plan by a wide margin, full costs ~50% fewer tokens than
ReAct, and transfer at partial coverage is always negative
(visible memory hurts).

## Honest limits

- Synthetic environment, greedy/rule-based actor ≠ LLM: the paper's
  agent is Qwen3 acting in ALFWorld/ScienceWorld; absolute success
  rates are not the paper's benchmark numbers, only the relative
  predictions were tested. No live-LLM leg is possible from this VM.
- The ReAct analogue here is a perfect greedy oracle over a fixed op
  order, which is stronger than an LLM ReAct agent that must reason at
  each step — the comparison is tilted against MetaDecomp on success
  rate.
- n=200 tasks, 8 training rounds × 8 tasks: small-sample regime; the
  headline effects are within seed noise (see above).
- The transfer "partial" family is container tasks (kind Ac), a
  stand-in for the paper's partial-coverage setting; the "low" family
  is heat tasks, whose operation is absent from the A-only memory.
- Token costs are fixed per-call simulation choices, not measured
  LLM inference costs.
- Fetch deviation for this run: no cs.AI papers were published
  2026-11-26–28 (Thanksgiving + weekend), so the pool screened was
  the `--days 5` fetch (200 papers, published 2026-11-24–25) minus
  covered ids. Colab account deviation: only cyc236es is
  authenticated in this VM (rotation pool has no tokens here), so the
  training track used cyc236es; see the bandits session README.

## Files

- `README.md` (this file), `results.json`, `parity_dump.py`
- `rust/` — Cargo project: `Cargo.toml`, `src/lib.rs`,
  `src/bin/verify.rs`, `tests/metadecomp_tests.rs`,
  `tests/parity_cases.txt`, `results.json`, `README.md`
- Graduated mechanism: `src/arxiv_lab/agent/metadecomp.py`
  (repo root, relative to the repo), CPU test:
  `tests/test_metadecomp_cpu.py`
