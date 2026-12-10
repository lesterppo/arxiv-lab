# TMerge: Serializable Execution for Concurrent AI Agents at Parallel Speed

- **Paper**: https://arxiv.org/abs/2612.14219
- **Date**: 2026-12-10 · **Track**: agent · **Scores**: AGENT 5 / TUNE 1
- **Why picked**: directly reusable in a local multi-agent harness —
  concurrent sub-agents editing a shared workspace is exactly this
  setup's shape, and the mechanism (validated replay: re-execute cheap
  tool calls on the latest committed workspace, reuse recorded model
  replies whose rebuilt input is unchanged, re-call the model only
  where the input moved) is implementable and falsifiable on CPU.
  Repo fit: `arxiv-lab` mechanism library (`src/arxiv_lab/multiagent/`).
  No training/fine-tuning content (TUNE 1).

## What was built

- `src/arxiv_lab/multiagent/tmerge.py` (graduated; exported from
  `arxiv_lab.multiagent` as `tmerge`, `tmerge_naive_merge`,
  `tmerge_serial_execute`, `TMergeStep`, `TMergeAgentTask`) +
  `tests/test_multiagent_tmerge_cpu.py`.
  Workspace = vector of integer cells. Agent task = fixed step sequence;
  each step reads 1–3 keys, a deterministic model call (expensive)
  computes the reply from its full input context (agent, step,
  instruction, read keys + current values, previous reply), and a cheap
  tool call writes the reply. Three executors: serial (oracle), naive
  merge (concurrent forks, recorded writes applied blindly,
  last-writer-wins), TMerge validated replay in serial order with
  input-hash (FNV-1a) reuse validation.
- `experiment.py` — preregistered criteria in its docstring (written
  before first run); 400 random groups per conflict regime
  p ∈ {0.0, 0.2, 0.5, 0.9} (probability each read/write key comes from a
  4-key shared hot set vs the agent's 6 private keys), 2–5 agents,
  4–10 steps each, seeded. Simulated costs: model call 100, tool call 1;
  wall = longest agent (parallel phase) + merge tool re-executions +
  100 per merge model re-call.
- `rust/` — std-only Rust second stage (see `rust/README.md`):
  unit 5/5, deep 4/4 (2,000-group property sweep, exhaustive 256
  patterns, 64×200 soak, thread identity), parity 300 cases
  (75/regime) vs Python, **0 mismatches**, VERIFY PASS.

## Results (Python, `results.json`)

| p (conflict) | naive correct | TMerge correct | merge recall frac | merge model saved vs serial re-run | TMerge speedup vs serial wall | naive speedup |
|---|---|---|---|---|---|---|
| 0.0 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 2.761× | 2.761× |
| 0.2 | 0.2375 | 1.0000 | 0.3157 | 0.6843 | 1.462× | 2.692× |
| 0.5 | 0.0400 | 1.0000 | 0.6045 | 0.3955 | 1.036× | 2.725× |
| 0.9 | 0.0075 | 1.0000 | 0.6914 | 0.3086 | 0.947× | 2.692× |

Overall (1,600 groups): TMerge correct 1.0000, naive 0.3212.
Preregistered criteria all met: (a) TMerge ≥ 99% serial-equal — 100%;
(b) recall fraction < 1 at p=0.2/0.5 — 0.316/0.605; (c) naive gap at
p=0.9 ≥ 20pp — 99.25pp. Naive correctness also falls with group size
(at p=0.2: 0.551 for 2 agents → 0.042 for 5) while TMerge stays 1.0000
and recall fraction rises (0.168 → 0.394).

Two honest qualifications inside the win: (1) the speedup is a
low/moderate-conflict phenomenon — at p=0.5 it is only 1.036× and at
p=0.9 TMerge is *slower* than serial (0.947×), because serial merge
re-calls eat the parallel gain; naive merge keeps ~2.7× but is almost
never serializable under conflict. (2) TMerge's *total* model calls
(speculative concurrent phase + merge re-calls) exceed serial's; the
saving is wall-clock and avoiding a full serial re-execution at merge
time (68% / 40% of merge model calls avoided at p=0.2 / 0.5), not
total model spend. Recall fractions are amplified by the previous-reply
cascade: one changed reply invalidates the agent's later steps.

## VERDICT: SUPPORTED

Validated replay reproduced serial execution exactly in all 1,600
groups while naive merge collapsed under conflict, and merge model
re-calls were strictly fewer than full serial re-execution at
low/moderate conflict, with wall-clock speedup there. Not VERIFIED:
the paper's real-system setting (real model/tool costs, OSWorld-style
tasks) was not reproduced — see limits.

## Honest limits

- Exact serializability is near-tautological under the test's
  assumptions, which are also the paper's load-bearing ones: the model
  is a deterministic function of a *fully captured* input, and tool
  calls are cheaply, safely re-executable. Whether real agent inputs
  (full prompt + environment state) can be captured completely, and
  what non-deterministic model replies do to reuse validation, is not
  tested here.
- Simulated costs (model 100 : tool 1) and perfect parallelism in the
  concurrent phase; merge re-calls are charged serially. Real ratios
  shift the crossover conflict rate.
- Fixed step skeleton: read/write sets are predeclared per step (values
  and previous-reply cascading are modelled; a model choosing *which*
  tool/keys next based on changed state is not).
- Integer-cell workspace, no real filesystem/OSWorld, no side-effectful
  or irreversible tools.
