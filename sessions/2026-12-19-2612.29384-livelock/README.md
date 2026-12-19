# Self-Induced Livelock in LLM Agent Harnesses

- Article: https://arxiv.org/abs/2612.29384
- Track: agent. AGENT 5 / TUNE 1.
- Why picked: compaction discarding needed files is a live failure
  mode in any local agent harness (the paper even reproduces it in
  Hermes, 132M input tokens without a result); the mechanism is a
  pure budget/threshold model with a scripted agent — fully testable
  on CPU. Repo fit: arxiv-lab harness mechanisms.
- Verdict: **SUPPORTED** (bounded model; see honest limits).

## Claim tested

A harness that compacts older messages into a summary can discard a
file the model needs; re-reading it triggers another compaction that
discards a different file. Even a script that reads missing files and
acts as soon as all are present can loop forever ("self-induced
livelock"). The paper predicts finish vs loop from harness parameters
(60/62 preregistered outcomes matched; loops in six released
harnesses) and shows a novelty monitor (new text from unseen tool
calls / novel tool+args writes) stops all 48 scripted loops, lets all
48 controls finish, forwarding 86.8–99.8% fewer tokens on loops.

## What was built

- `src/arxiv_lab/harness/livelock.py` (graduated) — budget model:
  fixed prompt S, summary = summary0 + a·steps_done (completed-steps
  list grows), m steps each needing k files simultaneously, scripted
  agent reads first missing file, compaction drops oldest file
  contents until within budget; analytic `predict_finish`; novelty
  monitor (stop after W = 2k+2 stale turns).
- `experiment.py` — preregistered criteria in its docstring; 632
  cases (432 homogeneous grid + 200 seeded heterogeneous), 400-turn
  cap. `results.json` holds summary + per-case rows.
- `tests/test_harness_livelock_cpu.py` — exact-fit boundary,
  summary-growth first-bad-step, monitor unit checks.
- `rust/` — Rust second stage (see `rust/README.md`).

## Results

| metric | value |
|---|---|
| prediction match | 632/632 (100%) |
| livelock cases | 274 |
| controls (finished) | 358 |
| monitor stopped livelocks | 274/274 |
| monitor stopped controls | 0/358 |
| median token reduction on loops | 96.0% (min 71.5%) |

Summary-growth cases livelock exactly at the predicted step (early
steps finish, the growing completed-steps list eventually leaves too
little room for the working set) — the paper's stated mechanism.

## Verdict reasoning

All preregistered SUPPORTED conditions met. Not VERIFIED: no real
harness or model was run; this reproduces the scripted-agent model,
not the six-harness reproduction.

## Honest limits

- The analytic threshold is exact *within this model* by construction
  (drop-oldest compaction, homogeneous step structure); the empirical
  content is that the threshold + summary growth + novelty monitor
  behave as the paper describes, not that real harnesses compact
  exactly this way. Real summaries are lossy text, file needs are not
  known in advance, and models don't read missing files as reliably
  as the script — all of which make real livelock *more* likely, and
  the monitor's stale window a tuning choice (W = 2k+2 here).
- Token reduction is vs a 400-turn unguarded cap, not vs the paper's
  timer-based loops.

## Rust second stage

`rust/` port, live extensive test: grid 432/432, 20,000-case property
sweep prediction match 20,000/20,000 (11,691 livelocks, monitor wrong
0), soak (200 steps × 64 files) livelocks at predicted step 174,
thread identity 8 threads, Python-vs-Rust parity 500/500 cases exact
(outcome/turns/tokens/compactions). Parity VERIFIED; no divergences.
