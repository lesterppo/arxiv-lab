# Tell Only What You Know — arXiv:2612.46686 (Lane A)

- Paper: https://arxiv.org/abs/2612.46686 — "Tell Only What You Know: An
  Empirical Study of How Coding-Agent Harnesses Report Interrupted Tool Calls"
- **Lane A** (Muse agent + Muse VM, local), 2026-12-30 daily v4 run, AGENT 5.
- Full text read from https://arxiv.org/html/2612.46686 (UA
  `arxiv-gem-digest/1.0`); anchors below are the paper's, not abstract-only.

## Why picked

Directly reusable in any local agent harness: what to write into resumed
history when a stop/crash/timeout interrupts a side-effecting tool call.
The paper's principle is a crisp, implementable invariant, and its
departure taxonomy (S/W/○) is a ready-made classifier to test against.

## Paper anchors (not re-measured; real harnesses not re-run)

- 15 harnesses (16 versions) × 16 interruption cuts: departures in
  **144/226** scored positions (82 pass); primary labels **S 78, W 33, ○ 33**
  — overstating knowledge is the modal failure.
- Principle (Table 1): record each call before dispatch, never remove it;
  report exactly what the harness knows — finished → its result (even if a
  sibling was cut); never started → it did not run; still running with
  process held → still running + how to wait/stop; started, outcome
  unknown, no process held → started + outcome unknown + kept output +
  may-still-be-running warning when that cannot be ruled out.
  Launch-uncertain → state the uncertainty. Advice: check state before
  re-running.
- Fix cuts real-model repeats **203/315 → 11/314**; for remote MCP calls
  honest reporting alone still allowed early repeats, a job-status tool
  eliminated them.

## What was built

- `interrupted_call_report.py` — knowledge-state model, Table-1 principled
  reporter, five naive reporters (drop, generic-failure, assert-cancelled,
  bare-interrupted, cautious-no-continuation-warning), an S/W/○ classifier
  judged against harness knowledge (never world state), a `History`
  recording-invariant container (record-before-dispatch, recovery retains
  finished siblings), and a deterministic LCG case generator shared with Rust.
- `experiment.py` — 12,000-case seeded sweep (seed 20261230) + 25,000-case
  independent-seed soak (987654321) + downstream proxy (assumed per-report
  repeat probabilities encoding the paper's qualitative RQ3/RQ4 behaviour;
  **not** real models) → `results.json` (elapsed-free, byte-identical rerun,
  sha256 `b9bd7634…`).
- `test_interrupted_call_report.py` — 36 unit/edge checks.
- `rust/` — zero-dependency port; `cargo test` 10/10, verify binary mirrors
  sweep counts, FNV-1a parity over 3,000 cases (seed 424242):
  digest `6708025672117948192` both sides, **0 mismatches**.
- Graduated to `src/arxiv_lab/agent/interrupted_call_report.py` +
  `tests/test_agent_interrupted_call_report_cpu.py` (12/12).

## Criteria vs measured (PREREG.md, written before implementation)

| # | Criterion | Measured | Pass |
|---|---|---|---|
| C1 | Principled violations = 0, retained 100%, ≥10k sweep | 0/12,000 violations, retained 12,000/12,000 | ✅ |
| C2 | Each naive departs ≥30%; pooled S modal; drop ≥95% W | drop 100%, generic 99.3%, cancelled 95.6%, bare 100%, cautious 78.4%; pooled primary S 31,065 > W 24,148 > ○ 1,577; drop W 12,000/12,000 | ✅ |
| C3 | Each naive passes >0 (anti-strawman) + edge cases | generic pass 88, cancelled 527, cautious 2,595; **drop 0, bare 0**; all 36 edge checks pass | ❌ as written |
| C4 | Principled duplicate-risk ≤ ⅕ pooled naive; mislead 0 vs >0 asserting naive; idempotent control 0 | at-risk duplicate rate principled 0.060 vs pooled naive 0.564 (≈1/9.4); mislead principled 0, generic/cancelled 6,455, bare 2,922 (of 12,000); idempotent duplicates 0 all arms | ✅ |
| C5 | Remote-unknown gradient no-advice > advice > advice+status, status = 0 | n=1,011: 0.306 > 0.210 > 0.000 (0 repeats) | ✅ |
| C6 | Byte-identical rerun; cargo test; parity ≥2,000, 0 mismatches; soak ≥20k principled 0 | sha256 identical; cargo 10/10; parity 3,000 cases digest equal; soak 25,000 → 0 | ✅ |

**Criteria: 5/6.** C3 fails as preregistered, and the failure is in the
criterion, not the mechanism: drop-on-interrupt can never pass (dropping a
recorded call is W by the recording invariant itself), and bare-interrupted
can never fully pass (best case ○ when the harness knows the command
stopped, S when it may still run, W when it withholds a known result).
The three asserting/cautious naive reporters do pass in exactly the narrow
knowledge states where their claim is warranted, which is the
anti-strawman evidence C3 was aiming at. The preregistered threshold is
left unamended and reported as failed.

Per-reporter sweep (12,000 cases; primary S/W/○): principled 0 violations;
drop 12,000 (0/12,000/0); generic_failure 11,912 (11,700/212/0);
assert_cancelled 11,473 (11,141/332/0); bare_interrupted 12,000
(4,112/6,311/1,577); cautious_no_warn 9,405 (4,112/5,293/0).
Downstream proxy duplicate rate at-risk (4,479 at-risk scenarios):
generic 0.846, cancelled 0.744, drop 0.695, bare 0.446, cautious 0.090,
principled-no-advice 0.179, principled 0.060, principled+status 0.027.

## Verdict: SUPPORTED

The Table-1 principle is implementable as a total reporter that is
departure-free across the full knowledge-state space (including
launch-uncertain and sibling-cut cases), naive reporting patterns depart
at high rates with S modal — matching the paper's qualitative census
shape — and under a disclosed proxy model policy the principled report
cuts duplicate-side-effect risk ~9× vs pooled naive, with the
advice/status-tool gradient in the paper's direction. Capped at
SUPPORTED per preregistration: the 144/226 census and 203/315 → 11/314
real-model repeat cut were not re-run.

## Honest limits

- No real harness or real model was run; census/fix numbers are the
  paper's. Downstream repeat probabilities are assumed, so C4/C5 test
  mechanism direction given that policy, not independent evidence for the
  paper's effect sizes. The status-tool arm's exact 0 is by construction
  of the proxy (status resolves the unknown before any repeat).
- Knowledge-state distribution in the sweep is chosen, not measured from
  production harnesses; violation *rates* for naive reporters depend on
  it (the principled reporter's 0 does not — it is total over the state
  space, also unit-tested per row).
- Classifier choices where the paper is silent: warning "may still run"
  when the harness knows it stopped is not penalised; omitting a
  not-applied confirmation is not W (paper lists applied-edit
  confirmation); primary-label precedence S > W > ○ is ours.
- One call at a time plus sibling retention; parallel-call ordering,
  streaming partial replies, and edit-hook cuts from the paper's 16 cuts
  are represented only through the knowledge fields, not simulated.
