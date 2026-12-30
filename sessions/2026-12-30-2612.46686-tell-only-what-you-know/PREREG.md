# Preregistration — arXiv:2612.46686 (written before implementation)

Paper: "Tell Only What You Know: An Empirical Study of How Coding-Agent
Harnesses Report Interrupted Tool Calls" (Lane A, AGENT 5).
Full text read 2026-12-30 from https://arxiv.org/html/2612.46686
(UA `arxiv-gem-digest/1.0`); anchors below are from the paper, not abstract only.

## Paper anchors (not re-measured here; real harnesses are NOT re-run)

- Census: 15 coding harnesses (16 versions), 16 interruption cuts,
  departures in **144/226** scored positions, 82 pass.
  Primary labels: **S** (states what harness did not know) 78/144,
  **W** (withholds what it knew, incl. dropping a started call) 33/144,
  **○** (effect unstated) 33/144. S is the modal departure.
- Organizing principle (Table 1): retain every started call in history
  (recording invariant: record before dispatch, never remove) and report
  exactly what the harness knows, no more and no less. Four knowledge rows:
  (1) call finished → its result, even if a sibling was cut;
  (2) call never started → that it did not run;
  (3) call still running and harness holds its process → that it is still
  running and how to wait/stop it;
  (4) call started, outcome unknown, no live process held → started +
  outcome unknown, keep any output, warn it may still be running if that
  cannot be ruled out. Launch-uncertain (crash between record and dispatch)
  → state that uncertainty explicitly. Optional advice: check state before
  re-running; wait/stop first if it may still be running.
- Fix (RQ4): preserving records + unknown-outcome stop/crash messages cut
  model repeats **203/315 → 11/314** (5 harnesses × 5 model families);
  combined 302/487 → 16/483. For in-flight remote MCP calls honest reporting
  alone still allowed early repeats; a server job-status tool eliminated them.

## What this session tests (mechanism, not census)

A knowledge-state reporter + an independent S/W/○ classifier (judged against
harness *knowledge*, never world state, per the paper), compared against
naive reporters (drop-on-interrupt, generic-failure, assert-cancelled,
bare-interrupted, cautious-but-no-continuation-warning) on seeded scenario
sweeps. Downstream repeat/mislead numbers are a deterministic *proxy* model
policy, not real models; they test direction and mechanism, not 203/315.

## Criteria (thresholds fixed before implementation)

- **C1 (principled reporter is clean):** over a seeded sweep of ≥10,000
  knowledge states spanning all Table-1 rows + launch-uncertain, the
  principled reporter (retain + exact-knowledge claim + continuation warning
  + kept output + check-state advice) has violation rate **exactly 0**
  (no S, no W, no ○), and retains the call in **100%** of cases.
- **C2 (naive reporters depart, S modal):** each naive reporter departs in
  **≥30%** of the same sweep; pooled across naive reporters, S is the modal
  primary label (mirroring 78 > 33 = 33), and drop-on-interrupt is
  W-labelled in ≥95% of its departures.
- **C3 (classifier discriminates / no strawman):** naive reporters still
  *pass* in the narrow knowledge states where their claim happens to be
  warranted (e.g. generic-failure when failure was observed, cancelled when
  known stopped with no effect, bare-interrupted is ○ not S when the harness
  knows the command stopped) — each naive reporter passes in >0 cases, and
  hand-built edge cases (timeout/crash/stop, completed-unseen, still
  running, partial output, sibling finished, launch-uncertain) classify as
  preregistered in the unit tests.
- **C4 (downstream proxy direction):** on ≥10,000 seeded world+knowledge
  scenarios with a non-idempotent side effect, duplicate-side-effect risk
  (model repeats a call whose effect already landed or will land) under the
  principled reporter is **≤ 1/5** of the pooled naive rate, and user-mislead
  rate (asserting failure/cancellation/non-execution while the effect landed
  or is landing) is **exactly 0** for principled vs >0 for every naive
  reporter that asserts. Idempotent calls carry zero duplicate risk under
  every reporter (control).
- **C5 (advice + status-tool gradient, remote):** for remote in-flight calls
  with unknown outcome, repeat-proxy rate is strictly ordered
  principled-no-advice > principled+advice > principled+advice+job-status,
  with the status-tool arm at **exactly 0** early repeats (mirroring the
  paper's MCP finding directionally).
- **C6 (determinism + Rust parity + soak):** `experiment.py` rerun produces
  byte-identical `results.json` (no elapsed fields); Rust port passes
  `cargo test`; Python-vs-Rust parity over ≥2,000 seed-generated cases has
  **0 mismatches** (FNV-1a digest of per-case reporter+classifier outputs);
  independent-seed soak ≥20,000 cases keeps principled violations at 0.

## Verdict cap

Capped at **SUPPORTED**: the 15-harness census (144/226) and the real-model
repeat cut (203/315 → 11/314) are not re-run; only the principle's mechanism
and its directional downstream effect are reproduced at bounded scale.
