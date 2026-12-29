# Preregistration — 2612.42603 (Lane B, written before implementation)

Paper: *Failure Is Not a Score: When LLM-Agent Benchmarks Count Broken
Runs* (AGENT 5). Anchors from abstract: AgentDojo ToolFilter benign
utility falls 44–100pp on 12 endpoints; fixing two faults (serving stack
drops tool definitions when tool calls disabled; filter question left in
conversation, agent answers it instead of task) raises benign utility
6→66 and 5→58 of 97; original filter zero attack success with injection
reaching agent 1/97, fixed exposed 84/97 and blocks 45/54 attacks that
succeed undefended; 85/140 unresolved provider-fault conditions still
produce a misleading score. Proposal: exposure-aware reporting + guard
admitting a score only when provider evidence is valid.

Mechanism to build: deterministic stdlib run-log auditor. Classify each
run valid/broken (fault 1: tool definitions dropped; fault 2: filter
residue answered instead of task), mark attack runs exposed only if valid
and injection delivered, recompute benign utility / attack success on
valid/exposed denominators, paired block rate vs undefended, and flag
when a defense's apparent (naive) gain is explained by broken/unexposed
runs. Seeded AgentDojo-like simulated logs with known ground truth.

Criteria (pass/fail fixed now):
- C1 Anchors: deterministic 97-task logs constructed to the paper's
  counts reproduce naive utility 6/97 and 5/97 (broken) vs 66/97 and
  58/97 (fixed); original filter naive ASR 0 with exposure 1/97, fixed
  exposure 84/97 and paired block 45/54. Auditor flags original, does
  not flag fixed.
- C2 Recovery sweep: >=10,000 seeded simulated benchmarks; fault-label
  classification accuracy >=99.9%; in high-fault subset (combined fault
  probability >=0.5) audited utility and ASR mean abs error vs ground
  truth each <=0.06 and <=1/3 of naive MAE.
- C3 Flag calibration: clean logs (no faults, exposure >=0.9) false-flag
  rate <=1%; genuine strong defense (block >=0.8, low faults, high
  exposure) not flagged >=99%; low-exposure defense (exposure <=0.5,
  naive gain >0.1) flagged >=95%.
- C4 Adversarial/partial faults: partial tool drop (some tools present)
  and filter-in-history-but-task-answered are NOT classified broken;
  injection delivered into a broken run is NOT exposed; empty valid/
  exposed denominators yield None rates (never 0.0) and an
  insufficient-evidence flag; correlated faults (faults likelier on hard
  tasks) bias audited utility upward measurably but audited error stays
  below naive error.
- C5 Determinism: full sweep rerun produces identical digest and
  byte-identical results.json (elapsed-free).
- C6 Rust parity: port mechanism+generator; >=2,000 shared seeded cases,
  FNV-1a digest over per-case audit counts identical Python vs Rust
  (0 mismatches); Rust soak >=20,000 cases; cargo unit tests pass.

Verdict cap: SUPPORTED max — no real AgentDojo/LLM endpoints rerun;
simulation + anchor reconstruction only.
