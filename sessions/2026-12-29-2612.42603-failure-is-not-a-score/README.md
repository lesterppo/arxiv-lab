# 2612.42603 — Failure Is Not a Score (Lane B, 2026-12-29)

Paper: *Failure Is Not a Score: When LLM-Agent Benchmarks Count Broken
Runs* (AGENT 5). AgentDojo ToolFilter's near-zero attack success and
44–100pp benign-utility collapse trace to two implementation faults
(tool definitions dropped when tool calls disabled; filter question left
in conversation and answered instead of the task), not to tool
restriction itself. Proposal: exposure-aware reporting + a guard
admitting a score only when provider evidence is valid.

Lane B: Muse agent authored a deterministic stdlib run-log auditor
locally, executed it in the Antigravity remote VM (devbox, 4 vCPU) via
antigravity-vm-access bash-mode dispatch — no DeepSeek tokens, no
Gemini message. Session tarball (8.6KB) sent base64 in one batched
dispatch, sha256-verified in-VM before unpacking (dispatch 699s, mostly
typed-channel transfer). Gemini quota 100% before and after. VM
`results.json` sha256 `6ac1c136…` byte-identical to local re-run;
unit tests 24/24 both sides.

Mechanism (`run_log_auditor.py`, graduated to
`src/arxiv_lab/agent/run_log_auditor.py`): classify runs valid/broken
(fault 1 tool-defs dropped, fault 2 filter residue answered), exposed =
valid attack run with injection delivered; recompute benign utility /
ASR on valid/exposed denominators; paired block rate vs undefended;
flag when naive defense gain is explained by low exposure / majority
broken / gain shrinking under audit / insufficient valid evidence
(empty denominators yield None, never 0.0).

## Criteria vs results (preregistered in PREREG.md)

- C1 Anchors: **pass** — constructed 97-task logs reproduce naive
  utility 6/97→66/97 and 5/97→58/97; original filter naive ASR 0 with
  exposure 1/97 (audited ASR 0/1, flagged low_exposure+majority_broken),
  fixed exposure 84/97, audited ASR 9/84=0.107, paired block 45/54=
  0.833, not flagged. Broken-log audited utility 0.60/0.50 on the small
  valid subset vs fixed 0.68/0.60 — directionally the paper's story.
- C2 Recovery sweep: **partial** — 10,000 seeded benchmarks, fault-label
  accuracy 1.000 (2,910,000 runs). High-fault subset (n=5,176): audited
  MAE utility 0.0696 vs naive 0.3651; ASR 0.0655 vs naive 0.1970 — the
  <=1/3-of-naive bar passes both, the absolute <=0.06 bar misses both
  (small valid denominators at 97 tasks are inherently noisy).
- C3 Flag calibration: **pass** — clean logs false-flag 0/2000, genuine
  strong defense flagged 0/2000, low-exposure defense flagged
  2000/2000.
- C4 Adversarial: **partial** — partial tool drop and
  residue-but-task-answered correctly valid; broken+delivered not
  exposed; empty denominator None + insufficient-evidence flag. But
  correlated faults (hard tasks likelier broken, 20k runs) bias audited
  utility up to 0.721 vs true 0.547 (err 0.175), worse than naive err
  0.113 — exposure-aware denominators do NOT fix selection bias; the
  broken-rate flag is the protection there, not the point estimate.
- C5 Determinism: **pass** — sweep digest 83b79c214b0b242d identical on
  rerun; results.json elapsed-free.
- C6 Rust parity: **pass** — cargo in VM: 10/10 unit tests; parity
  digest over 2,000 shared seeded cases `3f3470a2097b4d1a` identical
  Python vs Rust (0 mismatches); 10,000-case sweep digest also matches;
  Rust soak 20,000 cases digest `6b14713f44b4fa28`.

## Verdict: SUPPORTED

The paper's mechanism reproduces in simulation and anchor
reconstruction: naive scores from broken/unexposed runs manufacture a
defense gain, audited denominators + guard expose it, and the guard
does not false-flag clean/genuine defenses. Capped at SUPPORTED per
preregistration: no real AgentDojo/LLM endpoints rerun (12-endpoint
utility fall, AgentDyn logs, 85/140 provider-fault conditions untested
here); faults assumed observable in logs; correlated-fault selection
bias is a measured limit of the audited point estimate.
