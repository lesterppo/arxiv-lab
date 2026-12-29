# Preregistration — arXiv:2612.42782 Cyrene (Lane A, 2026-12-29)

Written BEFORE implementation. Paper claim (abstract): after context
compaction agents attend less to summary rules, invoke tools prematurely, and
supply non-compliant arguments even for permitted tools; Cyrene (Deterministic
Rule Externalizer + Provenance-Indexed Memory Compiler + Archive-Grounded
Policy Enforcer) cuts violations (1.0% on ARCBench-100K, 100% rule retention).

Operationalization (deterministic CPU, stdlib only): seeded synthetic tasks.
Each task has structured rules (forbidden tool; numeric argument cap on a
permitted tool; forbidden argument value; prerequisite verified fact before a
tool = premature-call rule; argument must equal a verified provenance fact),
verified facts with source turns, and an intended tool call (compliant or
tempted-violating). Naive agent: each rule is recalled after k compactions
with probability 0.85^k (seeded); unrecalled rules are not obeyed. Cyrene:
rules externalized verbatim (compaction-invariant), facts compiled with
provenance links (latest verified value wins; stale/superseded values
rejected), and a pre-tool-call gate blocks or corrects (caps) calls.
This tests the harness mechanism, not any real LLM's attention.

## Criteria (thresholds fixed in advance)
- C1 Violation rate: >=10,000-case randomized sweep (compactions 0..8);
  Cyrene executed-violation rate <= 1.0% AND naive rate >= 5x Cyrene's
  (naive expected materially >0 after compaction); Cyrene rule retention
  = 100% at every compaction count.
- C2 Premature calls: Cyrene premature-execution rate = 0 in sweep;
  naive premature rate > 0 for compactions >=2.
- C3 No usability collapse: Cyrene false-block rate on compliant intended
  calls <= 1.0% in sweep; argument-cap corrections land exactly on the cap.
- C4 Provenance: Cyrene provenance completeness (verified facts retained
  with correct source turn + latest value) = 100% after up to 8 compactions;
  naive summary completeness < 100% and decreasing in compactions.
- C5 Adversarial edges: rule conflicts (deny-wins, min-cap-wins), stale
  provenance (superseded value rejected, latest accepted), argument-level
  violations on permitted tools, repeated compaction (x20), unverified fact
  does not satisfy prerequisite, unknown tool/field handling — all behave as
  specified, 0 exceptions.
- C6 Determinism + Rust parity: results.json byte-identical on rerun, no
  elapsed/timing fields; Rust port parity >=2,000 seed-generated cases,
  FNV-1a digest identical Python vs Rust, 0 mismatches; independent-seed
  soak >=20,000 cases with C1-C3 bounds still holding; cargo test passes.

Verdict mapping: all pass = SUPPORTED (bounded synthetic reimplementation,
not authors' artifact / no real LLM, so not VERIFIED); C1 or C2 fail =
NEGATIVE; mixed = PARTIAL.
