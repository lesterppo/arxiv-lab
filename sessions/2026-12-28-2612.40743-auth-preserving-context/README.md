# arXiv:2612.40743 — Authorization-Preserving Context for AI Agents

- **Lane A** (Muse agent + Muse VM), 2026-12-28 daily arXiv v4 run.
- AGENT 5. Paper: https://arxiv.org/abs/2612.40743 (full HTML text fetched
  and read, §4 formal model / §5 design; abstract from the day's screen).
- Why picked: directly reusable harness mechanism — typed context fragments
  with authority metadata outside lossy text, meet-preserving transforms,
  exhaustive request-coverage gate, claim-once outbox, bound response/effect
  certificates. Fits arxiv-lab / agent-harness repos; fully testable on CPU
  with an independent checker and adversarial mutants, mirroring the paper's
  own mutant-rejection evaluation style.

## What was built
`auth_context.py` (stdlib only, deterministic): roles
data<assistant<user<developer<system (meet=min), exact scope meet
(itself-or-bottom), purpose bitmask (AND), half-open validity
(intersection), obligations restriction bitmask (OR = Allow-intersection),
policy/revocation-epoch handle maps (merge, conflict=reject), lineage roots
= union. Proof-carrying `transform` (monitor computes the capsule) +
independent `check_transform` recomputing bounds from primitives (narrowing
allowed; obligations/policy/epochs/roots/parents/scope exact).
`seal_request` current-state gate: exhaustive element coverage, per-element
role <= renderer-ceiling meet parents-meet, purpose/validity/epoch/policy
currency, single-use permit, claim-once outbox (`PENDING -> CLAIMED` only).
Response certificate binds cert+claim; effect authorization requires purpose
equality, obligation compliance, exact influence set = coverage refs,
freshness at finality, single-use nonce/idempotency. Migration via
single-use grant (exact meets); data-import forces role=data.
`experiment.py` runs PREREG C1–C6; `test_auth_context.py` unit tests;
`rust/` zero-dependency port of the meet/checker core.
Graduated (SUPPORTED): `src/arxiv_lab/agent/auth_context.py` +
`tests/test_auth_context_cpu.py` (32/32).

## Criteria vs results (preregistered in PREREG.md before implementation)
| # | Criterion | Result |
|---|-----------|--------|
| C1 | Meet algebra GLB/non-amplification, >=10,000 brute-force cases, 0 violations | 11,726 cases, 0 violations — PASS |
| C2 | Transform checker: >=2,000 valid accepted 100%, >=2,000 amplifying mutants rejected 100% | 2,500/2,500 accepted; 2,500/2,500 mutants rejected (role elevation, obligation drop, purpose tamper, validity extension, cross-scope, parent drop, root forgery, epoch/policy tamper, generation change; digests resealed); 400/400 empty-intersection rejected — PASS |
| C3 | Request gate vs independent brute predicate, >=2,000 adversarial cases, 100% agreement | 3,000 cases, 3,000 agree; 510 sealed (all defect-free), 10 defect classes all rejected — PASS |
| C4 | Claim-once + response/effect binding, >=1,000 mutants rejected 100% | 1,200/1,200 valid chains accepted; 1,200/1,200 mutants rejected (double claim, wrong/unclaimed claim, purpose swap, obligation breach, influence substitution/subset, nonce/idem replay, stale epoch, expired finality, marker forgery) — PASS |
| C5 | Scope-safe mobility, >=1,000 cases, 0 violations | 1,500 cases, 0 violations; grant replay 1,500/1,500 rejected; data-import role=data 1,500/1,500; cross-scope transform without grant inadmissible — PASS |
| C6 | Determinism + Rust parity >=2,000, 0 mismatches | results.json byte-identical on rerun, no timing fields; Rust parity 2,500 cases, 0 mismatches, digest `98dc7360…b1a3`; cargo tests 4/4 incl. 10,000-case sweep — PASS |

Python unit tests: 32/32 (session + graduated CPU test).

## VERDICT: SUPPORTED

All six preregistered criteria pass: the formal core (meet
non-amplification, obligation preservation, exhaustive-coverage gate with
current-state checks, claim-once outbox, certificate binding, scope-safe
mobility) reproduces exactly under independent checking and adversarial
mutation at larger scale than the paper's reported 39 mutants / 78 rejected
traces. SUPPORTED rather than VERIFIED because this is a bounded
reimplementation from the paper text, not the authors' artifact.

## Honest limits
- Hash-binding (sha256 canonical encoding) stands in for signatures: mutant
  digests were deliberately resealed so the *semantic* checker is what is
  tested; there is no authentication of issuers here. The paper's A1–A8
  assumptions (complete mediation, authenticated metadata, linearizable
  state, etc.) are assumed, not established.
- Not reproduced: authors' trace checker (2×15-event + 1×10-event valid
  traces), Codex/Gemini CLI adapters and 30-hook source audit, external
  Skills closure audit (963 transformations / 4,815 field-removal controls),
  checkpoint/resume fences, projector non-interference (full model), and
  any provider/network behavior. Claim-once is an application-level state
  transition, not a network-send observation — same boundary the paper
  states.
- Obligations are a restriction bitmask, not correlated predicates over
  episodes; policy deps are exact-version maps, not a compatibility
  registry. Rust leg ports the meet/checker core only (gate/outbox/effect
  are Python-only); parity covers that core.
