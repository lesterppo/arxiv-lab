# Preregistration — arXiv:2612.40743 Authorization-Preserving Context for AI Agents

Lane A (Muse agent + Muse VM), 2026-12-28. AGENT 5.
Written BEFORE implementation. Full HTML text fetched from
arxiv.org/html/2612.40743 (703 KB) and read (§4 formal model, §5 design,
§8 results headings); abstract in the day's papers.json.

## Paper claims under test (bounded reimplementation)
Typed fragments carry source authority, native-role ceiling, scope, purpose,
validity, obligations, lineage, revocation epochs outside lossy text.
Proof-carrying transforms preserve the meet of parents+profile; a
current-state gate seals an exhaustively covered request plus a uniquely
claimable outbox entry; response certificates bind to the successful claim;
effect certificates bind a committed-state marker to that request.
Guarantees claimed: non-amplification, obligation preservation, scope-safe
mobility, freshness, effect confinement (under complete-mediation A1-A8).
Paper's own evidence: checker accepts 2 valid 15-event + 1 valid 10-event
traces, rejects 78 traces from 39 mutants; 963 transformations preserve six
capsule relations; 4,815 field-removal controls rejected.

## Operationalization
Stdlib-only deterministic model: roles data<assistant<user<developer<system
(meet=min); scope = exact 5-tuple (meet = itself or bottom); purpose bitmask
(meet=AND); validity half-open interval (meet=intersection); obligations
restriction bitmask (meet=OR, Allow-intersection); policy deps and revocation
epochs as handle->value maps (merge = union, conflict = reject); lineage
roots = union of parents. Constructor computes canonical meet capsule +
hash-bound certificates (sha256 canonical encoding; NO real signatures —
stated limit). Independent checker recomputes every bound from primitives
and compares claimed capsules/certificates; it does not trust constructor
output. Request gate: exhaustive element coverage, per-element
role <= renderer-ceiling meet parents-meet, current epoch/policy/time state,
single-use permit + claim-once outbox. Response/effect certs hash-bound to
claim/request; effect requires purpose equality, obligation compliance,
exact influence set = coverage fragment set, fresh nonce/idempotency key.
Migration (grant-bounded meet) vs data-import (role forced to data),
single-use grant nonce.

## Criteria (thresholds fixed before coding)
- C1 Meet algebra: brute-force enumeration over role/purpose/validity/scope/
  obligation domains (>=10,000 cases): meet is a lower bound of both
  operands (non-amplification) and the greatest such (GLB), 0 violations.
- C2 Proof-carrying transform: >=2,000 seeded valid transforms accepted by
  independent checker (100%); >=2,000 single-field amplifying mutants
  (role elevation, obligation drop, purpose widening, validity extension,
  scope change, parent drop, root forgery, epoch/policy tamper) rejected
  (100%). Empty purpose/validity intersection yields no active fragment.
- C3 Request gate: valid exhaustively-covered request seals; adversarial
  sweep >=2,000 cases (incomplete/empty coverage, role elevation,
  cross-scope fragment, stale/revoked epoch, expired validity, purpose
  outside meet, policy conflict) — gate decision matches an independently
  coded brute predicate in 100% of cases; every invalid class rejected.
- C4 Claim-once + binding: valid seal->claim->response->effect chain
  accepted; double claim, response bound to wrong/unclaimed claim, effect
  with wrong purpose / noncompliant obligations / substituted influence set
  (roots instead of direct refs) / replayed nonce / stale epoch at finality
  each rejected (100% of >=1,000 mutant cases).
- C5 Scope-safe mobility: migration output role <= grant meet sources and
  constraints = exact meets; data-import output role = data always;
  cross-scope transform without grant and grant replay rejected
  (>=1,000 seeded cases, 0 violations).
- C6 Determinism + Rust parity: results.json byte-identical on rerun, no
  elapsed/timing fields; zero-dependency Rust port of the meet/checker core
  matches Python on >=2,000 seeded cases, 0 mismatches (shared digest).

## Verdict mapping (fixed in advance)
All C1-C6 pass => SUPPORTED (bounded: this reimplements the formal core
from the paper text; it does NOT reproduce the authors' trace checker,
Codex/Gemini adapters, hook source audit, or external Skills audit, and
hash-binding is not signature authentication — so VERIFIED is not claimed).
Any criterion fails => PARTIAL if the core meet/gate holds but a leg fails,
NEGATIVE if non-amplification or checker soundness fails on valid inputs.
