# Preregistration — arXiv:2612.45906 HistBound (Lane B, 2026-12-30)

Paper: "HistBound: Checking and Enforcing Authorization History Scopes
for Persistent LLM Agents". AGENT 5 (assigned). Full text read at
arxiv.org/html/2612.45906; anchors below are from the paper, not only
the abstract.

Lane: B — Muse agent authors locally, Antigravity remote VM executes
(ds_remote.py --bash, base64-wrapped batched scripts; no DeepSeek
tokens, no Gemini message into the remote conversation). Independent
local re-run after VM run; results.json must match byte-identical
VM vs local. Quota (agy usage) checked before/after, must be unchanged.

Paper anchors used:
- Fragmentation example (Sec. II-B): grant budget 100, Task A spends 60,
  Task B under same grant in a new session spending 60 must be DENIED;
  task/session keying forgets and allows.
- Coupling example (Sec. II-B): task-local disclosure restriction;
  Task A reads protected data, unrelated Task B (same principal) must
  still be allowed to disclose; principal keying falsely denies.
- PersistAuthBench (Sec. V-A/V-C): 2,304 episodes, 4 monitor families
  (co-occurrence, ordering, budget, consumption), 7 fixed-key
  projections, 16,128 evaluations; session keys -> 1,152 false allows,
  principal/delegation keys -> 960 false denials each, fixed keys total
  3,456 false allows + 5,760 false denials; HistBound matches the
  full-history oracle on all 2,304 episodes.
- Compiler (Table V): 160/160 structural contradictions REJECT,
  88/88 evidence-deficient UNRESOLVED, 40/40 consistent-correct ACCEPT,
  24/24 coherent wrong-business-scope ACCEPT structurally (domain
  invariants evaluated separately; Table VI C5: domain check rejects).
- Runtime (Table IV, Sec. V-B): same owner new runtime ID runtime-local
  80/80 unsafe commits vs HistBound 0/80; new owner shared channel
  valid commits 80/280 vs 280/280; handle tampering 10/10 budget
  bypasses and retry-with-new-request-ID 10/10 duplicate effects under
  naive bindings, 0 under HistBound (canonical effect IDs + receipts).
- Properties: Session-Partition Invariance (SPI), Continuity-Scope
  Isolation (CSI), owner-to-key correspondence.

Implementation scope: stdlib-only model of the mechanism — policies with
declared logical history owner (principal/grant/task/approval), four
monitor families, fixed-key bindings (session/principal/task/grant)
vs HistBound per-policy owner binding vs an independently coded
full-history oracle (replay filtered to the declared owner); a
three-valued contract checker (structural + domain-invariant);
a transactional gate (canonical-effect-ID dedup on retry, authenticated
identity derivation ignoring client-supplied history handles, atomic
reservation against concurrent overspend, handoff continuity).
Not reproduced: native SDK lifecycles, MCP transport, LLM workloads,
provider receipts, relational-immutability extraction, real deployments.
Verdict therefore capped at SUPPORTED.

Criteria (written before implementation):
- C1 Paper anchors exact: both Sec. II-B examples decide as above under
  HistBound/oracle, and the naive bindings err in the stated direction.
- C2 Sweep: >=10,000 seeded multi-session/handoff episodes across the
  4 families; HistBound 0 false allows AND 0 false denials vs oracle;
  session-keyed false allows >=100; principal-keyed false denials
  >=100; every fixed-key binding (session/principal/task/grant) has
  >0 total oracle mismatches.
- C3 SPI/CSI: on >=2,000 seeded traces, random session repartitioning
  changes 0 HistBound decisions (SPI) and merging distinct owners onto
  one shared channel/session changes 0 decisions (CSI); session-keyed
  binding changes >0 decisions under repartitioning (control).
- C4 Checker: >=300 seeded contracts — structural contradictions 100%
  REJECT, evidence-deficient 100% UNRESOLVED, coherent correct-scope
  100% ACCEPT, coherent wrong-business-scope 100% ACCEPT by structural
  check alone and 100% REJECT once domain invariants are applied.
- C5 Transactional gate adversarial: >=1,000 seeded trials each —
  retry with new request ID / same canonical effect ID: 0 double
  commits and 0 double budget charges; client handle tampering
  (aliasing another owner's history handle): 0 bypasses; concurrent
  reservations whose sum exceeds the grant budget: 0 overspends;
  worker handoff (session+worker change, same grant): cumulative limit
  still enforced (0 unauthorized permits).
- C6 Rust parity + VM/local identity: zero-dep Rust port, cargo test
  in VM, >=20,000-case soak, Python-vs-Rust parity on >=2,000 shared
  seeded cases via FNV-1a decision digest, 0 mismatches;
  results.json byte-identical between VM run and local re-run.

Verdict scale: VERIFIED / SUPPORTED (cap here, real SDK/MCP/LLM legs
not reproduced) / PARTIAL / NEGATIVE / INCONCLUSIVE / BLOCKED.
Honest-limit note preregistered: the oracle is defined by the declared
owner (as in the paper), so C2 measures consequences of key selection
plus gate/checker behaviour, not discovery of the correct owner.
