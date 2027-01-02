# Preregistration — arXiv:2612.48936 ProtoGuard (Lane B)

Written BEFORE implementation, 2027-01-02.

Paper claim (abstract): workflow graphs + structural/IO type checks do not
ensure interaction safety (deadlock, decisions not propagating, premature
action). ProtoGuard specifies multi-agent interactions as formal protocols
(multiparty session types): an LLM drafts a global protocol, it is
checked/refined for formal validity, role-specific contracts govern execution,
and deterministic monitoring with pre-delivery gating + protocol-aware
scheduling preserves the validated guarantees by construction. Reported:
goal completion (GCR) 4.1% skills-only -> 98.9% full system, delivered
protocol violations eliminated, time 249.6s -> 47.6s, token cost -91.5%,
external baselines <= 22.6% GCR.

## Operationalization (bounded, no live LLM / no benchmark)

Global protocol = finite-state multiparty interaction: roles, message types,
transitions `(src, sender, receiver, msg, kind, dst)` with kind in
{normal, decision, action}. Static validator + role-contract projection +
deterministic runtime monitor with pre-delivery gating + protocol-aware
scheduling. Multi-agent task completion is SIMULATED with seeded agent
deviation rates (skills-only/unmonitored vs monitored); simulation numbers
are directional mechanism checks, NOT a benchmark reproduction. Verdict cap:
SUPPORTED (no live LLM, no paper benchmark).

## Criteria

- C1 Validator soundness/completeness on seeded defects: each defect class
  (deadlock, unreachable state, non-deterministic/conflicting transition,
  premature action / decision-not-propagated, bad endpoint/self-message,
  no terminal, terminal-with-outgoing, empty protocol) is detected in
  >= 99% of >= 400 seeded instances per class, and >= 500 valid-by-construction
  protocols yield zero false positives (defect mask == 0).
- C2 Monitor guarantee: over >= 10,000 randomized deviation runs (seeded
  wrong/premature/duplicate proposals), delivered protocol violations are
  EXACTLY 0, blocked proposals > 0, and the same proposal streams delivered
  unmonitored produce > 0 violations in a majority of runs.
- C3 Directional completion/token effect (simulation): at deviation rates
  0.05/0.15/0.30, monitored goal completion >= unmonitored completion at
  every rate and strictly greater at 0.15 and 0.30; monitored mean tokens
  per completed task < unmonitored at every rate. (Token model stated in
  code/README; this checks direction under stated assumptions only.)
- C4 Role-contract projection + scheduling: projection reconstructs every
  transition exactly once per involved role (union over roles == transition
  set, send/recv directions correct); protocol-aware scheduling polls
  strictly fewer agents than naive round-robin polling over the simulated
  tasks (>= 50% fewer polls with >= 3 roles).
- C5 Edge cases: empty protocol, single terminal state (immediately
  complete, valid), self-loop with exit to terminal (valid), self-loop
  with no exit (deadlock/no-terminal defect), duplicate identical
  transition (non-determinism defect), action by a role that never
  received the decision (premature), monitor at terminal blocks everything,
  monitor state unchanged after a blocked proposal.
- C6 Determinism + Rust parity: experiment rerun byte-identical
  `results.json` (no elapsed fields); Rust zero-dependency port passes
  `cargo test` in the Antigravity VM and matches Python on >= 2,000
  generated cases (FNV-1a digest over validator masks + monitor outcomes,
  0 mismatches). VM vs local `results.json` byte-identical.

## Failure handling

Any criterion missed is reported as missed; verdict follows the controlled
vocabulary. If the Antigravity VM leg blocks after one daemon restart, the
mechanism still runs locally and the VM leg is recorded BLOCKED with
evidence (verdict still capped at SUPPORTED).
