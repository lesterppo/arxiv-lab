# ProtoGuard — arXiv:2612.48936 (Lane B, 2027-01-02)

**Paper:** "ProtoGuard: Safe and Token-Efficient LLM Agent Interaction
Through Formal Protocols" — https://arxiv.org/abs/2612.48936
AGENT 5 / TUNE 1. Why picked: directly reusable multi-agent harness
mechanism (formal protocol validation + deterministic runtime gating);
fits arxiv-lab agent library.

**Claim tested:** workflow graphs + structural/IO checks do not ensure
interaction safety (deadlock, decisions not propagating, premature
action); specifying interactions as formal protocols (multiparty session
types), validating them, projecting role contracts, and enforcing them
with deterministic monitoring / pre-delivery gating + protocol-aware
scheduling preserves safety by construction (paper: GCR 4.1% skills-only
-> 98.9%, delivered violations eliminated, time 249.6s -> 47.6s, token
cost -91.5%).

## What was built

- `protoguard.py` (stdlib): global protocol as finite-state multiparty
  interaction `(src, sender, receiver, msg, kind, dst)`, kind in
  {normal, decision, action}; static validator (empty, deadlock,
  unreachable, non-deterministic/conflicting label, premature action =
  action reachable on a path where the actor never received a decision,
  bad endpoint/self-message, no terminal, terminal-with-outgoing);
  role-contract projection; deterministic `Monitor` with pre-delivery
  gating (out-of-protocol proposals blocked, state unchanged);
  protocol-aware enabled-sender scheduling.
- `experiment.py`: seeded validator sweep, 12,000-run monitor soak,
  skills-only vs monitored task-completion SIMULATION (stated token /
  derailment assumptions in code and `results.json`), projection check,
  2,500-case parity digest. Deterministic, elapsed-free `results.json`.
- `rust/`: zero-dependency port of validator + monitor, cargo tests,
  parity binary.

## Provenance (Lane B)

Authored locally; executed in the Antigravity VM via bash-mode dispatch
(direct, no model): tarball transferred in 5 base64 chunks, sha256
verified in VM (`7dfdea48...`, matches local), Python tests + experiment
+ `cargo test --release` + parity binary run in VM; `results.json`
fetched back base64 and sha256-verified. Independent local re-run:
**VM vs local `results.json` byte-identical** (sha256 `6ad03ff6...`,
3,015 bytes). Gemini weekly quota 100% remaining before and after
(bash mode spends no quota). One earlier single-dispatch 14 KB transfer
timed out on the typed channel and wedged the daemon; daemon restarted
once, chunked transfer then succeeded — no result came from the failed
attempt.

## Criteria vs results (preregistered in PREREG.md)

- C1 Validator: 8 defect classes x 400 seeded = 400/400 caught each
  (3,200/3,200); 500 valid-by-construction protocols, **0 false
  positives**. PASS
- C2 Monitor: 12,000 randomized deviation runs (5–40% deviant
  proposals), **delivered violations exactly 0**, 24,597 proposals
  blocked, 8,802/12,000 runs contained a would-be violation, all
  12,000 completed. PASS
- C3 Simulation direction (2,000 tasks/arm/rate; NOT a benchmark
  reproduction): monitored GCR 100% at deviation 5%/15%/30% vs
  unmonitored 84.7% / 58.8% / 29.3%; tokens per completed task
  monitored 1,369 / 1,528 / 1,855 vs unmonitored 7,330 / 10,230 /
  19,595. Direction matches the paper at every rate. PASS (under the
  stated assumptions: skill context 900 vs contract 150 tokens/attempt,
  delivered violation irrecoverable w.p. 1/2 else 2 repair attempts;
  monitored ceiling is partly by construction of the attempt budget).
- C4 Projection exact on 500/500 protocols (union of role contracts ==
  transition set, directions correct); protocol-aware scheduling polls
  1 enabled sender/attempt vs >= 3 naive (15,281 vs >= 45,843 polls at
  15% deviation, >= 67% fewer). PASS
- C5 Edge cases in `test_protoguard.py`: empty protocol, single
  terminal (valid), self-loop with/without exit, duplicate identical
  transition, decision-skipping branch, terminal blocks all, state
  unchanged after block. Python **3,428 checks pass** (VM and local).
  PASS
- C6 Determinism: local rerun byte-identical; VM vs local
  `results.json` byte-identical; Rust **4/4 cargo tests** in VM (and
  locally), parity **2,500 cases, FNV-1a digest
  12203762903674940746 both sides, 0 mismatches**. PASS

## Verdict: SUPPORTED

The mechanism reproduces directionally at bounded scale: validated
protocols + deterministic pre-delivery gating eliminate delivered
violations exactly (0/12,000 runs) and the validator catches every
seeded interaction-safety defect class with no false positives, with
simulated completion/token gains in the paper's direction.

## Honest limits

- No live LLM, no paper benchmark, no LLM-drafted protocol or
  refinement loop: GCR/time/token numbers here are a seeded simulation
  under stated assumptions, not comparable to the paper's
  4.1% -> 98.9% / -91.5%. Verdict capped at SUPPORTED for this reason.
- Protocol model is a finite-state subset of multiparty session types
  (no payload types, recursion, delegation, or liveness beyond
  deadlock/terminal checks); premature-action check is path-based
  decision-receipt, not full session-type projection soundness.
- Monitor guarantee is by construction (only in-protocol messages are
  delivered); the empirical content is that blocked agents still
  complete under retry, and that validation catches the defect classes
  before runtime. Liveness under an agent that never proposes the
  enabled message is not guaranteed (attempt budget).
- Graduated to `src/arxiv_lab/agent/protoguard.py` +
  `tests/test_protoguard_cpu.py` (2,011 checks pass).
