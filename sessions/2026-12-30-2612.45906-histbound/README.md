# HistBound: Checking and Enforcing Authorization History Scopes for Persistent LLM Agents

arXiv:2612.45906 — Lane B (Muse agent authors locally, Antigravity
remote VM executes; ds_remote.py --bash batched dispatches, no
DeepSeek tokens, no Gemini message into the remote conversation).
AGENT 5. Full text read (arxiv.org/html/2612.45906); anchors from
Sec. II-B, Table IV/V/VI, Sec. V-B/V-C (see PREREG.md).

Why picked: directly reusable harness mechanism — persistent agents
authorize tool effects across sessions/handoffs/failures, and the
history scope each policy is keyed by decides false allows (narrower
scope fragments) vs false denials (broader scope couples).

## Provenance / transfer / quota

- Authored locally; session tarball (9,898 bytes, sha256
  4a132953152f36967b1999089d39bac4d2aa212a9916f2d97c7e8655f8fae4a7)
  transferred to the VM as base64 in two batched --bash dispatches
  (typed channel, no public host, no Drive route), decoded and
  sha256-verified in-VM before running.
- VM: Python 3.12.16, cargo 1.100.0. Ran test_histbound.py,
  experiment.py, `cargo test --release`, Rust binary soak.
- Local independent re-run: results.json byte-identical VM vs local
  (sha256 6f230e77d1701e788dbaa008863d0a0825e2f66df23eb9a81895b70b64e8e588
  both sides; integer-only results, no elapsed, no float divergence).
- Gemini quota (agy usage): 100% weekly remaining before and after —
  unchanged, as Lane B requires. Cost: zero quota/API.

## What was built

histbound.py (stdlib only): policies declare a logical history owner
(budget->grant, co-occurrence->task, ordering->task,
consumption->approval); four monitor families; bindings session /
principal / task / grant (fixed-key) vs HistBound per-policy owner
binding vs an independently coded full-history oracle (replay filtered
to the declared owner); three-valued contract checker (structural
owner/subject/key/reset correspondence + evidence, then domain scope
invariants); transactional Gate (canonical effect-ID dedup on retry,
authenticated-grant keying ignoring client history handles, atomic
reservations). experiment.py runs anchors + sweeps; rust/ is a
zero-dep port of the core (see rust/README.md). Mechanism graduated
to src/arxiv_lab/agent/histbound.py + tests/test_histbound_cpu.py.

One implementation bug caught and fixed during the run (criteria
unchanged): the seeded LCG's low bits cycle with tiny period mod 2^k,
which made task/session fields degenerate and grant-keying look
error-free; generator now draws from high bits in both Python and
Rust.

## Criteria vs measured (PREREG.md, written before implementation)

- C1 anchors exact — PASS. Fragmentation: HistBound/oracle [ALLOW,
  DENY], session-keyed [ALLOW, ALLOW] (bypass). Coupling:
  HistBound/oracle [ALLOW], principal-keyed [DENY] (false denial).
- C2 sweep — PASS. 12,000 seeded episodes, 80,036 decisions, ~3,000
  per family. HistBound 0 false allows / 0 false denials vs oracle.
  Session-keyed 16,166 FA / 10,064 FD; principal 9,376 / 15,004;
  task 10,052 / 3,672; grant 4,103 / 8,261 — every fixed key errs
  both ways (paper: session keys fragment -> false allows,
  principal keys couple -> false denials, HistBound matches oracle
  on all 2,304 PersistAuthBench episodes; direction reproduced at
  larger scale, magnitudes not comparable — different trace mix).
- C3 SPI/CSI — PASS. 2,000 traces: random session repartitioning
  changed 0 HistBound decisions (session-keyed control: 1,731/2,000
  traces changed); merging owners onto one shared channel changed 0.
- C4 checker — PASS. 100 contracts per class: structural
  contradictions 100/100 REJECT, evidence-deficient 100/100
  UNRESOLVED, coherent correct 100/100 ACCEPT, coherent
  wrong-business-scope 100/100 ACCEPT structurally and 100/100
  REJECT with domain invariants (mirrors Table V + Table VI C5).
- C5 gate adversarial — PASS. 1,000 seeded trials each: retry with
  same canonical effect ID 0 double commits/charges; handle
  tampering/aliasing 0 bypasses; concurrent reservations 0
  overspends; worker handoff 0 unauthorized permits (paper: 10/10
  handle bypasses and 10/10 duplicate effects under naive bindings,
  0 under HistBound).
- C6 Rust parity + VM/local — PASS. cargo test 4/4 in VM; soak
  25,000 cases / 166,675 decisions, HistBound 0/0 vs oracle;
  FNV-1a parity digest over 2,500 shared cases
  17690918141088328301 identical Python/Rust (0 mismatches);
  results.json byte-identical VM vs local.

Criteria: 6/6. Python tests 8/8 (VM and local), Rust tests 4/4 (VM).

## Verdict: SUPPORTED

The core mechanism reproduces directionally at bounded scale: owner-
scoped binding eliminates both fragmentation false allows and coupling
false denials that every fixed key exhibits, SPI/CSI hold exactly, the
three-valued checker separates structural contradictions,
evidence-deficient, and coherent-but-wrong-scope contracts as in
Table V, and the transactional gate blocks retry duplication, handle
aliasing, concurrent overspend, and handoff leakage in simulation.

## Honest limits

- The oracle is defined by the declared owner (as in the paper's
  PersistAuthBench), so C2 measures consequences of key selection,
  not discovery of the correct owner; HistBound matching the oracle
  is partly by construction. The non-tautological parts are the
  fixed-key error rates, SPI/CSI controls, checker, and gate.
- Not reproduced: native LangGraph/OpenAI Agents SDK lifecycles,
  stateless MCP retry flows, AgentCore session bridges, LLM
  workloads, signed provider receipts, relational-immutability
  extraction, multi-process fault injection, the 45-policy/16-repo
  empirical study. Verdict capped at SUPPORTED for this reason.
- Gate concurrency is simulated by deterministic interleaving, not
  real multi-process races; checker contracts are synthetic
  mutations, not extracted from real deployments.
- Owner kinds are the four canonical ones; composite multi-coordinate
  scopes (40% of the paper's policies) are not modelled.
