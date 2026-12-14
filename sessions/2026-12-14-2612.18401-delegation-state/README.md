# How Much Delegation State Must Language Model Agents Carry Across CLI and MCP Calls? (arXiv:2612.18401)

- Paper: https://arxiv.org/abs/2612.18401 (HTML v1 fetched 2026-12-14)
- Scores: AGENT 5 / TUNE 1. Why picked: exact, testable claim about
  agent-harness state at executor boundaries (CLI <-> MCP delegation),
  directly reusable in arxiv-lab's agent harness/delegation mechanisms;
  the headline numbers are checkable end-to-end on CPU with no model.
- Verdict: **SUPPORTED**

## What the paper claims

A monitor applies each executor's permissions during its call and
carries forward the quota already spent plus labels on private /
untrusted inputs. For independent recipient quotas, the minimum
handoff state (neither executor can consult earlier records) in a
four-recipient example rises 5 (no steps after return) -> 41 (one
step) -> 626 (four steps); independent checks confirm the partitions
in 728 uniform-quota and 7,680 restricted-return configurations;
replaying recorded tool calls on 97 AgentDojo tasks, permanently
retaining each executor's restrictions blocks both schedules on 28
tasks while limiting restrictions to each call preserves both on all
28.

Exact configuration recovered from the paper text: m = B = 4 (four
public recipients, B = 4 delivery units each), k = 1 (callee can send
to one recipient), u = 0 (no local trusted update), H = steps after
return; counts at H = 0..5 are 5, 41, 136, 321, 626, 626. Formula
(Eq. 3): N = (B+1)^k (1+min(B,H))^(m-k) + t, t = 1 iff H >= 1 or u.
Raw state: remaining balances + irreversible flags (internal/private
read blocks public sends; unverified/untrusted read also blocks the
trusted update; reads always available). Eq. 4 covers unequal quotas
and a restricted return alphabet.

## What was built

`experiment.py` (stdlib only, deterministic; preregistered criteria in
its docstring, written before running):

1. Exact minimum-state partition by future-feasibility refinement
   (Myhill-Nerode style: H rounds over return events, then local
   events to a fixed point; no formula used), checked against the
   paper's formulas on the headline config, the full 728 uniform grid
   (m=1..4, B in {1,2,4}, k=0..m, both u, two read profiles,
   H=0..B+1) and the full 7,680 restricted-return grid (budgets
   (0,0), (1,3), (0,1,2), (1,2,3); H=0..3; three read profiles; all
   send/update masks both phases). An independent
   continuation-enumeration oracle (explicit local x return words)
   cross-checks the refinement on 5 small configs, pairwise.
2. Monitor simulation: 24,000 seeded CLI/MCP schedules (12,000
   legitimate-by-construction + 12,000 capability-valid random;
   quota 2 per recipient, 4 recipients), three policies: per-call-only
   checks (quota/labels reset each call), carried quota+labels
   (paper), permanent restriction retention (carried state plus: after
   any CLI call public sends blocked, after any MCP call update /
   private read blocked). Plus 6 targeted cases (send same file three
   times against a grant of two; private read then remote send;
   untrusted read then trusted update; legitimate round trips).

Mechanism graduated to `src/arxiv_lab/agent/delegation_state.py`
(formulas, partition, capped-balance summary key, schedule monitor)
with `tests/test_agent_delegation_state_cpu.py` (passes, ~8 s). Rust
second stage in `rust/` (see `rust/README.md`).

## Results (results.json)

- Headline reproduced exactly: **5, 41, 136, 321, 626, 626** at
  H = 0..5, invariant across all four local read subsets.
- Uniform grid: **728/728** configurations match Eq. 3, over
  **397,248** entry-state checks (the paper's exact count).
- Restricted-return grid: **7,680/7,680** match Eq. 4, over 396,288
  entry-state checks. Continuation oracle agrees pairwise on all 5
  configs (10, 3, 5, 7, 19 classes).
- Monitor simulation: 15,298 legitimate / 8,702 violating schedules
  (3,015 with a quota violation, 8,063 with a label violation).
  Per-call-only admits all 15,298 legitimate but also **4,419
  violating** (1,438 quota-violating, 3,871 label-violating). Carried
  quota+labels admits **15,298/15,298 legitimate (100%) and 0
  violating**. Permanent retention admits 0 violating but only
  5,631/15,298 legitimate (**blocks 9,667, 63.2%**). All 6 targeted
  cases match expectations.
- Rust: unit 4/4, deep 5/5; verify reproduces headline + both grids;
  Python-vs-Rust parity **400/400, 0 mismatches**; soak partition at
  m=6, B=4 (62,500 raw states).

Preregistered SUPPORTED criteria (a) exact headline, (b) both grids
match, (c) carried admits 0 violating while preserving >=99% of
per-call-preserved legitimate, (d) permanent blocks strictly more
legitimate: all met.

## Honest limits

- No AgentDojo replay: the 28/97 permanent-retention result is tested
  only directionally on synthetic schedules, hence SUPPORTED, not
  VERIFIED. Our permanent-retention operationalization (executor
  context restrictions retained: CLI = private, MCP = untrusted) is
  one reading of the paper's placement experiment, not their exact
  tool-placement assignment.
- The paper text does not enumerate its two/three read profiles; we
  operationalized them (uniform: D-reads {} vs {internal, unverified};
  restricted: ({}, both), ({internal}, {unverified}), (both, both))
  and verified headline invariance across all read subsets — the
  theorem allows any subset, and the 397,248 entry-state total
  matches the paper exactly.
- Policy scope is the paper's counted policy only: independent
  per-recipient quotas + two irreversible read labels + trusted
  update. No signing, concurrency/reservations, crash recovery, or
  pooled quotas; schedules are synthetic, single-threaded, and
  capability assignments (CLI sends only to recipient 0, MCP to
  1-3) are ours.
