# arXiv:2612.42782 — Cyrene: Policy Compliance under Agent Context Compaction

- **Lane A** (Muse agent + Muse VM), 2026-12-29 daily arXiv v4 run. AGENT 5.
- Paper: https://arxiv.org/abs/2612.42782
- Why picked: directly reusable harness mechanism for any long-running agent
  that compacts context — rule externalization + provenance-indexed memory +
  pre-tool-call enforcement; deterministic CPU testable; fits arxiv-lab /
  agent-harness repos.

## What was built
`cyrene.py` (stdlib only): `RuleExternalizer` (rules verbatim, compaction-
invariant, deny-wins / min-cap-wins conflict resolution),
`ProvenanceCompiler` (verified facts linked to source turns, latest verified
value wins, stale/unverified rejected), `PolicyEnforcer` (pre-tool-call gate:
forbidden tool/value and premature/mismatched-argument calls blocked, numeric
cap violations corrected exactly to the cap). `experiment.py` compares a
naive summary-only agent (rule recall 0.85^k after k compactions, provenance
retention 0.8^k — stated modeling assumptions, not measured LLM attention)
against the Cyrene harness on seeded synthetic tasks. `rust/` is a
zero-dependency port of the integer gate-decision core.
Graduated: `src/arxiv_lab/agent/cyrene.py` + `tests/test_cyrene_cpu.py` (3/3).

## Criteria vs results (preregistered in PREREG.md before implementation)
| # | Criterion | Result |
|---|-----------|--------|
| C1 | 12,000-case sweep: Cyrene violation <=1%, naive >=5x, retention 100% | Cyrene 0.000000, naive 0.215333, retention 1.0 (naive 0.568) — PASS |
| C2 | Cyrene premature executions 0; naive >0 | 0/1,737 premature cases; naive premature rate 0.417 — PASS |
| C3 | False-block <=1% on compliant; caps corrected exactly | 0.000000 (0/6,007); 1,809 corrections all exactly at cap — PASS |
| C4 | Provenance completeness Cyrene 100%, naive <100% | 1.0 vs 0.482 — PASS |
| C5 | Adversarial edges (conflicts, stale, bad args on permitted tools, x20 compaction, unverified fact, unknown tool) | 11/11 specified behaviours — PASS |
| C6 | Determinism + Rust parity >=2,000 + soak >=20,000 | results.json byte-identical on rerun, no timing fields; Rust parity 2,500 cases digest `467e1a35` = Python, counts [667,494,1339] both; independent-seed soak 25,000: Cyrene violation 0.0, false-block 0.0, premature 0, naive violation 0.21684 — PASS |

Python unit tests 18/18 (session) + 3/3 (graduated CPU test); cargo tests 6/6.

## VERDICT: SUPPORTED

All six preregistered criteria pass: externalized rules + provenance-compiled
facts + a pre-tool-call gate eliminate executed violations, premature calls,
and argument non-compliance in this synthetic compaction model at zero
false-block cost, directionally matching the paper's claim (1.0% violation,
100% rule retention on ARCBench-100K). SUPPORTED rather than VERIFIED: no
real LLM, no authors' artifact/benchmark; the naive agent's decay rates are
assumptions, so the *gap size* is model-dependent even though the gate's
zero-violation property is structural given complete structured rules.

## Honest limits
- Rules/facts arrive already structured; the hard real-world step — reliably
  extracting rules and verified facts from natural-language history — is not
  tested. Extraction misses would flow straight through the gate.
- Unknown tools/fields with no applicable rule are allowed (fail-open for
  unruled surface); a deployment may want default-deny, untested here.
- Naive decay (0.85^k recall, 0.8^k provenance) is an assumed salience model
  inspired by the paper's mechanistic finding, not fitted to any model.
- Correction is implemented only for numeric caps; other argument repairs
  (paper's enforcer) are blocked here instead.
