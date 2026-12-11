# Multiplicity Amnesia and Paralysis in LLM Data Agents (SignalGuard)

- **Paper**: https://arxiv.org/abs/2612.15333
- **Date**: 2026-12-11 · **Track**: agent · **Scores**: AGENT 5 / TUNE 1
- **Why picked**: directly reusable in a local agent harness — any agent
  running many SQL/subgroup hypotheses needs a multiplicity ledger that
  cannot be forgotten; mechanism is deterministic and CPU-testable with
  known ground truth, mirroring the paper's synthetic-warehouse design.
  Repo fit: `arxiv-lab` mechanism library (graduated module below).

## What was built

`src/arxiv_lab/agent/signalguard.py` (stdlib): append-only
`HypothesisLedger`, Li & Ji (2005) effective-number-of-tests from
correlation eigenvalues, Bonferroni/BH, `certify()` against
alpha/m_eff, Fisher exact. CPU test `tests/test_agent_signalguard_cpu.py`.

`experiment.py`: no LLM in the loop — the mechanism is tested. Synthetic
warehouse n=1500, 8 binary attributes, base rate 0.20; exhaustive search
over all 92 subgroups (singles/pairs/triples), one-sided z-test for
elevated rate. 400 null sessions + 400 planted sessions (subgroup
attr0&attr1 elevated +0.10), fixed seeds. Arms share identical p-values;
only certification differs: naive p<0.05, Bonferroni ledger (0.05/92),
SignalGuard (0.05/m_eff, m_eff≈48.1 Li-Ji), BH q=0.05 without ledger
(generous: sees all p-values), permutation max-z (199 shuffles/session).

## Results

| arm | null any-report | planted recovery | mean reports (planted) |
|---|---|---|---|
| naive | **0.830** | 0.945 | 15.95 |
| bonferroni_ledger | 0.050 | 0.553 | 1.95 |
| **signalguard** | **0.098** | **0.615** | 2.52 |
| bh_no_ledger | 0.063 | 0.620 | 4.32 |
| perm_maxt | 0.048 | 0.555 | 1.87 |

m=92, m_eff mean 48.1, permutation z-threshold mean 3.31. Fisher exact
naive-vs-SignalGuard null sessions p = 8.1e-107.

## Verdict: SUPPORTED

Preregistered criteria met: naive null spurious 0.83 ≥ 0.40, SignalGuard
0.098 ≤ 0.15, recovery 0.615 ≥ Bonferroni 0.553 + 5pp (+6.2pp). Direction
matches the paper (18/28 naive vs 0/28 SignalGuard null; recovery
55.6% vs statistician 13.9%), and the paper's BH finding replicates:
BH-without-ledger is about as safe (0.063) and recovers as much (0.620)
when it can see every p-value — the ledger's value is guaranteeing that
completeness, not the procedure itself.

Honest limits: (1) Li-Ji m_eff under-corrects — SignalGuard family-wise
null rate 9.8% vs nominal 5%; permutation max-z is exact (4.8%) but
recovers no more than Bonferroni here, so correlation adjustment buys
recovery only by spending FWER. The paper's estimator is not named in the
abstract; ours is a documented choice. (2) No LLM/agent behaviour tested —
exhaustive fixed search, not adaptive agent-chosen hypotheses; amnesia/
paralysis as model behaviours are untested here. (3) One effect size, one
warehouse shape; planted subgroup is in the search family by construction.

## Rust second stage

`rust/` port (std only): unit 5/5, deep 4/4 (m_eff bounds sweep 2000,
BH oracle+monotonicity 2000, Fisher vs brute hypergeometric 4096 tables,
1e6-record soak + thread identity), Python-vs-Rust parity 300/300 cases
0 mismatches (numeric comparison; Fisher via Lanczos lgamma, tol 1e-9).
See `rust/README.md`, `rust/results.json`.
