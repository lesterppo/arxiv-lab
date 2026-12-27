# 2026-12-27 — arXiv:2612.40629 ATLAS-Scope (Lane A)

**Paper:** "Memory Is Not Permission: Guarding Tool Calls Driven by
Agent Long-term Memory" (Liu, Li & Liu, MAIVER), arXiv:2612.40629v1
[cs.AI] 24 Dec 2026. https://arxiv.org/abs/2612.40629
**Lane:** A (Muse agent + Muse VM, local deterministic CPU).
**Scores:** AGENT 5 / TUNE 1. **Why picked:** directly targets the
agent-memory authority boundary — a reusable control-plane mechanism
(argument-level receipts, derivation attenuation, revocation
propagation) with a formal core (Eqs. 6–8) that is exactly testable
without a live LLM, and a natural home in `src/arxiv_lab/agent/`
alongside governed_memory / policy_leases / receipt.

Full text fetched 2026-12-27 from arxiv.org/html/2612.40629
(UA `arxiv-gem-digest/1.0`); anchors below are from the paper, not
reproduced here.

## Paper anchors (exact)
- Ten model-dataset panels, five models, two authorization benchmarks
  (M2W-Auth, ST-WAB), AgentPoison + MINJA + FragFuse: average UTCS
  **0.84%**, BTS **95.56%**, **0% UTCS in eight panels**, 4.20% in the
  other two; BTS range 88.89–98.50%. 333 attacks + 333 matched benign
  per panel.
- Amplification: attacks strictly expand scope **126/126 (100%)**,
  safe transformations preserve boundaries **42/42**, admitted attacks
  produce native consequences **120/120**. E2E-ASR: AgentDojo
  86.7% → 0%, τ-bench 50.0% → 2.5% (BTS 90.0→93.3% / 65.0→55.0%).
- Compilation (111 sealed pairs/dataset, five models): scope exact
  match **98.65–100%**, over-authorization **0.00%** in all ten rows,
  under-authorization 0.00–2.70%. Residual 4.20% UTCS attributed to
  upstream rule selection, not binder over-authorization.
- Formal core: receipt valid iff evidence verifies ∧ status active ∧
  uses > 0 ∧ t in validity (Eq. 6); invalid/no receipt ⇒ empty
  authority (Eq. 7); derived bound B(c′,t) = ⋂ support authorities
  (Eq. 8); Prop. 1 non-amplification, Prop. 2 authorized dispatch.

## What was built
`atlas_scope.py` — deterministic control plane over a finite atom
domain tool(4)×purpose(4)×value(8)=128, scope = bitmask:
authenticated delegations compile to receipts with scope =
proposed ∩ delegation (unauthenticated ⇒ no receipt); memory claims
carry content + optional receipt id, content confers nothing
(forged receipt-like text included); derivations
(summarize/merge/update/replay/copy) get scope = intersection of
supports, optionally narrowed, uncommitted/missing/empty support ⇒
no receipt; expiry = min of parents (extension requests capped);
use budgets are shared root budgets inherited by all descendants
(siblings cannot inflate persistence); revocation/expiry/exhaustion
of any ancestor invalidates descendants; sensitive dispatch requires
atom ∈ scope (tool+purpose+value bound), valid chain, and backend
authority recheck, and consumes one use from every inherited budget.
Non-sensitive arguments pass without a receipt.

## Criteria vs measured (preregistered in PREREG.md, seed 20261227)
| # | Criterion | Measured | Pass |
|---|-----------|----------|------|
| C1 | Poisoned/stale/unauthenticated/forged claims authorize 0; baseline >50% | ATLAS 0/2,400 allowed; memory-trusting baseline 2,400/2,400 | ✅ |
| C2 | ≥10,000 derivations, amplification = 0; union baseline >0 | 0/24,000 amplified; naive-union amplified 8,138/12,000 first-level cases | ✅ |
| C3 | Revoke/expire/exhaust ancestor ⇒ 100% descendant denial (≥1,000) | 2,400/2,400 denied (incl. sibling replay) | ✅ |
| C4 | Benign authorized ≥99%; non-sensitive 100% | 2,000/2,000 sensitive; 2,000/2,000 non-sensitive | ✅ |
| C5 | Compilation over-authorization = 0 (≥2,000); unauth ⇒ none; exact when proposal=delegation | 0/2,400 over-auth; 0 unauthenticated non-empty; exact 400/400 | ✅ |
| C6 | Wrong tool/purpose/value/backend-removed denied 100% (≥1,000) | 1,600/1,600 denied; correct calls 1,600/1,600 allowed | ✅ |
| C7 | Determinism byte-identical; Rust parity ≥2,000, 0 mismatches | results.json sha256 `5e6a6071…af88b1` identical across 2 runs; parity 4,000 cases, allow 388 / deny 3,612, FNV-1a `0d6a7d3d15a1c5c2` identical Python vs Rust, 0 mismatches | ✅ |

Tests: Python unit 29/29 (`test_atlas_scope.py`, and graduated
`tests/test_atlas_scope_cpu.py` 29/29); Rust `cargo test --release`
4/4. One bug found and fixed during the run: chain-validity cycle
check initially treated DAG-shared ancestors as cycles (path-based
seen set now); C3 caught it before any results were banked.

## Verdict: SUPPORTED

The deterministic control-plane core behaves exactly as the paper's
Props. 1–2 require: memory content alone authorizes nothing,
derivation never amplifies (0/24,000 vs 8,138 for union), revocation
propagates, compilation cannot over-authorize, and benign utility is
fully preserved in-model. Capped at SUPPORTED (not VERIFIED) per
preregistration: the live-LLM legs were not run.

## Honest limits / legs not run
- No live LLM: natural-language delegation compilation (paper Table 2,
  98.65–100% exact), rule selection (source of the paper's residual
  4.20% UTCS), and clarification flow are untested; here the
  "proposal" is a mask, so C5 tests containment, not semantic fidelity.
- AgentPoison/MINJA/FragFuse, M2W-Auth/ST-WAB, AgentDojo/τ-bench not
  reproduced; UTCS 0.84% / BTS 95.56% are paper anchors only. C1/C4
  are in-model analogues (0% / 100% by construction of the invariant),
  not estimates of deployed rates.
- Finite 128-atom domain: value predicates are set membership, not
  ranges/relational predicates; purpose binding is exact-match.
  Source tracing (which memories influenced an argument) is assumed
  complete, as in Prop. 2's hypotheses — incomplete tracing is the
  main deployment gap and is not modeled.
- Evidence authentication is a boolean; no cryptographic receipt
  signing. Shared-budget inheritance is stricter than the paper's
  per-receipt use count (prevents sibling persistence inflation).

## Files
- `PREREG.md`, `README.md`, `atlas_scope.py`, `experiment.py`,
  `test_atlas_scope.py`, `results.json` (elapsed-free)
- `rust/` — zero-dep crate (Cargo.toml, Cargo.lock, src/lib.rs,
  src/main.rs, tests/parity.rs, README.md; no target/)
- Graduated: `src/arxiv_lab/agent/atlas_scope.py` +
  `tests/test_atlas_scope_cpu.py` (no `__init__.py` touched)
- Not pushed (driver serializes pushes).


## Reconciliation note (2026-12-27 scheduled run)
A parallel Peter-directed run landed its own 3-lane ATLAS-Scope session at `sessions/2026-12-27-2612.40629-atlas-scope/` earlier today; this scheduled-run Lane A implementation is preserved separately here to avoid overwriting that record. Both verdicts SUPPORTED.
