# PREREG.md — arXiv:2612.42961 (CORVA)

- **Date:** 2026-12-29
- **Lane:** C (Gemini Task VM, autonomous agent-track run)
- **Paper:** *CORVA: Contract-Orchestrated Visual Agents for Machine Learning Engineering* (`arXiv:2612.42961`)
- **Paper Verdict Cap:** `SUPPORTED` (no live `gpt-4o-2024-11-20` API or H20-96GB GPU training runs on real CIFAR-100/COCO/ADE20K/VQAv2/MLE-bench Lite).

## Scope (Deterministic CPU-Only Core)

1. **Contract Checker & Geometry/Identity/Format Verifier (§3.1, §3.3, Appendix B.1):**
   - Validates stage artifacts for four visual MLE schemas: `cifar100` (split/row IDs, class IDs `0..99`), `coco` (image/category IDs, original-image coordinates vs half-scale resize), `ade20k` (mask `(H, W)` shape and class encoding), `vqav2` (question coverage and alignment).
   - Implements the half-scale resize inverse-mapping repair vs keep-export vs relabel-only (§3.1, Figure 2).
   - Implements full-array Profile admission validation (required inputs, permission expansion, unregistered predicates, duplicate functional signatures); rejects the entire array on any invalid entry.
2. **Accept-vs-Reuse Separation (Equation 12):**
   - $L_t = W_t(y_t) \wedge \mathrm{PathOK}(y_t) \wedge \mathrm{SubmitOK}(y_t)$ admits artifact $y_t$ into $\mathcal{R}_{t+1}$.
   - $O_t = \mathrm{OutOK}(s_t, p_t, w_{t+1})$ is additionally required to promote Profile $p_t$ into $\mathcal{P}_{t+1}$ ($L_t O_t = 1$).
3. **Deterministic Budget Allocator & Lexicographic Selector (Equations 5, 10, 11, Table S1, Algorithm S1):**
   - Exact empirical estimation from compatible same-revision history ($\widehat{\Delta}_d, \widehat{\Delta}_q, \widehat{r}, \widehat{\mathbf{c}} = \lceil n^{-1}\sum_j \mathbf{c}_j \rceil$).
   - Run allowance `500` calls / `128,000` tokens; stage allowance `100` calls / `32,000` tokens; checker reserve `8` calls / `2,000` tokens; max `20` rounds.
   - Reserves $\mathbf{q}(p) \preceq \min\{\mathbf{a}(p), \mathbf{b}'\}$ before dispatch; executes with $\boldsymbol{\ell}_t = \min\{\mathbf{a}(p_t), \mathbf{b}'_t\} - \mathbf{q}_t$.
   - Debits controller and execution costs once; $\mathbf{c}_t^{\rm bud} = \mathbf{0}$.
   - Eligibility routes: `empirical`, `probe`, `retry`, `correction`; lexicographic key $\kappa_t(a) = (\tau_a, -\widetilde{\Delta}_a, \widehat{c}_a^{\rm tool}, \widehat{c}_a^{\rm tok}, u_a, \operatorname{id}(a))$ with $u_a = 1/(n_a + 1)$; outputs `Stop`, `Keep`, or `Reroll`.
4. **Closed-Loop Pipeline Evaluation (Synthetic Seeded Benchmark):**
   - Compares **CORVA**, **Score-Only** (ignores delivery contracts, no checker reserve, conflates accept with reuse), and **Unreserved Two-Pass Control** (retains delivery checks at exit only, no checker reservation or utility/cost ranking, no retry ticket) across 4 task families × 25 matched seeds = 100 launches per controller, plus a budget-sensitivity sweep at `64k`, `128k`, `256k` token caps.

## Preregistered Pass Criteria (Frozen Before Running)

| ID | Criterion | Threshold | Paper Anchor |
|---|---|---|---|
| **C1** | Zero invalid-export acceptances, stale-round acceptances, and premature Profile promotions across 10,000 randomized invariant cases | `0` violations across `10,000` cases | Eq. (12), §3.3 |
| **C2** | Zero checker-reserve violations, zero double-debits, exact Eq. (11) balance identity with $\mathbf{c}^{\rm bud}=\mathbf{0}$ across 10,000 cases | `0` violations across `10,000` cases | Eq. (11), Table S1, Alg. S1 |
| **C3** | Coordinate-frame half-scale resize case study: keep & relabel-only remain in-bounds with identical nonzero residual; inverse mapping gives `0.0` residual and `1.0` IoU | `e_inf_keep == e_inf_relabel == 207.515` (±`0.001` px), `e_inf_inverse == 0.0`, `iou_inverse == 1.0` | §3.1, Fig. 2 (`207.515` px) |
| **C4** | Closed-loop Qualified delivery gain on 100 matched launches (4 tasks × 25 seeds, `128k` cap) | `CORVA - ScoreOnly >= +25.0 pp`, `CORVA - UnreservedControl >= +10.0 pp`, `CORVA invalid_accept_rate == 0.0` | §4.2 Table 1 (`70.0%` vs `50.0%` core; `87.5%` vs `35.0%` variants) |
| **C5** | Positive Qualified gain across all 3 budget caps (`64k`, `128k`, `256k`) and strictly lower wasted tokens than Score-Only | `delta_Q > 0` at every cap; `CORVA_wasted <= 0.60 * ScoreOnly_wasted` at `128k` | §4.5 RQ4 (`+20.00 / +20.00 / +15.00 pp`) |
| **C6** | Determinism and all-or-nothing array admission | Byte-identical `results.json` on rerun; `0` partial-array leaks across adversarial cases | §3.3, Appendix D |

## Non-Goals / Legs Not Run

- No live `gpt-4o-2024-11-20` LLM calls for Evidence/Action roles or ReAct worker.
- No H20-96GB model training on real CIFAR-100, COCO, ADE20K, VQAv2, or MLE-bench Lite datasets.
- No embedding-based semantic/hybrid retrieval (`text-embedding-3-large`) replay or online runs.
