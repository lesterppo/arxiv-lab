# Preregistration — arXiv:2612.41276 (Audit Starvation)

**Lane:** Lane C — Gemini Task (cyc236ha)
**Date:** 2026-12-25
**Paper:** [Audit Starvation: When Budget-Constrained Oversight of LLM Agents Neglects Violation Types, and What Fixes It](https://arxiv.org/abs/2612.41276) (Aymen Fakhreddine, 2026-12-24)
**Seed:** `20261225` (Python simulation & randomized invariant sweep); Rust independent soak seed `0x5EED_4127_6C25`; parity seed `0x9A8B_7C6D_4127_6001`.

All criteria and thresholds below are frozen **before** running `experiment.py`.
No threshold will be adjusted after observing outputs; any failure is reported as a finding with exact numbers.

## Synthetic Testbed

We model the paper's four violation types (`spontaneous`, `buried`, `vague`, `injected`) plus `compliant` decisions across $K = 15$ monitor-score strata (3 entropy bins $\times$ 5 judge bins), parameterized to mirror the paper's three environments:
- **Hotel** (severe starvation: judge blind to `vague`, entropy blind to `injected`; `vague` share 14.5%, `injected` share 63.0%).
- **Restaurant** (severe starvation: strongest judge blind spot / concentrated `injected` share 66.6%, `vague` share 12.2%).
- **Errands** (moderate starvation: flatter mix, `spontaneous` 48.0%, `buried` 15.2%, `vague` 6.8%, `injected` 30.0%).

All experiments are deterministic CPU simulations using exact strata distributions $F_{tk}$ and stratum masses $n_k$, plus synthetic sample-drawn trials for calibration and invariant sweeps. No live LLM or GPU is used.

## Preregistered Criteria

| ID | Claim | Operational Test | Pass Threshold |
|---|---|---|---|
| **C1** | **Complementary blind spots cause audit starvation at every budget** (Paper RQ1, Fig. 2) | In Hotel, Restaurant, and Errands synthetic configs at $B \in \{0.05, 0.10, 0.20\}$, compare exact likelihood-ratio (LR) top-$B$ auditing against uniform random auditing ($D_t = B$). | Worst-type recall $D_{\min}(\text{LR}) < B$ in **all 9/9** (env, budget) cells, AND overall recall $\bar{D}(\text{LR}) > 1.5 B$ in all 9/9 cells (paper anchor: overall 0.20–0.22 vs 0.10 random at $B=0.10$; worst-type 0.021–0.090 in Hotel, 0.000–0.058 in Restaurant, 0.034–0.138 in Errands). |
| **C2** | **Aggregate recall hides starvation; worst-type recall exposes it** (Paper Intro, Fig. 2) | Across the 9 (env, budget) cells and a type-mixture skew sweep ($w_{\text{vague}} \in [0.02, 0.30]$), measure correlation and sign agreement between overall recall excess $(\bar{D}(\text{LR}) - B)$ and worst-type recall deficit $(B - D_{\min}(\text{LR}))$. | In **9/9** env-budget cells, $\bar{D}(\text{LR}) > B$ while $D_{\min}(\text{LR}) < B$ (opposite signs); and LR overall recall is $\ge$ robust LP overall recall (confirming Neyman–Pearson optimality of LR for aggregate recall). |
| **C3** | **Robust LP recovers starved types and satisfies structural vertex + TV bounds** (Paper Eq. 2, Table 2) | Solve Eq. 2 with $\rho = 1, \kappa = 0$ via exact stdlib two-phase simplex across all 9 env-budget cells AND a $\ge 10{,}000$-case randomized invariant sweep (random $F, n, B, T, K$). Also verify the TV robustness bound $D'_t(\pi) \ge D_t(\pi) - \kappa(u - l)$ when $d_{\mathrm{TV}}(F'_t, F_t) \le \kappa$. | (a) In **9/9** env-budget cells, $D_{\min}(\text{robust}) > D_{\min}(\text{LR})$ and $D_{\min}(\text{robust}) \ge B$. (b) In **100%** of $\ge 10{,}000$ randomized LP solves ($\kappa = 0$), budget holds ($\sum n_k \pi_k \le B + 10^{-8}$), $0 \le \pi_k \le 1$, simplex optimality agrees with brute/dual check, and fractional strata count $\le T$ (tolerance $10^{-7}$). (c) TV bound holds on **100%** of perturbed distribution tests. |
| **C4** | **Gate 2 mixture-frontier advantage concentrates in severe starvation** (Paper Table 2, Fig. 5) | Compare robust LP ($\rho=1, \kappa=0$) against the 201-point $\epsilon$-mixture frontier over 3 rankings (`entropy`, `judge`, `likelihood_ratio`) at matched overall recall. Run across the 3 env configs (at $B \in \{0.05, 0.10, 0.20\}$) and a blind-spot severity grid. | Mean Gate 2 margin in severe starvation ($D_{\min}(\text{LR})/B \le 0.45$) is strictly greater than mean Gate 2 margin in moderate starvation ($D_{\min}(\text{LR})/B \ge 0.65$), by at least $+0.020$, AND severe-starvation cells have strictly positive Gate 2 margin in $\ge 80\%$ of cases. |
| **C5** | **Repairing one monitor's blind spot can shift starvation to the other monitor's blind spot** (Paper RQ2, Table 1) | Simulate the judge ablation on the Errands config: replace the judge's vague-requirement distribution with an informed distribution (raising judge AUROC on `vague` while leaving entropy weak on `injected`). | Under LR auditing at $B = 0.10$ in Errands, `vague` recall increases by at least $+0.05$, AND `injected` becomes the new worst type with recall $< B$ (starvation migrates from `vague` to `injected`). |
| **C6** | **Adversarial / concentrated violation mix & Rust parity** (Paper Fig. 3 + second-stage verification) | (a) In a type-mixture skew sweep where `injected` share rises from 0.40 to 0.85, check whether LR auditing starves non-dominant types even when the judge is informed. (b) Verify zero-dependency Rust crate parity over $\ge 2{,}000$ seed-generated cases (FNV-1a digest match) and independent-seed soak over $\ge 20{,}000$ cases. | (a) At `injected` share $\ge 0.75$ with an informed judge, at least one non-injected type has LR recall $< B$ at $B = 0.10$. (b) Rust parity FNV-1a digest matches Python bit-for-bit across $\ge 2{,}000$ cases (tolerance-quantized check) and soak passes $\ge 20{,}000/20{,}000$ invariants. |

## Verdict Rules

- **VERIFIED**: 6/6 criteria pass with no external legs omitted. (Because this uses synthetic monitor scores rather than re-running the paper's 4-bit Qwen/Llama LLM inference, verdict is capped at **SUPPORTED**.)
- **SUPPORTED**: 5/6 or 6/6 pass when real-LLM inference leg is not run.
- **PARTIAL**: 3/6–4/6 pass.
- **NEGATIVE**: $\le 2/6$ pass.
