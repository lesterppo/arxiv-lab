# arXiv:2612.34839 — Recovery-Method Evaluation Diagnostics (`recovery_eval`)

- **Paper:** *Same Agent, Different Conclusion: Why Recovery-Method Evaluation Is Underspecified* (Ruofan Xing, Yangbo Wei, Xuan Zhang, Lei He; submitted 2026-12-21)
- **Link:** https://arxiv.org/abs/2612.34839
- **Category:** `cs.AI`
- **Core claim:** Every recovery-method comparison is governed by two pre-run coordinates: (1) $\alpha \in \{0, 1\}$, whether the scoring rule penalizes extra emitted tool calls (Proposition 1: call-sensitive rules cannot increase score under non-gold recovery calls and invert $C_0 = G$ episodes under exact match); and (2) $\lambda \ge 0$, the accuracy-vs-token price per $10^4$ tokens (Proposition 2: $\lambda^\star$ upper-bounds the first price where $V_k(\lambda)$ leaves $k_{\mathrm{acc}}$, and the ratio-normalized score $E_k(r) = a_k / (1 + r t_k / C_{\max})$ cannot imply a token price above $10^4 a_k / t_k$).

## What Was Built
- `src/arxiv_lab/agent/recovery_eval.py` — bounded, deterministic, stdlib-only Python module implementing:
  - Rule classification (`RULE_ALPHA`, `classify_rule_alpha`) for the six benchmark checkers in Table 1 and the scorer-aware gate `policy_pi_sigma_alpha`.
  - Multiset call accounting (`matched_and_extra`, `score_exact_match`, `score_precision`, `score_f1`), Proposition 1 checker (`check_prop1`), and dual-scoring harness (`dual_score_episodes`).
  - Additive/ratio scoring (`additive_value`, `ratio_value`, `recommend_additive`, `recommend_ratio`), Proposition 2 bound (`reordering_bound`), exact upper-left convex hull (`upper_left_hull`, `first_change_price`), Appendix I matching (`implied_ratio_price`, `ratio_price_cap`, `match_additive_to_ratio`), window sweep (`sweep_window`), and all 16 benchmark panels from Tables 2 and D.1.
- `tests/test_agent_recovery_eval_cpu.py` — 6 deterministic CPU tests.
- `sessions/2026-12-22-2612.34839-recovery-eval/experiment.py` + `results.json` — preregistered experiment (`seed = 20261222`) covering the dual-score suite, all 16 paper panels on the 2,201-point `[0.05, 0.60]` grid, and a 12,000-case randomized sweep.
- `sessions/2026-12-22-2612.34839-recovery-eval/rust/` — zero-dependency Rust port, `cargo test` suite, independent-seed `verify` (`seed = 998244353`), and 2,500-case Python-vs-Rust parity harness (`seed = 777666555`).

## Measured Results

| Suite | Metric | Measured | Expected / Criterion |
|---|---|---:|---|
| Dual-score (80 eps × 4 fault rates) | Zero-residual identity (`counted == removed - inverted + rescued`) | `true` (4/4 rates) | `true` |
| Dual-score (`r = 0.50`) | Removed vs counted exact match (`pi_sigma_alpha` counted) | `0.950` vs `0.2625` (`0.950`) | `76/80` vs `21/80` (`76/80`) |
| Paper 16 panels | Price-independent panels (`lambda* = None`) | `3 / 3` | `3 / 3` |
| Paper 16 panels | Finite `lambda*` matches (within 1% rel / 0.002 abs) | `13 / 13` | `13 / 13` |
| Paper 16 panels | Proposition 2 violations (`first_change > lambda*`) | `0` | `0` |
| Paper 16 panels × 2,201 grid | Ratio-to-additive `r*` matching agreement | `31,722 / 31,722` | `100%` |
| Paper 16 panels (`[0.05, 0.60]`) | Panels changing winner (additive / ratio) | `9/16` / `4/16` | ratio `4/16` in §4.3 |
| Paper 16 panels (`[0.05, 0.60]`) | Median ratio implied max price | `0.121246` | `0.121` in §4.3 |
| Paper 16 panels | Cap-binding panels (`r*` undefined in window) | `4 / 16` | `4 / 16` in §4.3 |
| Paper 16 panels | Four standard metrics disagree (≥ 2 distinct winners) | `12 / 16` | §4.3 qualitative claim |
| Python sweep (`seed = 20261222`) | Prop 1 / Prop 2 / hull / `r*` violations (12,000 cases) | `0 / 0 / 0 / 0` | `0` |
| Rust `cargo test` | Integration + 5,000-case soak | `5 / 5 passed` | all pass |
| Rust `verify` (`seed = 998244353`) | Violations (12,000 cases + 16 panels) | `0 / 0 / 0 / 0` | `0` |
| Python vs Rust parity (`seed = 777666555`) | Exact matches (`1,250` P1 + `1,250` P2) | `2,500 / 2,500` (`0` mismatches) | `0` mismatches |

## Verdict
**VERIFIED**

## Honest Limits
- The dual-scoring suite reproduces the paper's exact arithmetic structure on deterministic synthetic traces (`76/80` base correct, `55` inverted at `r = 0.50`) rather than re-running live LLM tool calls against BFCL/LangChain.
- Printed Tables 2 and D.1 round accuracy to 3 decimals and tokens to integers; this causes a tiny rounding discrepancy on `kimi_movie_rec` (`14.150943` computed vs `14.118` printed, `0.23%` relative, because `t_acc - t_cheap = 53`).
- In `[0.05, 0.60]`, the additive form changes winner on `9/16` panels (vs the paper's `11/16` quoted for "between free tokens and a price of 0.60", which includes `lambda = 0`).
- Rust parity covers deterministic core functions; no live LLM or benchmark runner integration is tested.
