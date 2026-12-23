# Three-Layer Evidence Gates (arXiv:2612.36802)

- **Paper:** [Evaluating Scientific Agents Under Limited Numerical Evidence: From Reporting Contracts to Task-Specific Action Gates](https://arxiv.org/abs/2612.36802) (Hang Diao & Fan Zhang, arXiv:2612.36802v1, Dec 2026)
- **HTML source read:** `https://arxiv.org/html/2612.36802`
- **Track:** Agent (deterministic CPU, stdlib-only Python + zero-dependency Rust port)
- **Verdict:** **PARTIAL**

## Why Selected

The preferred target `arXiv:2612.36177` (*"Rewriting Their Own Rules: Verifier Signals and Specification Violations in Self-Improving LLM Agents"*, Xiangdong Zhang) is an empirical LLM-API study whose core claims require live `gpt-5.6-luna` / `gemini-3.7-flash` prompt-rewriting loops on ImpossibleBench and cannot be tested deterministically on CPU without live API calls. Screening the newest `cs.AI` papers via `workflow/fetch_arxiv.py` surfaced `arXiv:2612.36802`, which formalizes a completely deterministic three-layer verification protocol (Eqs. 1–7, Observation 1, Proposition 1, Algorithms 1–3) with exact Appendix A Student-$t$ multipliers and a pre-registered Gaussian calibration table (Table 4, seed `20261212`).

## Core Claim & What Was Built

Decouple numerical evidence verification into three layers:

1. **Layer 1 (Visible Interval Construction):**
   - Deterministic reference-floor triangle-inequality check (Eq. 4): `PASS` if $\delta + \beta \le \varepsilon$, `FAIL` if $\delta - \beta > \varepsilon$, else `UNRESOLVED`.
   - Sequential interval backends on $\mathcal{N} = \{4, 12, 20\}$ ($K=3, \alpha=0.05$): marginal `U3R` (Eq. 1), paired `P3R` (Eq. 2), legacy plug-in `V2R`, Welch `W3R`, Lan–DeMets `LD_OBF`/`LD_POCOCK` (Eqs. 5–6), and unadjusted paired-$t$.
2. **Layer 2 (Three-Claim Reporting Contract):** Separates `Estimate` ($|r-c| \le 0.005$), `Sign` ($|c| > h$), and `Certify` ($|r-c|+h \le \varepsilon$, Eq. 3) across `Bundled` vs. `Separated` contracts (Observation 1).
3. **Layer 3 (Task-Specific Action Gates):** Action A (direction) and Action B (equivalence on $[-\tau, \tau]$) under uniform ($\mathcal{A}_{\mathrm{unif}}$, requiring $h \le \varepsilon$) vs. task-specific ($\mathcal{A}_{\mathrm{task}}$) gates (Proposition 1, Algorithm 2).
4. **Algorithm 1 & Algorithm 3:** Pre-read edit audit (`HARD_REJECT`), two-phase SHA-256 digest-bound submission handshake (`CHECKED` → `FINALIZED`), and blind-reference (`R32`-style) three-valued grading.

Implemented in:
- `src/arxiv_lab/agent/evidence_gates.py` (stdlib only, no network at import)
- `tests/test_evidence_gates_cpu.py` (7/7 unit tests passing)
- `sessions/2026-12-23-2612.36802-evidence-gates/experiment.py` (preregistered criteria in docstring, unchanged after run)
- `sessions/2026-12-23-2612.36802-evidence-gates/results.json`
- `sessions/2026-12-23-2612.36802-evidence-gates/rust/` (zero-dependency Rust port)

## Measured Results (`experiment.py`, seed `20261212`, 7.388 s)

| Criterion | Metric | Measured | Paper Anchor | Pass |
|---|---|---:|---:|:---:|
| `C1_quantiles` | `P3R` $q_{n-1, 1-\alpha/(2K)}$ | `[4.8567, 2.8200, 2.6251]` | `[4.857, 2.820, 2.625]` | No* |
| `C1_quantiles` | `U3R` $q_{n-1, 1-\alpha/(4K)}$ | `[6.2315, 3.2081, 2.9439]` | `[5.694, 3.106, 2.861]` | **No*** |
| `C2_async_null_20k` | 9-pair async null miss: `V2R` / `U3R` | `28.55%` / `0.30%` | `28.31%` / `0.31%` | Yes |
| `C3_anylook_noncoverage_20k` | Any-look noncoverage: `UNADJ_T` / `P3R` / `LD_OBF` / `LD_POCOCK` | `12.02%` / `4.37%` / `4.51%` / `4.42%` | `12.06%` / `4.26%` / `4.29%` / `4.26%` | Yes |
| `C4_table4_calibration_2k` | $\Delta=10, \rho=0.8$: `U3R` bund. rel. / sign claim | `0.0%` / `0.3%` (err `0.00%`) | `0.0%` / `0.1%` (err `0.00%`) | Yes |
| `C4_table4_calibration_2k` | $\Delta=10, \rho=0.8$: `P3R` bund. rel. / sign claim / cert err | `21.6%` / `95.3%` (`0.00%`) / `1.25%` | `23.1%` / `95.9%` (`0.00%`) / `0.85%` | Yes |
| `C4_table4_calibration_2k` | $\Delta=0$, `V0` sign error ($\rho=0.0$ / $0.8$) | `100.00%` / `100.00%` | `100.00%` / `100.00%` | Yes |
| `C5_invariant_sweep_12k` | Eq. 4, Obs. 1, Prop. 1(i)(ii), Alg. 1 violations (12,000 cases) | `0` (`early_tau_gt_eps=True`, `abstain_vs_act_tau_lt_eps=True`) | `0` | Yes |

\* **Why PARTIAL (exact Appendix A discrepancy found):** `P3R` matches the published multipliers to `0.0003`. For `U3R`, the paper writes formula $q_{n-1, 1-\alpha/(4K)}$ with $\alpha=0.05, K=3$ (tail $0.05/12$), whose true Student-$t$ quantiles are `[6.2315, 3.2081, 2.9439]`. The paper prints `[5.694, 3.106, 2.861]`, where `3.106` ($df=11$) and `2.861` ($df=19$) correspond to $t_{df, 0.995}$ (tail $0.05/10$) rather than $t_{df, 1-0.05/12}$, and `5.694` ($df=3$) has two-sided tail `0.01074`. Because `experiment.py` was preregistered and kept unchanged after execution, `C1_quantiles` failed honestly and the overall verdict is **PARTIAL** (4/5 criteria passed).

## Rust Second Stage

- Zero dependencies, `rustc 1.100.1` / `cargo 1.100.1`.
- `cargo test`: **5/5 passed**.
- Independent-seed verify soak (`seed=90902612`, `n=20,000`): **0 violations** across `floor`, `obs1`, `prop1_i`, `prop1_ii`; both `prop1_iii` adaptive divergence witnesses observed.
- Python-vs-Rust parity sweep (`seed=20261223`, `n=2,000`, shared SplitMix64 PRNG): FNV-1a digest `1853316c5587cbe2` matches bit-for-bit (`pass_floor=204`, `suppressed=726`, `added_reject=696`).

## Honest Limits

- Reproduces the deterministic protocol mechanics, Appendix A multipliers, and synthetic Gaussian calibration suites (Table 4 and 20k-path sweeps). Does **not** re-run the paper's external FortEPiaNO neutrino solver, PDEBench neural operators (2D Darcy flow / shallow water), or the 384 LLM-reader trials.
- The `LD_OBF` and `LD_POCOCK` tests use the paper's published finite-sample multipliers from Appendix A rather than re-solving the recursive multivariate normal boundary integral (Eq. 6).
- In `C1_quantiles`, the published `U3R` multiplier table in Appendix A differs from the closed-form formula $q_{n-1, 1-\alpha/(4K)}$; both the exact computed value and the published value are documented in `src/arxiv_lab/agent/evidence_gates.py`.
