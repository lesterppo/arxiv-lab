# S1bylSense: Recursive Verifier Improvement with System 1 as Compute Investor

- **Lane:** Gemini Task (cyc236ha)
- **Date:** 2026-12-24
- **Article:** [arXiv:2612.39510](https://arxiv.org/abs/2612.39510) ([HTML](https://arxiv.org/html/2612.39510))
- **Authors:** Yifei Xu, Rakshanda Agarwal, Leonardo de Oliveira Nunes (Emre Kıcıman, Ranveer Chandra, Tusher Chakraborty)
- **Verdict:** **PARTIAL** (5/6 preregistered criteria passed; real-world AutomationBench live-LLM/sandbox leg not run on CPU-only VM)

## Screening Record

| arXiv ID | Title | Decision | Reason |
|---|---|---|---|
| `2612.39510` | S1bylSense: Recursive Verifier Improvement with System 1 as Compute Investor | **PICKED** | First in priority order; crisp closed-form deterministic CPU-only core (Propositions 2.1, 2.2, 3.1, Appendix A Schervish identity, Algorithm 1 Investment Gate). |
| `2612.39353` | Multivac-RSI: Enabling General Recursive Self-Improvement with a Unified Loop and Gate | Rejected | Systems/platform paper across multimodal channels and heterogeneous devices (CPUs, GPUs, KVM desktops, containers, 3D simulators); no compact closed-form CPU-only testable theoretical mechanism. |
| `2612.39205` | Approval Is Not Discovery: When Can a Model of the Scientist Steer a Discovery Agent? | Near-miss | Strong algebraic theorems (agreement criterion vs balanced accuracy, 4/3/2 repeated-review identifiability); deferred because `2612.39510` was higher priority and directly instantiates a reusable harness compute-investment gate. |

All three candidates were verified absent from `sessions/` and the excluded list before screening.

## Why Picked

Verifier-grounding compute allocation is a directly reusable local harness primitive. S1bylSense gives exact closed-form expressions for expected single-round improvement $g(p) = a - (a+b)p$ (Eq. 1), investment regret bounds (Prop. 2.1), Brier calibration-refinement decomposition (Prop. 2.2), asymmetric stopping thresholds $(\theta_t^+, \theta_t^-)$ (Prop. 3.1), and a deterministic Algorithm 1 Investment Gate with a pre-test guard.

## What Was Built

- `src/arxiv_lab/agent/s1bylsense.py` — Stdlib-only Python implementation (zero network, no numpy required). Note: `src/arxiv_lab/__init__.py` and `src/arxiv_lab/agent/__init__.py` were intentionally left untouched per protocol; callers import directly from `arxiv_lab.agent.s1bylsense`.
- `tests/test_s1bylsense_cpu.py` — 9 deterministic CPU unit tests.
- `sessions/2026-12-24-2612.39510-s1bylsense/experiment.py` — Preregistered 6-criterion experiment (`SEED = 20261224`), writing elapsed-free byte-identical `results.json`.
- `sessions/2026-12-24-2612.39510-s1bylsense/rust/` — Zero-dependency Rust second stage (`s1bylsense_lab`) with 6 passing tests, 30,000-case independent-seed verify soak, and 2,500-case SplitMix64 FNV-1a parity check (`ef84775727884e45`).

## Preregistered Criteria (fixed before running)

| ID | Description | Measured | Threshold / Anchor | Status |
|---|---|---|---|---|
| C1 | Prop. 2.1 regret bounds (12,000 cases + 200 batches) | 0 pointwise violations, 0 batch violations, 0 high-$\lambda$ ($\lambda > a$, 3,956 cases) nonzero violations; max ratio to MAE bound 0.23984374 | 0 violations (tol `1e-12`), regret == 0 when $\lambda > a$ | **PASS** |
| C2 | Prop. 2.2 Brier decomposition (100 populations, 10,000 states) | max decomp err `8.33e-17`, max MSE sum err `6.94e-17`, max resolution-variance err `1.08e-16` | $\le 10^{-10}$ | **PASS** |
| C3 | App. A.1 Schervish threshold-averaged identity (50 populations, 2,000-step midpoint quadrature) | mean rel err `0.00008026`, max rel err `0.00037755` | $\le 0.01$ (1%) | **PASS** |
| C4 | Prop. 3.1 stopping thresholds optimality & monotonicity (12,000 cases) | 0 branch mismatches, 0 $\lambda$ monotonicity violations, **598 $\alpha_+$ monotonicity violations** (= 598 `theta_minus > 1`), **567 $\alpha_-$ monotonicity violations** (= 567 `theta_plus < 0`), **8,501/12,000 (70.84%)** crossed ($\theta^- > \theta^+$) | 0 branch mismatches, 0 monotonicity violations | **FAIL** (paper prose discrepancy — see below) |
| C5 | Sec. 2.2 calibration & resolution beat standalone accuracy | S1 acc `0.6875` vs S2 acc `0.7175`; S1 Brier MSE `0.0018` vs S2 `0.107425`; mean regret adv `0.04305162` | S1 acc < S2 acc, S1 MSE < S2 MSE, regret adv $\ge 0.02$ | **PASS** |
| C6 | Algorithm 1 synthetic grounding gate (2,000 verifier drafts) | `s1bylsense`: `0.5265` mean S2 rounds (`86.84%` saving vs `fixed_max` `4.0`), net utility `-0.28493` vs `fixed_min` `-0.57236`, `fixed_max` `-0.57725`, `overconfident_s2` `-0.34902`; 0 pre-test bypasses | $\ge 25\%$ saving vs `fixed_max`, utility > `fixed_min` & `overconfident_s2`, 0 bypasses | **PASS** |

## Key Finding: Paper Prose Discrepancy in C4 (Not Tuned Away)

Section 3.2 of `arXiv:2612.39510` states unconditionally:
> *"raising the soundness penalty $\alpha_+$ shifts both thresholds upward to enforce higher soundness, whereas raising the coverage penalty $\alpha_-$ shifts them downward to preserve broader coverage."*

Taking partial derivatives of Eq. (9):
- $\frac{\partial \theta_t^-}{\partial \alpha_+} = \frac{b_t (a_t \alpha_- - \lambda_t)}{(a_t \alpha_- + b_t \alpha_+)^2}$ — **turns negative** whenever $\lambda_t > a_t \alpha_-$ (equivalently $\theta_t^- > 1$).
- $\frac{\partial \theta_t^+}{\partial \alpha_-} = \frac{-b_t (a_t \alpha_+ - \lambda_t)}{(a_t \alpha_+ + b_t \alpha_-)^2}$ — **turns positive** whenever $\lambda_t > a_t \alpha_+$ (equivalently $\theta_t^+ < 0$).

In our 12,000-case Python sweep, `alpha_plus_monotonicity_violations` (**598**) exactly matched `theta_minus_out_of_unit_interval` (**598**), and `alpha_minus_monotonicity_violations` (**567**) exactly matched `theta_plus_out_of_unit_interval` (**567**). The Rust 30,000-case independent-seed soak independently reproduced the exact equality (`1381 == 1381` and `1426 == 1426`). Thus the prose monotonicity claim holds strictly inside the interior regime $\theta_t^\pm \in [0, 1]$, i.e., $\lambda_t \le a_t \min(\alpha_+, \alpha_-)$. In addition, `8,501/12,000` (70.84%) sampled cases had $\theta_t^- > \theta_t^+$, collapsing the uncertain middle investigation band.

## Unrun Paper Empirical Anchors (AutomationBench, Table 2)

Live LLM + sandbox execution across the 600 AutomationBench tasks (6 enterprise domains) was **not run** on this CPU-only VM. Quoted paper Table 2 anchors for reference:
- **S1bylSense:** BoN `53.93% ± 0.5`, ROC-AUC `77.7% ± 0.7`, $\text{BA}_{\text{norm}}$ `+37.3% ± 1.6`, Pearson $r$ `+0.491 ± 0.010`, build cost `$1.70/t`, guided Pass `55.49%` (`+10.15 ± 0.6 pp`).
- **fixed-max:** BoN `52.84% ± 0.5`, ROC-AUC `76.1% ± 0.6`, build cost `$2.72/t`, guided Pass `52.67%` (`+7.33 ± 0.6 pp`).
- **S2 as investor:** BoN `50.36% ± 0.5`, ROC-AUC `72.1% ± 0.7`, build cost `$0.89/t`, guided Pass `52.07%` (`+6.74 ± 0.6 pp`).

## Honest Limits

- C6 uses a synthetic Markovian latent-probability simulator rather than real S1/S2 LLM calls or executable enterprise sandboxes.
- Adversarial probing (`Probe` in Algorithm 1 line 5) and suite deduplication (`Deduplicate` line 28) are outside the pure single-verifier Investment Gate tested here.
- C4's failure reflects an unqualified prose claim in Section 3.2 of the paper, not an implementation defect; C4 was left failing rather than relaxing its preregistered sweep range.

## Driver Independent Re-run (Muse VM, 2026-12-24)

Patch fetched hash-exact from the Gemini Task VM (75,763 bytes, sha256
`52194fbcdaf38873a913c1c308c5b9ec9bd3b4db7c22607689cc0e3720137416`) and
re-run independently before landing; Gemini's claimed numbers were not
trusted alone:

- Python unit tests: **9/9 passed** (`tests/test_s1bylsense_cpu.py`).
- Experiment re-run: **5/6 criteria, verdict PARTIAL**, parity digest
  `ef84775727884e45` — all matching the VM claim. `results.json` matched
  except three C2 float fields at the 1e-16 level (max decomp err
  `5.55e-17` vs VM `8.33e-17`, etc.), attributable to Python 3.12's
  compensated `sum()` vs the VM's Python 3.11; no criterion outcome
  changes. Banked `results.json` is the VM original.
- Rust: `cargo test` **6/6 passed**; verify binary output
  (`rust/results.json`: 30,000-case soak seed 987654321, 2,500-case
  parity `ef84775727884e45`, alpha+/alpha- violations 1381/1426 exactly
  equal to out-of-interval counts) **byte-identical** to banked file.
