# 2026-12-29 — Coverage, Not Ranking (`arXiv:2612.42768`)

- **Lane:** Lane C — Gemini Task (`cyc236ha`)
- **Article:** [arXiv:2612.42768](https://arxiv.org/abs/2612.42768) — *Coverage, Not Ranking: Re-examining KV-Staleness Signals for Block-Diffusion Language Models* (Dev Patel, Krrish Bhagat, Meet Purohit, Shis Maheta; 26 Dec 2026)
- **Verdict:** **PARTIAL** (5/6 preregistered criteria passed; real C6 finding on Gini ordering in short-horizon `k=1` regimes, and no live LLaDA-8B-Instruct GPU leg run)

## Why Picked
Assigned paper `2612.42768` (not in repo, not in excluded list) directly presents three crisp, deterministic CPU-testable mechanisms:
1. Dwell-time confounding of block-finalisation drift and correlation collapse of dwell-correlated proxies after projecting out `(E, E^2)`.
2. Static-scoring refresh policies (including a true-drift static oracle) losing to uniform random refresh under a fixed refresh budget, while time-varying/rotation policies tie or beat random.
3. Worst-case starvation gap scaling linearly with horizon under static scoring, staying bounded under rotation, and worsening when adding a staleness term to rotation.

## What Was Built
- `src/arxiv_lab/agent/kv_coverage.py` — stdlib-only deterministic simulation module (`SplitMix64`, `spearman_rho`, `residualize_quadratic`, `gini_coefficient`, `generate_token_dataset`, `simulate_cache_policy`, `parity_digest`).
- `tests/test_kv_coverage_cpu.py` — 12 stdlib unit tests (`12/12` passed).
- `sessions/2026-12-29-2612.42768-kv-coverage/PREREG.md` — 6 preregistered criteria written before running experiments.
- `sessions/2026-12-29-2612.42768-kv-coverage/experiment.py` & `results.json` — deterministic experiment with zero timing fields (verified byte-identical SHA-256 `76a842fc6a118c7dc1a8e7f60ad71261351eabd9bc2f3d7da8f8c8a55b668043`), including budget grid, dwell-skew grid, signal-noise grid, horizon scaling, adversarial drift, and 12,000-case randomized invariant sweep.
- `sessions/2026-12-29-2612.42768-kv-coverage/rust/` — zero-dependency Rust second stage (`5/5` integration tests passed, 25,000-case independent-seed soak, 2,000-case Python-vs-Rust parity digest `a53c9cf04219ff50`).

## Preregistered Criteria & Results

| Criterion | Threshold | Measured | Paper Anchor (`2612.42768`) | Status |
| --- | --- | --- | --- | --- |
| C1 — Dwell confounding & residualization | $\rho(E,D) \ge 0.55$, entropy loss $\ge 65\%$, `d_i` loss $\le 15\%$ | $\rho=+0.6275$; entropy `+0.5857 -> +0.1085` (loss `81.48%`); `d_i` `-0.2922 -> -0.3671` (loss `-25.65%`) | $\rho=+0.610$; entropy `+0.515 -> +0.098` (81%); `d_i` `-0.213 -> -0.203` (4.7%) | PASS |
| C2 — Static loses to random (`f=0.5`) | Each static $\Delta \le -0.05$ vs random | `entropy` `-0.2565`, `d_i` `-0.2190`, `oracle_static` `-0.2329` | `entropy` `-0.160`, `d_i` `-0.169`, `oracle_static` `-0.176` (`p<0.0001`) | PASS |
| C3 — Time-varying matches/beats random | Each $\Delta \ge -0.03$; `rotate` beats all statics by $\ge +0.05$ | `rotate` `+0.0781`, `oracle_dynamic` `+0.0745`, `d_i_rotate` `+0.0394`; `rotate - max(static) = +0.2971` | `rotate` `+0.031`, `oracle_dynamic` `+0.014`, `d_i_rotate` `-0.018` | PASS |
| C4 — Starvation gap scaling & penalty | Static worst gap $= T$; `rotate` $\le 3$; `d_i_rotate / rotate >= 1.5` at `T=64` | Static `= T` for `T=16..256`; `rotate = 2.0`; `d_i_rotate / rotate = 2.5x` (`5.0 / 2.0`) at `T=64` | `rotate` `2.2`, `d_i_rotate` `5.6` (`2.55x`), static `67.0` | PASS |
| C5 — Static invariance & gap-agreement $\rho$ | Max static profile diff $\le 10^{-9}$; $\rho \le -0.75$ | `static_max_profile_diff = 0.0`; $\rho = -0.9411$ | All statics `17.55 / 67.0`; $\rho = -0.88$ | PASS |
| C6 — 12,000-case randomized invariant sweep | `0` violations across budget, static starvation, rotate bound, Gini ordering | `budget=0`, `static_starve=0`, `rotate_bound=0`, **`gini_order=256`** (`256/12,000`, 2.13%) | Table 6 itself shows Gini non-monotonic (`rotate 0.433` vs `d_i_rotate 0.428`) | **FAIL (real finding)** |

### Key Finding on C6 (Gini Ordering Discrepancy)
In both the Python 12,000-case sweep (`256` violations) and the independent Rust 25,000-case soak (`463` violations), `rotate` had a *higher* Gini coefficient than `oracle_static` exclusively in low-budget, short-horizon regimes (`k = 1`, `H < 2N`). When `k = 1`, static scoring starves `N - 1` entries equally at gap `H` (uniformly bad, tiny Gini ~`0.03`–`0.05`), while round-robin rotation visits entries sequentially and creates uneven trailing gaps (higher Gini ~`0.08`–`0.12`) despite strictly better mean gap and agreement. Worst starvation gap and mean gap, not Gini, are the reliable monotonic coverage invariants.

### Note on Rust Parity Alignment
The initial Rust `parity_digest` (`683fcef2dbc41d6f`) differed from Python (`a53c9cf04219ff50`) solely due to rounding mode on `.5` ties. Switching `.round()` to `.round_ties_even()` in `rust/src/lib.rs` produced an exact 2,000-case FNV-1a digest match (`a53c9cf04219ff50`).

## Honest Limits
- **No live LLM/GPU inference:** Synthetic cache entries and smooth exponential staleness decay were used instead of LLaDA-8B-Instruct NF4/INT8 trajectories. Real model logits and 32-layer cosine drift traces were not evaluated.
- **No threshold tuning:** C6 was left failing as preregistered to faithfully report the Gini non-monotonicity finding.
