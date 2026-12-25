# 2612.41276 — Audit Starvation (CPU Simulation + Exact Simplex LP)

- **Lane:** Lane C — Gemini Task (cyc236ha)
- **Date:** 2026-12-25
- **Paper:** [Audit Starvation: When Budget-Constrained Oversight of LLM Agents Neglects Violation Types, and What Fixes It](https://arxiv.org/abs/2612.41276) (Aymen Fakhreddine, 2026-12-24)
- **Verdict:** **SUPPORTED** (6/6 preregistered CPU criteria passed; capped at SUPPORTED because live 4-bit Qwen2.5-7B / Llama-3.1-8B LLM inference and real human-audit traces were not re-run)

## Why Picked

Assigned Lane C paper (`2612.41276`), not previously covered in `sessions/` or `src/`. Every core mathematical claim (Neyman–Pearson LR starvation under complementary monitor blind spots, aggregate vs worst-type recall, the Eq. 2 robust allocation LP with vertex sparsity and TV bound, Gate 2 mixture-frontier comparison, and blind-spot migration after monitor repair) is cleanly testable on CPU with zero external dependencies using exact synthetic monitor-score strata.

## What Was Built

- `src/arxiv_lab/agent/audit_starvation.py`: stdlib-only Python module implementing discrete 15-stratum (3 entropy $\times$ 5 judge) audit environments, exact likelihood-ratio ranking with tie-splitting, exact single-phase simplex solver with Bland's anti-cycling rule for Eq. 2 (both $\kappa = 0$ and $\kappa > 0$ spread penalty), discrete AUROC, total-variation distance, and the 201-point Gate 2 ranking/random mixture frontier.
- `tests/test_audit_starvation_cpu.py`: 10 CPU unit tests (all passed).
- `sessions/2026-12-25-2612.41276-audit-starvation/`: `PREREG.md` (frozen before running), deterministic `experiment.py`, elapsed-free `results.json` (byte-identical on re-run), and this `README.md`.
- `sessions/2026-12-25-2612.41276-audit-starvation/rust/`: zero-dependency Rust crate (`Cargo.toml`, `Cargo.lock`, `src/lib.rs`, `src/main.rs`, `tests/integration.rs`, `results.json`, `README.md`) with exact SplitMix64 + FNV-1a parity check against Python and a 25,000-case independent-seed soak.

## Preregistered Criteria & Results

| ID | Criterion | Measured Result | Paper Anchor | Status |
|---|---|---|---|---|
| **C1** | LR starves blind-spot type at all 9 env-budget cells while overall recall $> 1.5B$ | Starved: **9/9**; Overall $> 1.5B$: **9/9** (at $B=0.10$: Hotel worst `0.0078`, overall `0.2114`; Restaurant worst `0.0166`, overall `0.2416`; Errands worst `0.0603`, overall `0.2787`) | Overall `0.20–0.22` at $B=0.10$; worst Hotel `0.021–0.090`, Restaurant `0.000–0.058`, Errands `0.034–0.138` | PASS |
| **C2** | Aggregate recall hides starvation (opposite signs) & LR $\ge$ robust overall recall | Opposite sign: **9/9**; LR $\ge$ robust overall: **9/9** | Overall exceeds random (`0.10`) while worst type falls below `0.10` | PASS |
| **C3** | Robust LP recovers starved type + 10,000-case invariant sweep (vertex $\le T$, budget, bounds, TV) | Recovered: **9/9**; Sweep: **10,000/10,000** budget, bounds, $z^* \ge B$, and vertex ($\le T$); TV bound: **500/500** | Worst recovered at $B=0.10$: Hotel `0.142`, Restaurant `0.152`, Errands `0.115` | PASS |
| **C4** | Gate 2 mixture-frontier advantage concentrates in severe starvation ($D_{\min}/B \le 0.45$) | Severe (11 pts): mean margin **`+0.0993`** (100% positive); Moderate (3 pts): mean margin **`+0.0522`**; Diff: **`+0.0471`** ($\ge +0.020$) | Hotel `+.063*`, Restaurant `+.098*`, Errands `+.008` at $B=0.10$ | PASS |
| **C5** | Repairing judge blind spot in Errands shifts starvation to `injected` | `vague` LR recall `0.0603` $\to$ `0.3904` (**`+0.3301`**); `injected` `0.0826` $\to$ **`0.0773`** (new worst type) | Table 1: `vague` `0.075` $\to$ `0.238`, `injected` `0.102` $\to$ `0.074` | PASS |
| **C6** | Concentrated mix starves non-dominant types even with informed judge + Rust parity & soak | At `injected` share $\ge 0.75$ with informed judge, non-injected min recall `0.0386–0.0418 < 0.10`; Rust parity (`2,048` cases): **`827dd5edb060d1c3`** exact match; Rust soak: **25,000/25,000** + **500/500** TV | Fig. 3: Llama 71–74% injected starves other types | PASS |

## Additional Sweeps

- **Adversarial rare-type anti-correlation** (`vague` share `0.05`, both monitors heavily inverted on `vague`): LR overall `0.2634`, LR worst `0.0057`, robust worst **`0.1519`**, Gate 2 margin **`+0.0858`**.
- **Blind-spot severity grid** (6 profiles from `severe_1` to `mild_1`): LR worst/B ranges from `0.055` to `0.760`; robust LP stays above `0.142` across all 6 profiles.

## Honest Limits

1. **No live LLM or human-audit trace leg:** Monitor scores are synthetic discrete 15-stratum distributions parameterized from the paper's reported violation counts and qualitative blind-spot profiles, not re-executed Qwen2.5-7B-Instruct / Llama-3.1-8B-Instruct inference or logistic-regression scores.
2. **Exact LR vs logistic approximation:** We use the exact likelihood ratio over strata rather than a fitted logistic regression with interaction terms; the paper notes the fitted LR approximates the true LR.
3. **No nested CV / task-clustered bootstrap:** Exact stratum distributions remove sampling variance, so our Gate 2 margins are deterministic point values without confidence intervals or small-$n$ calibration draws (Table 3).
4. **Static non-adaptive adversary:** Like the paper, the simulation does not model strategic evasion of the audit allocation policy.
