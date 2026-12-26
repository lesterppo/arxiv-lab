# Session: MO-GEPA (arXiv:2612.41428)

- **Lane:** C (Gemini Task), daily run 2026-12-26
- **Paper:** *MO-GEPA: Pareto-Aware Multi-Objective Search in Reflective Text Evolution* — Shabnam Hassani, Amin Nikanjam, Soroosh Shahtalebi (Huawei Canada)
- **Link:** <https://arxiv.org/abs/2612.41428>
- **Verdict:** **PARTIAL** (5/6 preregistered criteria passed; live LLM reflective-mutation leg not run; `C5` missed its max oracle-regret threshold by `0.000874` under synthetic noise — threshold kept unmodified)
- **Graduation status:** Kept inside session directory (`mechanism.py` and `test_mechanism.py`), **not** graduated to `src/arxiv_lab/agent/` or `tests/` per repo policy (graduation requires `VERIFIED` or `SUPPORTED`).

## Why Picked
Assigned Agent-track paper (AGENT 5). Full HTML was reachable on arXiv (`331 KB`), and the core multi-objective selection, minibatch acceptance, diversity-aware archive, hypervolume, noisy R2 (`nR2`), and test-Pareto survival mechanisms (Eqs. 1–8) are purely deterministic and CPU-verifiable without live LLM APIs or GPUs.

## What Was Built
- `PREREG.md` — 6 falsifiable criteria preregistered before running experiments.
- `mechanism.py` — stdlib-only Python implementation of Eqs. 1–8, `DiversityArchive` (`epsilon = 0.05`, adaptive pool-front min-max normalization, greedy order-dependent admission), `hypervolume_2d_min` (`r = (1.1, 1.1)`), `optimistic_pessimistic_hv`, `noisy_r2`, `near_duplicate_fraction`, `select_best_by_train_perf`, `test_pareto_survivors`, `simulate_search`, and `fnv1a_64`.
- `test_mechanism.py` — 15 self-contained unit tests (all pass in 0.10s).
- `experiment.py` — 10,000-case invariant sweep, 18-run synthetic benchmark (6 settings × 3 seeds: 42, 43, 44), widening witness, Eq. (5) edge checks, and 2,000-case FNV-1a parity digest generator.
- `results.json` — deterministic JSON output (verified byte-identical across two independent runs; zero timing/elapsed fields).
- `rust/` — zero-dependency Rust 2021 port (`Cargo.toml`, `Cargo.lock`, `src/lib.rs`, `src/main.rs`, `tests/mo_gepa_tests.rs`, `README.md`) with 6/6 tests passing, 25,000-case independent-seed soak, and exact Python-vs-Rust parity digest `daed0ffc32f1b999`.

## Criteria vs Measured Results

| ID | Criterion | Paper Anchor | Threshold | Measured | Status |
|---|---|---|---|---|---|
| **C1** | Pareto dominance & archive invariants | Eqs. 4, 6, 7 | 10,000/10,000 (0 violations) | 10,000/10,000 (`dom=0`, `cov=0`, `dist=0`, `dom_rej=71904/71904`) | **PASS** |
| **C2** | Archive compactness & HV retention | 36% fewer (9.1 vs 14.2); 99.2% HV (min 96.1%) | Size red. >= 20%, mean HV >= 95.0%, min >= 90.0% | 79.9% fewer (`16.78` vs `83.44`); mean HV `98.84%`, min `97.49%` | **PASS** |
| **C3** | Near-duplicate suppression & widening artifact | 5.5% D-A vs 59.2% P, 61.3% D-P, 52.3% Naive | >= 30 pp lower than P & D-P; witness > 0% | `41.57%` D-A vs `97.15%` P, `98.75%` D-P, `93.98%` Naive; witness `60.0%` | **PASS** |
| **C4** | Minibatch acceptance & single-obj cost gap | Eq. 5; 2.3–9.2× cheaper within 0.03 acc | 100% Eq. 5; cost >= 2.0× cheaper; acc gap <= 0.05 | `7/7` Eq. 5; `4.24×` cheaper; mean acc gap `0.0264` | **PASS** |
| **C5** | Test-Pareto survival & HV monotonicity | 12/18 D-A vs 7/18 P; `Delta Acc <= +0.008` | `HV_pes <= HV_opt` 18/18; D-A >= P; max `Delta Acc <= 0.03` | `18/18`; D-A `7/18` vs P `4/18` (D-P `2/18`); max `Delta Acc = 0.030874` | **FAIL** |
| **C6** | Determinism & Python/Rust parity | — | Byte-identical JSON; >= 20k soak; >= 2k parity | Byte-identical; 25,000/25,000 Rust soak; parity `daed0ffc32f1b999` | **PASS** |

## Notable Findings & Honest Limits
1. **Front-widening artifact (`C3`):** Because `DiversityArchive` does not re-check already-admitted members when the pool Pareto front widens, our 160-iteration synthetic runs yielded a `41.57%` end-of-run near-duplicate fraction inside `A_t` (vs. `5.5%` in the paper's LLM runs where front bounds stabilize differently). Our minimal 5-candidate witness confirms `60.0%` near-duplicates purely from front widening.
2. **Oracle regret edge (`C5`):** On the 18-run synthetic suite, `D-MO-GEPA (A)` survived on test data in `7/18` runs (beating `P-MO-GEPA` `4/18` and `D-MO-GEPA (P)` `2/18`), and `HV_pes <= HV_opt` held on `18/18` runs. However, the worst-case `Oracle - Unfiltered` accuracy regret hit `0.030874`, exceeding the preregistered `0.03` ceiling by `0.000874` (we did **not** relax the threshold).
3. **Simulation boundary:** `simulate_search` uses synthetic clustered Gaussian perturbations around parent objectives with a smooth accuracy–cost ceiling, not real reflective LLM prompt edits.

## Legs Not Run
- Live LLM reflective prompt optimization using `Qwen3-30B-A3B-Instruct-2507` and `Mistral-Small-3.2-24B-Instruct-2506` at the `7.5 × 10^6` token budget on `GSM8K`, `Subj`, and `AG News`.
- Comparisons against `MO-CAPO`, `NSGA-II-PO`, `CAPO`, and `EvoPromptGA` released LLM run logs.
