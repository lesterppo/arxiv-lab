# PREREG — MO-GEPA (arXiv:2612.41428)

**Lane:** C (Gemini Task), daily run 2026-12-26
**Paper:** *MO-GEPA: Pareto-Aware Multi-Objective Search in Reflective Text Evolution* (Shabnam Hassani, Amin Nikanjam, Soroosh Shahtalebi; Huawei Canada) — <https://arxiv.org/abs/2612.41428>
**Status:** Preregistered BEFORE running `experiment.py`.

## Scope & Simulation Boundary
This CPU-only session faithfully implements and tests the deterministic multi-objective selection, acceptance, diversity-archive, hypervolume, noisy R2 (`nR2`), test-Pareto survival, and front-diagnostic mechanisms of MO-GEPA (Eqs. 1–8). It does **not** run live LLM reflective mutation (Qwen3-30B-A3B-Instruct-2507 or Mistral-Small-3.2-24B-Instruct-2506 on GSM8K, Subj, or AG News). Consequently, the final verdict is capped at **SUPPORTED** even if all CPU criteria pass.

## Paper Anchor Parameters & Findings
- Pricing `(w_in, w_out)` USD per 1M tokens: Qwen3-30B `(0.11, 0.41)`, Mistral-3.2-24B `(0.08, 0.32)` (Eqs. 1–2).
- Maximization objective vector: `f(p; D) = [f_perf(p; D), -f_cost(p; D)]` (Eq. 3).
- Pareto set: `P_t = {p in C_t | not exists q in C_t : q > p}` (Eq. 4).
- P-MO-GEPA minibatch acceptance: `p'` accepted iff `not (p > p')` (Eq. 5).
- D-MO-GEPA RMS normalized distance (Eq. 6) and greedy archive admission `eps = 0.05` (Eq. 7) using min-max bounds from the updated pool Pareto front (archive members are not re-checked as the front widens).
- Parent selection: uniform from `P_t` (P-MO-GEPA) or `A_t` (D-MO-GEPA, Eq. 8).
- Reference point for normalized HV: `r = (1.1, 1.1)` on minimization-transformed `[0, 1]^2` (max HV `1.21`).
- Reported empirical anchors (18 runs: 2 models × 3 datasets × 3 seeds):
  - Archive compactness: 36% fewer prompts (9.1 vs 14.2 mean).
  - Archive training HV retention: 99.2% mean (min 96.1%).
  - Near-duplicate fraction within `eps = 0.05` (front's own final range): 5.5% D-MO-GEPA (A), 52.3% Naive-MO-GEPA, 59.2% P-MO-GEPA, 61.3% D-MO-GEPA (P).
  - Test-Pareto survival of highest-train-accuracy pick: 12/18 D-MO-GEPA (A), 9/18 D-MO-GEPA (P), 7/18 P-MO-GEPA.
  - Accuracy vs single-objective GEPA: within 0.03 at 2.3–9.2× lower inference cost.
  - Oracle-vs-unfiltered regret (`Delta Acc`): at most +0.008.

## Preregistered Criteria (6 total)

| ID | Criterion | Metric & Test | Pass Threshold |
|---|---|---|---|
| **C1** | Pareto dominance & archive invariants | 10,000-case randomized sweep of `pareto_front` and `DiversityArchive` (mutual non-dominance, full coverage, rejection of dominated candidates, insertion-time `d >= eps` rule, order-dependence witness) | 10,000/10,000 pass (0 violations) |
| **C2** | Archive compactness & HV retention | 18-run synthetic reflective-search suite (6 settings × 3 seeds: 42, 43, 44) comparing D-MO-GEPA (A) vs D-MO-GEPA (P) | Size reduction >= 20% AND mean train HV retention >= 95.0% (and min >= 90.0%) |
| **C3** | Near-duplicate suppression & widening artifact | End-of-run fraction of prompts with another front member within `eps = 0.05` (scaled to front's own range); plus explicit construction where front widening yields nonzero near-dup fraction in `A_t` | D-MO-GEPA (A) near-dup rate >= 30 pp lower than P-MO-GEPA and D-MO-GEPA (P), AND widening artifact reproduced (> 0%) |
| **C4** | Minibatch acceptance & single-objective cost gap | Eq. (5) acceptance unit verification on improving/trade-off/dominated cases + synthetic suite comparing D-MO-GEPA (A) highest-train-acc pick vs single-objective GEPA | 100% Eq. (5) exact match AND mean cost reduction >= 2.0× with acc gap <= 0.05 |
| **C5** | Test-Pareto survival & HV monotonicity | 18-run train-to-test noise evaluation (300-train / 500-test variance proxy): `HV_pes <= HV_opt`, pick survival rate, and oracle regret | `HV_pes <= HV_opt` on 18/18 runs AND D-MO-GEPA (A) pick survival >= P-MO-GEPA AND max `Delta Acc` <= 0.03 |
| **C6** | Determinism & Python/Rust parity | Double-run byte-identical `results.json` (no timing fields); Rust independent-seed soak >= 20,000 cases; Python-vs-Rust parity >= 2,000 cases with FNV-1a 64-bit digest | Byte-identical `results.json`, 20,000/20,000 Rust soak, exact parity digest match |
