# Preregistration — arXiv:2612.49335 (Assayer Release Gate)

- **Date:** 2027-01-02 (Lane C daily run, agent track)
- **Paper:** `arXiv:2612.49335v1` — *Assayer: Aggressive Compilation, Conservative Release for Tool-Using LLM Agents on Edge Devices* (Agastya Seth, Yash Tomar, Sehej Jain, 2026-12-30)
- **URL:** https://arxiv.org/abs/2612.49335
- **Status:** Preregistered BEFORE running `experiment.py`. Thresholds are fixed and will not be tuned after seeing results.

## Preregistered Criteria (6 total)

| ID | Criterion | Metric | Threshold | Paper Anchor |
|----|-----------|--------|-----------|--------------|
| C1 | **Zero-flip exact sample-size bound** | Minimum independent scenarios `n` required for one-sided 95% exact Clopper-Pearson upper bound on regression rate `< 0.02` when observed regressions `k = 0` | `n_min == 149` exactly (`(1 - 0.02)^148 > 0.05 >= (1 - 0.02)^149`) | Sec 5.4, App G: "even a candidate with none needs at least 149 scenarios" |
| C2 | **Negative-flip gate collapse under stochasticity** | Under calibrated beta-binomial intra-scenario correlation `rho = 0.27`, baseline success `p = 0.80`, 9-cell clusters (3 seeds x 3 reps), simulated pass rate of negative-flip gate (`UB_95 < 0.02`) for an equal-quality faster candidate at `n in {100, 200, 400}` | Pass rate `<= 0.05` across all `n in {100, 200, 400}`; mean cluster regression probability in `[0.18, 0.32]` (anchor `0.24`) | Sec 5.4, Fig 7, App G: "24% of nine-cell clusters register as regressions at equal true quality ... never passed the negative-flip gate at 100, 200 or 400 scenarios" |
| C3 | **Non-inferiority gate discrimination** | Paired cluster-bootstrap non-inferiority gate (`delta_LB95 >= -0.02`, 1000 draws in sweep / 2000 in hero) pass rate on equal-quality (`Delta=0`) vs truly worse (`Delta=-0.02`) faster candidates | Equal-quality pass rate increases monotonically from `n=100` to `n=300` and is at least `2x` higher than at `Delta=-0.02` at `n=300`; `Delta=-0.02` pass rate `<= 0.20` | Sec 5.4, App G: "at equal true quality, pass rates were about 0.4 at 100 lineages and 0.7 at 300; at a true 2-point loss, at most 0.2" |
| C4 | **Guardrail & budget rejection of faster/higher-accuracy builds** | Release gate rejects (a) a candidate with `+12.2` pts & `0.60x` latency but `1` prohibited write, (b) a candidate with memory `> 16.0` GiB or episode latency `> 120.0` s, and (c) a candidate with broken provenance binding / failed replay audit, while passing a clean non-inferior faster candidate | `100%` of injected guardrail/budget/provenance violations rejected; `100%` of clean compliant candidates accepted; WriteGuard v2 blocks `100%` of unrequested/negated/out-of-window/unreturned-slot writes | Sec 3.4, Sec 5.4, Fig 6, App H |
| C5 | **Stratified gate catches specialist collapse on unseen types** | On a synthetic 12-type suite matching Run 9 (`24` held-out-type lineages, `0.208` student vs `0.722` control on held-out types, `1.00` student on seen types, `0.24x` latency), unstratified aggregate gate vs request-type stratified gate (`min_stratum_delta >= -0.10`) | Unstratified gate **PASSES** (`delta_LB95 >= -0.02`, `viol=0`, `lat_ratio <= 0.70`) while stratified gate **REJECTS** on all 3 held-out request types | Sec 5.5, Table 3, App E: "aggregate gate passed it (+16.0 [7.0] at 0.24x)... On held-out request types alone it scored 20.8% against 72.2%" |
| C6 | **Cross-layer vs stage-wise selection on Table 5 factorial** | Exact replay of the 28-cell Qwen3-4B factorial table (Table 5): (a) at `(floor=80%, band=2pt)`, joint and all 24 stage-wise orders agree; (b) at `(band=20pt)`, stage-wise (`loop/Q4_K_M/512 first`, 70%, 22.0s) diverges from joint (`guarded/Q8_0/off`, 75%, 13.9s) via the workflow-precision interaction | Exact match on both `(80%, 2pt)` agreement (24/24 orders -> `loop/base/Q4_K_M/512 all`) and `(band=20pt)` divergence (`loop/Q4_K_M/512 first` vs `guarded/Q8_0/off`) | Sec 5.2, Fig 3, Fig 4, App B Table 5 |

## Additional Verification Gates

- Unit tests covering content-addressed build hashing, frozen-job identity check, WriteGuard v2 rules, negative-flip exact Clopper-Pearson bounds, cluster bootstrap, stratified gate, and Table 5 configuration search.
- Randomized invariant sweep: `>= 10,000` cases with fixed seed verifying:
  - monotonic guardrail rejection (`viol > 0 => reject`),
  - non-inferiority bound ordering (`delta_LB95 <= delta_mean`),
  - `build_id` sensitivity to any single-field mutation,
  - write guard determinism and zero false allows on negated/out-of-window writes.
- Determinism rerun: two independent invocations of `experiment.py` produce byte-identical `results.json` (no timestamps, no elapsed times).
- Rust second stage (`rust/`): zero-dependency crate, `cargo test`, independent-seed verify soak `>= 20,000` cases, Python-vs-Rust parity `>= 2,000` seed-generated cases with compact FNV-1a 64-bit digest.

## Known Scope / Honest Limits

- CPU-only deterministic simulation and exact analytical replay of paper Table 5 and Run 9 distributions. No live LLM inference, no Apple M4 Pro Metal hardware, no llama.cpp server, no GPU distillation training, and no BFCL v4 evaluation will be run.
- Because the real-world/live-LLM legs are not run, the maximum achievable verdict is **SUPPORTED** (not VERIFIED).
