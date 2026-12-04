# turf-rs

Rust port of the TURF uncertainty mechanism from `lesterppo/arxiv-lab`
(arXiv:2612.04571), pure std, no external crates, no network, no
model calls.

## What is ported

| Python (`arxiv_lab/agent/turf.py`) | Rust (`turf_rs`) |
|---|---|
| `Rng` (SplitMix64 + Acklam ppf) | `Rng` (identical u64 arithmetic) |
| `modal_share`, `outcome_dispersion`, `entropy_dispersion` | same names |
| `jaccard`, `response_disagreement`, `response_disagreement_multiset` | same names |
| `turf_score`, `self_consistency_risk` | same names |
| `auroc`, `aupr` | same names, same tie handling |
| `_betacf`, `_betai`, `beta_posterior_prob` | same (Lanczos `ln_gamma`, see below) |
| `adaptive_should_stop`, `rollout_agrees` | same |
| `gen_benchmark`, `score_task`, `adaptive_rollouts_used` | same (same stream) |

## Build and test

```bash
cargo test --release --offline   # 6 unit tests + 7 deep tests
cargo build --release --offline
./target/release/turf verify     # live-test verification
./target/release/turf soak       # 200k tasks at K=12
```

`verify` reproduces every Python number bit-for-bit at the printed
precision (same seed 20261204, 2000 tasks, cap 16): mean AUROC TURF
0.624 vs SC 0.450 / dispersion 0.560 / disagreement 0.620; mean AUPR
0.384 vs 0.212 / 0.284 / 0.374; adaptive 13.51/16 rollouts (15.6%
saving), AUROC delta -0.000 vs fixed-16. `soak` (200k tasks, 127.5 s)
holds the ordering at 50x the Python test's scale: TURF 0.613 >
dispersion 0.548, disagreement 0.612 (margin over disagreement only
+0.05pp at this scale -- thin, reported honestly).

## CLI (agent-facing, JSON out)

```bash
# Live-test verification (mirrors the Python CPU test's experiments
# and assertions, including the exact headline-number ranges)
turf verify
# -> ALL CHECKS PASSED + RESULTS_JSON {...}

# Soak at a scale the Python test does not reach
turf soak
# -> SOAK_JSON {...}

# Parity subcommands (machine-readable output for tests/parity_sweep.py)
turf parity rng <seed> <n>
turf parity signals <seed> <n_cases>
turf parity beta <alpha> <beta> <threshold>
turf parity benchmark <seed> <n_tasks> <budget>
turf parity adaptive <seed> <n_tasks> <cap>
```

## Parity

`tests/parity_sweep.py` compares Python vs Rust with 0 mismatches
required: RNG streams (3 seeds x 1000 draws: exact uniforms as float
bits, choice indices, Acklam normals), signals on 200 random
outcome/response lists (dispersion, entropy dispersion, disagreement,
multiset disagreement, TURF fusion, SC risk), beta posterior
probabilities (12 parameter combos), full benchmark (seed 20261204,
2000 tasks, budgets 2/3/4/6/8/12: AUROC/AUPR per method), adaptive
stopping (per-task rollouts-used lists, exact ints, + summary
AUROC/AUPR). Result: **0 mismatches**.

Exactness discipline: integers, bools and rational-arithmetic floats
(dispersion, Jaccard disagreement, TURF fusion, SC) are compared
bit-for-bit -- the two implementations share the RNG, the draw order
and the operation order. Floats that pass through a transcendental or
a compensated sum (entropy dispersion: `ln` + sum; AUROC/AUPR: rank
sums; beta posterior: `lgamma`) are compared with a 1e-9 relative
tolerance, because Rust std has no `lgamma` (Lanczos approximation)
and CPython's `sum()` is Neumaier-compensated while Rust's is
left-to-right -- both differ from the true value by <= 1 ulp, and the
tolerance only absorbs that, never a real divergence.

## Deliberate divergences from Python

1. **Beta function (`ln_gamma`)**: Rust std has no `lgamma`, so the
   port uses a Lanczos approximation (~1e-15 relative error) where
   Python calls C `lgamma`. The posterior probabilities agree to
   < 1e-9 on all 12 parity combos; no adaptive stopping decision
   differed (the stopping threshold 0.90 sits far from the posterior
   values at the crossing step).
2. **Entropy summation order**: Python sums counts in dict insertion
   order (= first appearance); the Rust port sums in first-appearance
   order explicitly (Rust `HashMap` iteration is randomized), so the
   two agree to < 1e-12. Both clamp the normalized entropy to [0, 1]
   (it can exceed 1 by 1 ulp from rounding).
3. **Results are plain structs** (no dicts); the CLI prints JSON by
   hand (no `serde`); invalid inputs panic in Rust where Python raises
   `ValueError` (unknown scoring method).
4. **No other divergences in the mechanism.** The simulated rollout
   world, the fusion weights (0.5/0.5), the stopping rule
   (conf 0.90, agree_hi 0.75, agreement = same outcome class) and the
   metric definitions are identical.
