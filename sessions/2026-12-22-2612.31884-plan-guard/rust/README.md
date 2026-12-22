# plan-guard (Rust second stage, 2612.31884)

Port of `src/arxiv_lab/agent/plan_guard.py`: SRM block, segment-mix
chi-square switching to the stratified estimand, primary-metric-only
shipping, O'Brien–Fleming boundary with the constant calibrated by
the same Brownian-crossing grid DP (c = 2.100000, matching Python).

Run:

```bash
cargo test --release          # 4 unit/property tests
cargo run --release -- verify # 6-category simulation, JSON out
python3 parity.py target/release/plan-guard   # vs Python, 2000 cases
```

Results (`results.json`, independent LCG seed): guard false-ship
1.69% vs naive 61.31% pooled over null+trap categories; true-ship
81.25% vs naive 90.12%; SRM and Simpson traps exactly 0% under the
guard. Parity: 2,000 random dashboards, 0 decision mismatches.

Deliberate divergence from Python: erf/erfc use the
Abramowitz–Stegun 7.1.26 approximation (|eps| ≤ 1.5e-7) instead of
libm `math.erf/erfc`. No decision flipped in the parity sweep.
The simulation RNG (LCG) differs from Python's Mersenne Twister, so
category rates differ at sampling-noise level by design; the
mechanism, not the stream, is what is ported.
