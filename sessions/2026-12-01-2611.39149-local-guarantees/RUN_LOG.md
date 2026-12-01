# Run log — 2026-12-01 agent track (arXiv:2611.39149)

All times HKT, 2026-12-01. No model calls, no network beyond the
public arXiv abstract fetch; no secrets anywhere in this session.

## Calibration (tuning, /tmp scratch — not part of the session)

- First build (telescoping allotment, K_COMPONENT=16): sequential
  overrun 0.15, resim 0.005, recovery 1.0, gap 0.075, call ratio
  0.81 — ratio too high: 61% of sequential plans failed
  certification and needed joint re-solves.
- Fix: trim repair (0 component calls) instead of re-solve repair;
  gate Z_GATE 0.5 -> 0.0. Ratio 0.61, gap 0.171 — gap traced to the
  telescoping allotment (diagnostic: joint greedy on true costs has
  gap 0.0047 vs exhaustive; sequential-on-true-costs gap 0.194).
- Fixed shares (B/3 each): gap 0.06 but overrun collapsed to 0.07
  (leftover ~105 swamps the bias); identical cost ranges did not help
  (gap 0.15–0.19 under telescoping).
- Split-the-remainder allotment + K_COMPONENT sweep (1/2/3/4/8):
  K=2 chosen — overrun 0.167, resim-fail 0.187, gap 0.042, ratio
  0.597, recovery 1.000. (K=3: overrun 0.183, recovery 0.997.)
- Always-joint converges in exactly 2 passes (200/200 requests), so
  its honest cost is 6 calls — the ratio denominator was not inflated.

## Live runs (kept)

- Python CPU test `tests/test_harness_shared_resource_cpu.py`: ~10 s,
  ALL PASSED. Headlines: overrun 0.1667, resim-fail 0.1867,
  orchestrator resim 0.0000, true overrun 0.0000, recovery 1.0000,
  gap 0.0422, call ratio 0.5967, gate 0.7931/0.0165, model-shift 0.7533.
- Session copy `test_shared_resource_cpu.py` run in the session dir:
  same numbers; wrote `results.json`.
- Rust `cargo build --release --offline`: clean. `verify`: ALL CHECKS
  PASSED in ~0.3 s; wrote `rust/results.json`.
- Rust `cargo test --release --offline`: 10 unit + 6 deep, all pass
  (~7 s, dominated by the 5,000-request soak; wrote
  `rust/soak_results.json`).
- Rust parity sweep `tests/parity_sweep.py`: 0 mismatches (RNG 3x1000,
  requests x3, 100 one-request cases, 2 full experiments).
- Parity bug found and fixed during the sweep: CPython 3.12 `sum()`
  uses Neumaier compensation and differs by 1 ulp from Rust's naive
  fold — flipped one always-joint plan on seed 49. Fixed with
  `_fsum` (plain left-to-right) for every float sum feeding a
  decision in the Python module; re-verified 0 mismatches.
- Rust bug found by the deep tests: `exhaustive_optimum` underflowed
  (`budget - cost` as usize) when an item cost more than the budget;
  fixed by skipping such items (matches Python's empty range).

## Push status

NOT pushed by this worker (parent pushes + blob-sha verifies).
Session contains only source, tests, Cargo files, READMEs and
results — no `target/`, no binaries, no secrets (secrets-grepped
before handoff).
