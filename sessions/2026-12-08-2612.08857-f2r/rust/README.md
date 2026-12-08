# Rust second stage — First-to-Repeat Sampling (arXiv:2612.08857)

Std-only Rust port of `src/arxiv_lab/agent/f2r.py`: first-repeat
stopping rule, plurality majority vote (first-encounter ties), exact
F2R(m) race DP and exact MV(n) enumeration under the (p, q, r)
answer model, recovery fraction, and the four regime definitions
from the Python session experiment. The Python version stays the
primary verdict carrier; this leg only checks that the mechanism
ports faithfully.

## Layout

- `Cargo.toml` — package `f2r-rs`, lib `f2r_rs`, bin `f2r`; no dependencies (offline build)
- `src/lib.rs` — mechanism + SplitMix64 RNG + regime definitions
- `src/bin/f2r.rs` — `verify` binary mirroring the Python experiments
- `tests/unit.rs` — 8 unit tests, one per mechanism (stopping rule, MV ties, binary closed form + MV-3 identity, tail invariance, symmetric race, recovery, regime-A headline, failure boundaries)
- `tests/deep.rs` — 5 deep tests (below)
- `parity_cases.txt` — 1200 Python-generated cases (400 exact, 400 sequence, 400 MV-sequence)
- `results.json` — measured numbers from the runs below
- `target/` exists locally after building and is **excluded** from upload (no binaries committed)

## Run

```bash
cargo test --release
cargo run --release -- verify parity_cases.txt
```

## Results (2026-12-08, release build)

- Unit tests: 8/8 pass. Deep tests: 5/5 pass.
- `verify` exact regime tables match Python to all printed digits
  (regime A: F2R m=2 0.8445 @ 2.639 rollouts, recovery 72.8% vs
  MV-3 45.2%; m=5 0.8724 @ 7.066, 10.9% of MV-65 cost; regime C
  recovery 32.7%; regime D cost 7.489).
- `verify` criteria mirror Python: C1, C2, C4, C5-accuracy, C6 and
  the post-hoc regime-B fixed-budget check PASS; the original
  pre-registered C5 cost leg FAILS as recorded (regime B mean cost
  3.134 ≥ 3 — see session README amendment).
- `verify` Monte Carlo regime A (200k paired questions, SplitMix64
  stream): all 11 arm accuracies/costs within 1.86 SE of exact.
- Python-vs-Rust parity: 1200/1200 cases, **0 mismatches**;
  exact-case float values are bit-identical (max diff 0.0 — same DP
  formula and summation order).

Deep tests (`tests/deep.rs`):

- `property_sweep_random_simplex` — 3000 random (p, q, r): cost
  strictly increasing in m, accuracy monotone away from 1/2 in the
  direction of sign(p−q), MV-65 a probability, accuracy increasing
  in p.
- `exhaustive_sequences_vs_oracle` — all 9841 sequences over a
  3-letter alphabet up to length 8 × m ∈ {2,3,4} (29,523 checks)
  against an independent prefix-recount oracle, plus MV oracle.
- `soak_mc_two_million_questions` — 2M regime-A questions (10× the
  Python MC scale): F2R m=2 accuracy and mean cost within 4 SE of
  exact.
- `large_m_exact_concentrates_on_mode` — m=50 race (beyond Python's
  m≤5): accuracy > 0.99 when p>q, < 0.01 when p<q, exactly 1/2 at
  p=q.
- `thread_identity` — identical exact regime tables (bit-for-bit)
  from 8 threads; the mechanism is stateless.

## Deliberate divergences from Python

- **RNG**: SplitMix64 here vs numpy PCG64 in Python, so MC numbers
  differ slightly (max z 1.86 here vs 0.91 in Python); parameters,
  arms, and criteria are identical. The MC agreement criterion is
  4 SE here vs 3 SE in Python (different stream, same exact oracle).
- **DP evaluation order**: iterative bottom-up grid here vs memoised
  recursion in Python; same recurrence, and parity shows the float
  results are bit-identical on all 400 exact cases.
- **Error handling**: invalid inputs panic via `assert!` here vs
  `ValueError` in Python. No semantic divergence on valid inputs.
