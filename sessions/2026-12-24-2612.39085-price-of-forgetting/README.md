# Price of Forgetting — privacy cost of deleting agent memory (arXiv:2612.39085)

- Article: https://arxiv.org/abs/2612.39085
- Track: agent (Antigravity-VM agent track, Peter's explicit order
  2026-12-24; second run of the day, fresh paper). AGENT 5 / TUNE 1.
- Why picked: exact mechanism/formula claims about agent memory deletion,
  testable in pure Python+Rust, directly relevant to memory-system design
  ("delete the user's data, keep the seed").
- Near-misses screened same batch: 2612.39741 DESA (expert merging,
  TUNE-leaning), 2612.39510 S1bylSense (verifier investment, needs
  benchmark), 2612.39056 LNPO shutdownable agents (training-heavy),
  2612.39739 The Harness (platform, not a mechanism).
- Execution: implemented by DeepSeek-V4.1-Flash agent inside the
  Antigravity remote VM (devbox; 17 steps, 498177 prompt + 36911
  completion tokens; bash-mode dispatch, zero Gemini quota). Artifacts
  fetched sha256-verified (tarball d2e6cb71...e115) and independently
  re-run on Muse VM: 18/18 Python tests, 8/8 cargo tests, C1-C6 PASS,
  results.json byte-identical to the VM claim.

## VERDICT: SUPPORTED

All six preregistered exact-mechanism criteria PASS (below). Not VERIFIED:
the paper's LLM-empirical claim (0.35 extra acceptable options revealed,
9 models) was not reproduced — this session verifies the exact stochastic
mechanism and closed forms only. Mechanism predicts 1-1/k extra options
(0.67-0.80 for k=3..5), same direction, larger than the LLM figure
(imperfect LLM consistency attenuates it).

---

## Mechanism in one paragraph

There are `N` options. The user's acceptable set `S` is uniform over the
`C(N,k)` subsets of size `k`. A session's pick is uniform over `S` unless
memory/seed forces a repeat. The service sees the set `A` of distinct picks,
`d = |A|`, and the leakage is `I(S;A) = log2 C(N,k) - E_d[log2 C(N-d,k-d)]`.
Policies over `T` sessions: `KEEP` (first pick repeated, `d=1`), `DELETE`
(copy-memory deleted after `T/2`; second half is a fresh independent uniform
pick from `S`, so `d in {1,2}`), `SEED` (one uniform pick from `S` repeated
always; deletion changes nothing, `d=1` under the registered model), `NOMEM`
(iid uniform pick from `S` each session; `d` follows the occupancy
distribution with Stirling numbers of the second kind).

## Verdict — all registered criteria PASS

| Criterion | Status | Key number |
|---|---|---|
| C1: `E[distinct\|KEEP]=E[distinct\|SEED]=1` exactly | **PASS** | 42/42 grid rows exact rational `1/1` |
| C2: `E[distinct\|DELETE]-E[distinct\|KEEP] = 1-1/k` exactly | **PASS** | 42/42 grid rows, max rational diff `0/1`; k in {2,3,4,5,10} |
| C3: `I_DELETE - I_KEEP > 0` (1<k<N, T>=2); `I_SEED - I_KEEP = 0` exactly | **PASS** | 42/42 rows; min price `0.935940` bits (N=10,k=5,T=2); `I_SEED-I_KEEP = 0.0` bit-for-bit |
| C4: `I_DELETE <= I_NOMEM` on grid | **PASS** | 42/42 rows; equality at all 14 T=2 rows (exact); min slack for T>2 `1.584769` bits; max `I_DELETE-I_NOMEM = 0` |
| C5: seeded MC (300k trials, config N=20,k=5,T=15) within 3 SE / 0.01 bits | **PASS** | max `\|ΔE[d]\| = 0.00041`, max `\|Δleakage\| = 0.000922` bits (all four policies pass) |
| C6: Rust parity vs Python | **PASS** | 42 rows, max abs leakage diff `3.55e-15` (< 1e-9), 0 exact-rational mismatches |

`OVERALL: ALL CRITERIA PASS`.

## Key numbers (T=15, paper-like k in 3..5)

| N | k | `E[d]` KEEP/SEED | `E[d]` DELETE | `I_KEEP` (bits) | `I_DELETE` (bits) | Price (bits) | `I_NOMEM` (bits) |
|---|---|---|---|---|---|---|---|
| 10 | 3 | 1 | 5/3 | 1.7370 | 3.1836 | 1.4466 | 6.8863 |
| 10 | 4 | 1 | 7/4 | 1.3219 | 2.5106 | 1.1887 | 7.5643 |
| 10 | 5 | 1 | 9/5 | 1.0000 | 1.9359 | 0.9359 | 7.5262 |
| 20 | 3 | 1 | 5/3 | 2.7370 | 4.9023 | 2.1653 | 10.1263 |
| 20 | 4 | 1 | 7/4 | 2.3219 | 4.3192 | 1.9972 | 12.0240 |
| 20 | 5 | 1 | 9/5 | 2.0000 | 3.7983 | 1.7983 | 13.2210 |
| 50 | 3 | 1 | 5/3 | 4.0589 | 7.1354 | 3.0765 | 14.2203 |
| 50 | 4 | 1 | 7/4 | 3.6439 | 6.6662 | 3.0223 | 17.5164 |
| 50 | 5 | 1 | 9/5 | 3.3219 | 6.2137 | 2.8918 | 20.0476 |

Closed forms confirmed by the exact computation:

- `I_KEEP = I_SEED = log2(N/k)`.
- `P_DELETE(d=1) = 1/k`, `P_DELETE(d=2) = (k-1)/k` (for `T >= 2`);
  `E[d|DELETE] = 2 - 1/k`, so `E[d|DELETE] - E[d|KEEP] = 1 - 1/k`.
- `Price of forgetting = I_DELETE - I_KEEP = ((k-1)/k) * log2((N-1)/(k-1)) > 0`
  whenever `1 < k < N`.
- `I_DELETE = I_NOMEM` exactly at `T = 2`; for `T > 2`, `NOMEM` stochastically
  dominates `DELETE` in `d` and `I(d)` is nondecreasing, so
  `I_DELETE <= I_NOMEM`.
- The mechanism predicts deletion reveals `1 - 1/k` extra acceptable options:
  `2/3, 3/4, 4/5` for `k = 3, 4, 5`, independent of `N` and `T >= 2`. The
  paper's LLM-empirical figure (0.35 extra of 3-5 acceptable options) is
  positive in the same direction but smaller than this idealized mechanism
  value; we test the mechanism only and make no claim about LLM behaviour.

## Files

- `PREREG.md` — criteria and definitions registered before implementation.
- `mechanism.py` — stdlib-only exact rational `E[distinct]` and exact-distribution
  leakage (`Fractions`, `math.comb`, `math.log2`); docstring cites arXiv id.
- `experiment.py` — grid, C1-C6 evaluation, seeded MC, Rust parity, deterministic
  `results.json` (elapsed-free, no wall-clock metadata).
- `test_mechanism.py` — 18 unittest tests, including `k=1`, `k=N`, `T=1`,
  invalid inputs, exact closed forms.
- `rust/` — dependency-free Cargo project: `src/lib.rs` (computations + 8
  tests), `src/main.rs` (JSON grid printer).
- `results.json` — machine-readable deterministic output of `experiment.py`.
- `README.md` — this file.

## How to run

```bash
cd ~/agrun-39085
python3 test_mechanism.py                 # 18 tests
python3 experiment.py                     # C1-C6 PASS/FAIL, writes results.json
cd rust
cargo test --offline                      # 8 tests
cargo build --release --offline
./target/release/arxiv39085               # JSON grid
cd ..
python3 experiment.py                     # C6 uses rust/target/release/arxiv39085
```

`RUST_BIN` overrides the Rust binary path for parity (C6).

## Limits (honest scope)

- **Exact-mechanism test, not LLM behaviour.** C5 simulates the registered
  stochastic model only; the paper's empirical 0.35 figure and any real-agent
  deviations (non-uniform picks, correlated tasks, imperfect inference) are out
  of scope.
- **Uniform-pick assumption.** Picks are uniform over `S`; real agents may
  concentrate on salient options or vary by task.
- **SEED model.** Per the registered model, SEED is a uniform pick from `S`
  repeated forever with deletion changing nothing. A real user-independent seed
  might select options outside `S` (e.g. fixed first option) and interact
  differently with the observation model; that variant was not preregistered
  here.
- **Leakage channel.** The service is assumed to see only the linked record's
  set `A` of distinct picks (order ignored) and to have a uniform prior over
  `k`-subsets; `H(S|A) = log2 C(N-d,k-d)`.
- **Odd `T` deletion point.** Defined as after `max(1, T//2)` sessions; for
  `T >= 2` the distribution of `d` does not depend on which half gets the extra
  session. `T=1` makes DELETE degenerate to KEEP.
- **Monte Carlo randomness.** Fixed seed 39085 and 300k trials per policy make
  C5 deterministic; error bars are sampling SE, not model uncertainty.
