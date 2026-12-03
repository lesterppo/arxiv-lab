# Run log — 2026-12-03 — arXiv:2612.04036 pessimistic PRM (additional run)

Ordered by Peter 2026-12-03 ~18:56 HKT (same-day override; today's
earlier sessions 2612.00629 copula and 2612.02912 forgetting NOT
re-tested). Paper read in full from https://arxiv.org/html/2612.04036v1
(842 lines: abstract, Sec. 2 mechanism, Sec. 3 setup, Tables 1–3,
App. A training settings, App. B annotation rules, App. C revision
details, App. D metrics). AGENT 4, TUNE 4.

## Agent track (Python)

- Module `src/arxiv_lab/agent/pessimistic_prm.py` (stdlib only) +
  CPU test `tests/test_pessimistic_prm_cpu.py` (E1–E6).
- Calibration work (kept in the test's comments and the module
  docstrings): F1 must be POOLED over steps, never averaged over
  per-trace F1s; error steps are harder to flag than inherited steps
  (0.75 vs 0.90 — a first deviation is subtle); the label head
  confuses new errors with inherited ones (0.35), which is why the
  heuristics underperform the source head; multiple errors per trace
  are needed or the heuristics are trivially right; revision must be
  iterative with rescoring and PERSISTENT per-step detectability
  (a step the PRM misses once, it keeps missing), else first-error
  recovers for free on re-draws; the repair model needs a per-step
  new-error risk or restarting early is costless.
- Final: ALL CPU TESTS PASSED. E2 PRM 0.736/0.401 vs first 0.459/0.000,
  nearest 0.519/0.000; E3 F1 0.868/0.681/0.741; E4 macro 0.798,
  inherited 0.674; E5 revision 0.719 vs 0.688 (undetected 0.512 vs
  0.089); E6 SC+RM 0.765/0.738/0.720. All paper orderings reproduce.

## Rust second stage

- Crate `rust/` (`pessimistic-prm-rs`, std only): lib + `verify` +
  `parity` binaries, 13 unit + 6 deep tests, parity sweep script.
- `cargo test --release --offline`: 19/19 pass (soak 100k traces,
  8-thread identity exact).
- `pessprm-verify` seed 42 and 12345: all checks pass, same
  orderings as Python (E3 0.855/0.689/0.768; E5 0.717 vs 0.697).
- `tests/parity_sweep.py`: 700 cases (500 trace + 200 SC+RM),
  0 mismatches, worst float diff 1.11e-16.
- Deliberate divergences (in `rust/README.md`): xorshift64* RNG
  instead of Mersenne Twister (streams not identical; parity is over
  explicit cases); naive-PRM sim draws fresh per step instead of
  reusing the binary draws (same distribution).

## Training track (Colab T4)

- Driver `colab_pessimistic_prm.py`: Qwen3.5-9B NF4 QLoRA r=32/alpha=64
  (paper's rank), two arms (pessimistic 3-label+source; binary 2-way,
  naive derived), synthetic arithmetic traces 240 train / 120 eval.
- Data-generator bug found and fixed in local smoke testing: the final
  step's label was inverted (`1 if active is None else 2`), which made
  every trace carry a spurious error. After the fix, 314/500 traces
  clean, 186 with an error; all 500 traces verified label-consistent
  by an independent arithmetic re-check; perfect-predictor metrics 1.0
  where expected (naive F1 ceiling 0.866, first-error heuristic 0.899).
- Attempt 1 — `pessprm-1203`, `--rotate` → cyc236es:
  PROVISION_FAILED, `auth-expired`. The wrapper's token-refresh
  attempt failed, so the cyc236es refresh token appears dead
  (invalid-grant class); per WORKFLOW it needs a fresh browser OAuth
  flow — NOT attempted here, flagged for Peter. Rotation state
  advanced to cyc236es (nothing ran on it). No model fallback applies:
  the run never provisioned.
- Attempt 2 — `pessprm-1203b`, `--rotate` → kyu008008 (next pool
  account), isolated registry `colab-registry-pessprm-1203b.json`,
  out-dir `train-1203-pessprm-out2`: session created, endpoint
  gpu-t4-s-ass1c3-1zsp5i4w3wu47, driver PID 410, model loaded fine
  (Qwen3.5-9B, VRAM 7.12 GB, max len 225 tokens), then driver DIED at
  the probe step: `RuntimeError: mat1 and mat2 must have the same
  dtype, but got BFloat16 and Float` — bf16 hidden states vs fp32
  heads. Fix: `.float()` casts at all five head call sites (driver
  lines 555, 556, 593, 610, 641) + a comment recording the cause.
  Rotation state reads `2026-12-03 kyu008008`.
- Attempt 3 — `pessprm-1203c`, `--rotate` → kyu009009, isolated
  registry `colab-registry-pessprm-1203c.json`, out-dir
  `train-1203-pessprm-out3`: PROVISION_FAILED, `auth-expired`
  (second dead refresh token in the pool today). The dtype fix was
  never exercised on this attempt.
- Attempt 4 — `pessprm-1203d`, `--rotate` → cyc236ha (last untested
  pool account today), isolated registry
  `colab-registry-pessprm-1203d.json`, out-dir
  `train-1203-pessprm-out4`: PROVISIONED OK — endpoint
  gpu-t4-s-usw4a0-3vfu1bj09hs9y, driver PID 535. The local monitor
  was killed by SIGTERM (VM replacement) ~27 min in; the driver
  survived detached and was re-attached with `train --watch-only
  --pid 535` (same session/registry/results/out-dir/done-marker).
  Run completed DONE in 61.5 min (both arms, 60 steps each); all
  three result files downloaded to `train-1203-pessprm-out4/` and
  copied into this session dir. Rotation state final:
  `2026-12-03 cyc236ha`.
- Attempt 4 results: pessimistic arm loss 2.423 → 0.833, error F1
  0.979, macro-F1 0.963, inherited acc. 0.485, source acc. 0.534 vs
  first-error 0.893 / nearest-error 0.951, undetected source acc.
  0.667 (n=3). Binary arm loss 1.036 → 0.0001, error F1 1.0.
  PEFT double-wrap warning in the binary arm (second
  `get_peft_model` without `.unload()` — "modify a model with PEFT
  for a second time"); binary probe loss 2.53 indicates a fresh
  adapter, but the arm is not provably clean. See README.md for the
  interpretation (source head loses to heuristics; F1 at ceiling).
- Pool status 2026-12-03: cyc236es and kyu009009 refresh tokens
  appear dead (auth-expired, refresh failed) — both need a fresh
  browser OAuth flow, flagged for Peter, NOT attempted here.
  ppoppo205 ran the forgetting session earlier today; kyu008008 and
  cyc236ha worked.

## Push + verify

Pushed 23 files to `lesterppo/arxiv-lab` via `gh-ai file-write`
(session README/RUN_LOG/driver/results/metrics/progress/4×
train-run JSONs; `src/arxiv_lab/agent/pessimistic_prm.py`;
`tests/test_pessimistic_prm_cpu.py`; rust Cargo.toml/Cargo.lock/
README/results.json/src lib+2 bins/tests unit+deep+parity_sweep+
parity_cases). Secrets check clean. Blob-sha verified **23/23**:
16 via `workflow/verify_push.py` (the 9 "unverified" entries it
lists are all `rust/target/` build-fingerprint JSONs — never pushed,
correctly so) + 7 by hand against the recursive tree API
(`verify_push.py`'s TEXT_EXT omits `.rs`/`.toml`/`.lock`):
Cargo.toml, Cargo.lock, lib.rs, verify.rs, parity.rs, unit.rs,
deep.rs — all match. `rust/target/` and `__pycache__/` were never
pushed.
