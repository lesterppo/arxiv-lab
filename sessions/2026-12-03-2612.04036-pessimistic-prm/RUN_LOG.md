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

## Retry staged 2026-12-04 (not yet run, awaiting Peter's tap)

- New driver `colab_pessimistic_prm_retry.py` (Dec 3 driver untouched as
  the record): OPT_STEPS 60 -> 150, TRAIN_N 240 -> 600, new-error-while-
  active 0.05 -> 0.20 (inherit 0.85 -> 0.70, correction 0.10 unchanged),
  operands 2-12 -> 2-29, and `model.unload()` before each `del model`
  (probe-OOM path + arm cleanup) to kill the PEFT double-wrap warning
  the Dec 3 binary arm hit (see train-run-1203d.json log tail).
- Verified 2026-12-04 ~17:20 HKT, CPU-only: `python3
  colab_pessimistic_prm_retry.py --smoke` prints clean traces;
  2000-trace comparison vs Dec 3 generator (seed 42): traces with
  >=2 independent errors 5.6% -> 15.2%, mean errors/trace 0.45 -> 0.59,
  any-error rate ~39% unchanged, label mix ~unchanged, 0 label/source
  invariant violations in either generator. Syntax OK; diff vs Dec 3
  driver confined to the intended lines.
- Planned account cyc236es (per 2026-12-04 08:33 HKT note), after the
  Dec 4 12:20 daily run; est. 2-2.5x the Dec 3 61.5 min (~2-2.5 h).
  NOTE: the Dec 4 daily training leg landed on kyu008008 by capacity
  fallback, so rotation now reads 2026-12-04 kyu008008 and Dec 5 daily
  picks kyu009009 -- the morning note's "tomorrow kyu008008" side
  effect is stale. Run the retry on cyc236es EXPLICITLY (not --rotate)
  so tomorrow's pick is untouched. Tokens: all 5 rotation accounts
  confirmed OK by watchdog Dec 3 night; re-check on provision failure.
- The Dec 3 `colab_pessimistic_prm.py` + README retry recipe are NOT
  edited; this retry file is the launch artifact. Push the retry
  results + this file only after a run completes.

## Retry 2026-12-04 (Peter tapped "今晚跑" 22:29 HKT)

- Launch 22:30 HKT Dec 4, session `pessprm-1204-retry`, driver
  `colab_pessimistic_prm_retry.py` (150 steps, TRAIN_N 600, harder
  data), isolated registry `colab-registry-pessprm-1204-retry.json`,
  out-dir `train-1204-pessprm-retry-out`. Monitor killed TWICE by
  SIGTERM (VM replacement); re-attached both times with `train
  --watch-only --pid 599` (same session/registry/results/out-dir/
  done-marker). Final watch-only completed DONE in 164.5 min total.
- cyc236es (explicit, `--max-accounts 1`, NOT --rotate): attempt 1
  PROVISION_FAILED `auth-expired` (22:30), attempt 2 `capacity`,
  attempt 3 `capacity`, attempt 4 in retry loop `auth-expired`
  again — 3 attempts over ~15 min, all failed. Token re-check
  (`token status`): cyc236es access token was refreshed 22:30 HKT
  (expiry 23:30 HKT) and train's pre-flight refresh SUCCEEDED, so
  the refresh token is ALIVE — the Dec 3 "dead refresh token, needs
  fresh browser OAuth" diagnosis is CONTRADICTED. The `auth-expired`
  label comes from `parse_error` matching any "auth"+"expired/
  invalid" text in `new` output, and the raw CLI log shows the
  assign GET returning 200 with a token; the failure is inside
  session creation, not token refresh. Do NOT send Peter for a
  fresh OAuth on this evidence; cyc236es needs a fresh look at the
  `new` failure instead (or a later retry — it may be transient /
  capacity misclassified).
- Recorded fallback: cyc236ha (explicit `--account`, `--max-accounts
  1`, NOT --rotate), provisioned 22:47 HKT, endpoint
  gpu-t4-s-ass1c0-bjy8bdjjd3fd, driver PID 599. Rotation file stayed
  `2026-12-04 kyu008008` throughout; Dec 5 daily pick kyu009009
  untouched. Retry loop script saved as `retry_loop.sh`.
- Results (Qwen3.5-9B NF4 QLoRA r=32/alpha=64, 150 steps/arm, 600
  train / 120 eval): pessimistic loss 2.284 -> 0.424 (Dec 3:
  2.423 -> 0.833); error F1 0.9946 vs binary 1.0 (ceiling HOLDS —
  criterion (b) fails); source acc. 0.615 vs first-error 0.738 /
  nearest-error 1.0 (criterion (a) fails); inherited acc. 0.615
  (Dec 3: 0.485); macro-F1 0.997; n_inherited 122, undetected-source
  subset n=0. Binary loss 0.646 -> 0.0000, error F1 1.0, naive F1
  0.927. Files: `pess_prm_results_retry.json`,
  `pess_prm_metrics_retry.csv`, `pess_prm_progress_retry.json`,
  `train-run-1204-retry.json` (+ 3 cyc236es attempt JSONs).
- `unload()` fix HELD: 0 UserWarnings in the log tail, no PEFT
  double-wrap mentions; binary probe loss 0.786 (fresh adapter).
  The Dec 3 binary-arm caveat is closed.
- Interpretation: nearest-error is a near-ORACLE on this generator
  BY CONSTRUCTION — an inherited step's source is by definition
  the latest ERROR step (the active error) unless a correction
  intervened, so as error detection approaches perfection
  (F1 0.995) nearest-error -> 1.0 and no learned head can beat it.
  The undetected-source subset — the paper's key discriminator —
  has n=0 here, so it cannot even be evaluated. The retry improves
  the head (source 0.534 -> 0.615, inherited 0.485 -> 0.615, loss
  0.833 -> 0.424) but the test design cannot discriminate the
  paper's source claim at this scale. A fairer next test needs
  traces where the source is NOT the nearest error (e.g. an older
  error re-activated after a correction, interleaved error chains).
  Verdict stays PARTIAL.

## V3 2026-12-05 (Peter tapped run 15:59 HKT)

- Pre-launch: today's daily sessions banked (2612.03585 BLOCKED,
  2612.04831 SUPPORTED), no live daily Colab session; rotation file
  `2026-12-05 kyu009009` verified at launch and unchanged after.
- Driver `colab_pessimistic_prm_v3.py`: retry driver with v3
  generator swapped in (two interleaved tracks, operand slips,
  cue dropped); smoke + invariants re-verified in-driver
  (20,000 traces: first-error 0.662, nearest-error 0.815,
  0 violations). TRAIN_N 600, OPT_STEPS 150, Qwen3.5-9B NF4 QLoRA
  r=32/alpha=64, explicit account, NOT --rotate, isolated registry.
- Combined two-arm attempts: ppoppo205 upload not-found (a),
  capacity (b,c,d,f), RECLAIMED at step ~20 (h, ppoppo205, 16 min),
  capacity (i,j), RECLAIMED at step ~120 pessimistic (k, kyu008008,
  78 min; monitor killed by VM replacement, re-attached
  --watch-only --pid 749), RECLAIMED (l, ppoppo205, 51 min),
  capacity (m,n). Split arms via ARM env (config/criteria
  unchanged): pessimistic p0 gpu-unavailable, **p1 DONE ppoppo205
  11:33–13:10 UTC**. Binary arm: provision failures b0–b15
  (gpu-unavailable/capacity) across ppoppo205/kyu008008; further attempts b16-b18 also
  provision-failed; binary arm BLOCKED (19 attempts, 13:10-16:01 UTC).
- Pessimistic results: loss 3.757 -> 0.582; source acc. 0.613 vs
  first-error 0.601 / nearest-error 0.815 (n_inherited 173) —
  criterion (a) FAILS (beats first, not nearest); undetected
  subset n=0 (not gated); error F1 0.970, naive 0.794, macro-F1
  0.972, inherited acc. 0.549. Nearest-error measured 0.815 =
  perfect-detection prediction: generator no longer oracle, head
  still below it. Verdict stays PARTIAL.
