# RUN_LOG — 2026-12-02 TAME (arXiv:2611.40416), agent track

## Calibration sweeps (all on the VM CPU, `/tmp/tame_sweep*.py`)

The module was calibrated by sweeping proposer/anchor parameters
against the paper's headline numbers (no-anchor ~13/30 intermediate
losses, start/record ~0/30, final state clean, loop still improves).
Key findings, in order:

1. **First build (base gain 0.9, trade-off 2.5–5, eta 3, 40 rounds):
   anchor never binds.** Mean gain +28 over 14 accepts — categories
   march far above start and the anchor floor is irrelevant. Losses
   2/30 for every rule. Lesson: per-category volatility must dominate
   the upward drift, or the anchor has nothing to do.
2. **Smaller gain / bigger trade-offs (gain 0.15, cat sd 2.0,
   trade-off 4–8, 40–60 rounds):** no-anchor 12/30, but start 7/30 —
   the anchor still does not differentiate. Diagnosis: the anchor
   check on the point estimate systematically permits losses in the
   band [anchor−eta−z·SE, anchor−eta]; a candidate landing just below
   the threshold is accepted ~50% of the time.
3. **Conservative anchor (estimate must clear the tolerance by 1 SE
   — the per-category analogue of the margin):** differentiation
   appears. Sweep G (C=2, n_seen=4, cat sd 3.5): none 14/30,
   incumbent 1/30, start 2/30, record 1/30 — but the incumbent is
   now as protective as start/record, against the paper ("incumbent
   does neither"), because the tight per-step floor lets it accept
   only ~2.5/40 rounds, so accumulation never gets going.
4. **Small steps + many rounds (cat sd 1.5, trade-off 2–3, 120
   rounds):** no-anchor 1/30 — the drift (+40 over 29 accepts)
   swamps the walk. Diagnosis: the mean gain per accept must be
   ~+0.3, which needs the true mean gain to vary little across
   candidates (base-gain sd 0.2, cat sd 1.0) so selection + margin
   filtering cannot inflate it.
5. **Stale-incumbent ratchet found:** with the margin compared
   against the estimate that deployed the incumbent, accepts fall to
   1.8/120 rounds — that estimate won by passing the margin, so it
   is upward-biased and every acceptance raises the bar. Fix:
   re-evaluate the incumbent on the same fresh held-out data each
   round (paired evaluation, both sides unbiased; costs one extra
   held-out evaluation per round).
6. **Final calibration (V):** base gain N(0, 0.2), cat sd 1.0,
   trade-off p=0.5 loss U(2,3), repair p=0.25 boost U(0.5,1.5),
   eta=3, z_anchor=1.0 (conservative), z_margin=1.0, n_seen=16,
   n_held=32, n_start=400, 120 rounds, 3 candidates. Result: none
   16/30, incumbent 11/30, start 1/30, record 0/30; guaranteed
   bound 5/1/0/0; final-state 3/2/0/0; gains +6.7/+3.0/+4.4/+1.1;
   accepts 21.6/10.0/12.9/2.3. Locked in as the module defaults.

## Commands run (2026-12-02, all live)

- `python3 tests/test_loops_tame_cpu.py` — PASS (~16 s). Output:
  none 16/30 (guaranteed 5) final 3 gain +6.66 acc 21.63;
  incumbent 11/30 (1) final 2 gain +2.99 acc 9.97;
  start 1/30 (0) final 0 gain +4.40 acc 12.90;
  record 0/30 (0) final 0 gain +1.07 acc 2.33;
  margin worst dip −0.26 vs −0.60, avg fell 14 vs 22;
  small-sample n=8: none 24/30 final 14, start acc 1.43.
  (Re-run from the session copy to regenerate `results.json` there:
  same output, PASS.)
- `cargo test --release --offline` (rust/) — 10 unit + 6 deep tests,
  all pass (~1 s).
- `./target/release/tame verify` — ALL CHECKS PASSED (~0.07 s);
  numbers identical to the Python test.
- `python3 tests/parity_sweep.py` (rust/) — rng streams OK,
  propose (100 seeds) OK, loops (160 cases) OK, experiments OK;
  TOTAL MISMATCHES: 0 (~19 s, dominated by the Python side).
  One fix during the sweep: the Rust `parity experiment` subcommand
  double-offset its seeds (run_experiment adds CANONICAL_SEED);
  fixed to pass offsets relative to CANONICAL_SEED.
- `./target/release/tame parity experiment 20261202 300 32` —
  soak (300 seeds): none 141/300, incumbent 79/300, start 19/300,
  record 1/300; start/record guaranteed 0/300. Saved as
  `rust/soak_results.json`.
- Two Rust unit-test expectation bugs fixed during development (both
  test arithmetic, not the library): a "lost category" case whose
  mean gain was negative, and an intermediate state whose mean was
  exactly 70.0 rather than above start.

## Timings

- Python CPU test: ~16 s. Rust verify: ~0.07 s. Rust full test
  suite: ~1 s. Parity sweep: ~19 s (Python side dominates).
