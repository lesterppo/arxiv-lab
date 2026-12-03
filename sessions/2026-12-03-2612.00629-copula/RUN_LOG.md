# RUN_LOG — 2026-12-03 Copula (arXiv:2612.00629), agent track

## Design (calibration is analytic, not swept)

Unlike TAME, this mechanism's numbers have exact analytic oracles,
so the DAGs were designed to the oracles rather than swept:

- AB_DAG: 4 parallel nodes, sd (1, 1, 1, 2), edit changes node 3
  only. Var(D) ratio = 4/7 = 0.5714 (paper band 0.51-0.59);
  replicate-mean ratio R=8: numbered 7.0 (model nodes shared,
  non-model node fresh), shared 8.0, replicate 1.0. First smoke
  run landed 0.580 / 7.03 / 7.84 / 1.00 -- all inside noise of the
  oracles, so the design locked immediately.
- PIPELINE_DAG: 9 nodes, two chains off a shared root; edit
  changes node 5, re-executes 5-8 = 4/9 = 0.444 tokens (paper
  0.39-0.49). input_scale 0.5 makes downstream values genuinely
  depend on upstream ones, so re-execution is necessary.
- REPAIR_DAG: 6 nodes, token costs (120, 180, 200, 250, 150, 100),
  CPU (15, 20, 30, 40, 25, 20); edit changes leaves 3 and 5:
  tokens 350/1000 = 0.35 (paper 0.34), CPU 60/150 = 0.40
  (paper 0.39).
- NONMODEL_DAG: code_exec (non-model, 500 tok) -> model_call
  (1000 tok, input_scale 1.0): numbered 2nd run costs 1.0x,
  Copula 0.0x.

## Two seeding artifacts found and fixed

1. **Run seeded like its store (found via the first soak).**
   The first soak (200k pairs / 100k sets) reported the numbered
   replicate ratio at 7.22 against the analytic 7.0 -- too far
   for n=100k (SE ~0.6%). Diagnosis: in `run_replicate_set` the
   run seeds were `set_seed + r`, so rep 0's run RNG had the same
   seed as the store RNG. SplitMix64 streams from equal seeds are
   identical, so rep 0's fresh non-model draw equalled the
   store's first draw (the model node 0 value). That made the
   replicate mean `x0*(1+1/8) + x2 + x3 + ...`, inflating
   Var(mean) from 6.125 to ~6.375 (ratio 7.29). Fix: run seeds
   offset by 1000003 from the store seed. Guarded by a unit test
   in both suites (same-seed run/store must collide; offset must
   not). Note the first Python test run had already used the
   offset for the distribution experiment's control group, for the
   same reason (a KS of exactly 0.0 would have been vacuous).
2. **Sliding-window replicate seeds (found while fixing 1).**
   After the offset fix, the 5k-set experiment reported the
   independent Var(mean) at 0.785 against the expected 0.875
   (~5 naive sigma). Diagnosis: run seeds `set_seed + 1000003 +
   r` make neighbouring sets share 7 of 8 replicate seeds --
   set i's mean and set i+1's mean share 7 of 8 Y values
   (correlation 0.875), so the 5000 set means are not
   independent samples and the variance estimate's true SE is
   ~3x the naive value. Fix: run seeds `set_seed * 7919 +
   1000003 + r` (7919 > n_sets, so no two (set, rep) pairs share
   a seed). After the fix: numbered 6.92, shared 8.03,
   replicate 1.00 at 5k sets; soak (100k sets) 6.99 / 8.01 /
   1.00 -- converged onto the analytic values.

Both fixes are documented as the seeding rule in the module
docstring and in `rust/README.md`.

## Commands run (2026-12-03, all live)

- `python3 tests/test_harness_copula_cpu.py` — PASS (~10 s).
  Output: A KS=0.0088 mean 0.0299 vs 0.0104 var ratio 0.9951;
  B Var(D) ratio 0.5802 (analytic 0.5714) mean diff 0.4917 vs
  0.4450 pair cost 0.625 matched-precision cost 0.3626;
  C numbered 6.92 shared 8.03 replicate 1.00, identical sets
  shared 1.0 replicate 0.0; D pipeline 0.4444 speedup 2.25x,
  repair 0.35 tokens / 0.40 CPU; E numbered 1.0 shared 0.0.
  (Re-run from the session copy to regenerate `results.json`
  there: same output, PASS.)
- `cargo test --release --offline` (rust/) — 15 unit + 6 deep
  tests, all passing. One deep-test failure on the first run:
  exhaustive changed-subsets, subset [1,2,3] measured 0.7930 vs
  analytic 0.8571 at n=2000 (1.7 sigma -- the 0.05 band was too
  tight for n=2000); raised to n=10000 per subset, passing.
- `./target/release/copula verify` — ALL CHECKS PASSED (~0.1 s);
  every number bit-identical to the Python test. Output saved to
  `rust/results.json`.
- `./target/release/copula soak` — 200k A/B pairs + 100k
  replicate sets (~2.4 s): Var(D) ratio 0.5741, matched-precision
  cost 0.3588; replicate ratios 6.99 / 8.01 / 1.00. Output saved
  to `rust/soak_results.json`.
- `python3 tests/parity_sweep.py` (rust/) — TOTAL MISMATCHES: 0
  (rng streams OK; 320 single runs OK; 400 A/B pairs OK; 200
  replicate sets OK; full experiments OK). Exact equality on
  ints, bools, and floats.
