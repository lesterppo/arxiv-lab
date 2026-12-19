# livelock-rs — Rust second stage (arXiv:2612.29384)

Rust port of `src/arxiv_lab/harness/livelock.py` (self-induced
livelock budget model + novelty monitor). Pure logic, std only,
integer token counts. No deliberate divergences from the Python
version; semantics identical (drop-oldest compaction, summary growth
per completed step, monitor stale-window W).

## Run

```bash
cargo test --release
cargo run --release --bin verify -- parity_cases.txt
```

## Live extensive test results (2026-12-19)

- Unit tests: 5/5 (exact-fit boundary, summary-growth step,
  monitor stop/spare, novelty reset, single oversized file).
- `verify`: Python-experiment grid 432/432 prediction match;
  20,000-case seeded property sweep prediction match 20,000/20,000
  (11,691 livelocks, monitor incorrect on 0); soak 200 steps × 64
  files livelocks at predicted first-bad step 174; thread identity
  across 8 threads on 2,000 cases; Python-vs-Rust parity 500/500
  random cases exact (prediction, first bad step, outcome, turns,
  tokens, compactions, steps_done, guarded outcome/tokens).
- Parity verdict: **VERIFIED** (0 mismatches). The Python session
  verdict (SUPPORTED) remains the primary verdict carrier.
- Note: an initial verify run capped simulation at 400 turns, which
  misread slow finishes (50 steps) as livelock (93 sweep mismatches);
  cap is now derived from steps×(k+1), above any finishing run.
  Mechanism code unchanged.
