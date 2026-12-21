# Rust second stage — decision certificates (arXiv:2612.31172)

Port of `src/arxiv_lab/agent/decision_certificate.py`: sharp group
bounds (Eq. 6), optimistic-bounds DP (Eq. 7 + outer allocation),
greedy ratio sensing policy, Theorem-3 stopping rule, shared LCG
scenario generator. No deliberate divergences.

Live extensive test (all run 2026-12-21, results in `results.json`):

- `cargo run --release -- verify` — mirrors the Python experiment:
  paper's worked example, DP vs brute force 10,000 trials /
  0 mismatches, greedy vs greedy+stopping on the same 6,000
  scenarios (seed 4242424242): verdict preserved 6,000/6,000,
  requests 20,801 → 3,588, settled 839, verdict errors 0 —
  aggregates identical to Python.
- `cargo test --release` — 5 unit tests: paper example, sharp
  bounds, optimistic bounds monotone in budget (property sweep),
  stopping preserves verdict, thread identity (stateless).
- Parity: `cargo run --release -- parity` vs `../parity.py`,
  2,000 shared-LCG scenarios, 4,000 lines compared, 0 mismatches.
  Parity VERIFIED.
- Soak: `cargo run --release -- soak` — 50,000 scenarios,
  preserved 50,000/50,000, requests 172,339 → 29,770, errors 0.
