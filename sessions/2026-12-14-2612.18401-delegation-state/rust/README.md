# Delegation-state Rust port (arXiv:2612.18401)

Rust second stage of the agent-track session: port of
`src/arxiv_lab/agent/delegation_state.py` (exact minimum handoff-state
counts, future-feasibility partition refinement, capped-balance summary
key, carried / per-call / permanent-retention schedule monitor). Std
only, no external crates.

## Run

```bash
export PATH="$HOME/.cargo/bin:$PATH"   # wherever cargo lives
CARGO_TARGET_DIR=/tmp/delegation-rust-target cargo test --release
CARGO_TARGET_DIR=/tmp/delegation-rust-target cargo run --release --bin verify -- parity_cases.txt
```

## Results (2026-12-14, live)

- `cargo test --release`: unit 4/4, deep 5/5 passed. Deep: partition vs
  closed-form oracle on 500 random restricted-return configurations;
  summary-key equivalence vs partition blocks (exhaustive, 4 configs
  incl. headline m=B=4 at H=1); monitor exactness over 50,000 random
  schedules (carried admits iff legitimate; permanent blocks some
  legitimate); soak partition at m=6, B=4 (62,500 raw states, count
  matches formula) + formula at 32 recipients; 8-thread identity.
- `verify`: headline 5/41/136/321/626/626 at H=0..5; uniform grid
  728/728 matched (397,248 entry-state checks); restricted grid
  7,680/7,680 matched (396,288 entry-state checks); monitor simulation
  24,000 schedules (15,245 legitimate, 8,755 violating): per-call admits
  4,339 violating, carried admits 15,245/15,245 legitimate and 0
  violating, permanent admits 5,601 legitimate and 0 violating;
  4 targeted cases as expected.
- Parity: `../gen_parity.py` generates 400 random cases (200 partition
  configurations, 150 schedules across the three policies, 50
  summary keys) with Python-expected outputs; `verify` reproduces them:
  **400/400, 0 mismatches**.

## Deliberate divergences from Python

- Monitor simulation uses a xorshift64 RNG instead of Python's
  Mersenne Twister, so schedule counts differ from the Python run
  (15,245 vs 15,298 legitimate); the generation scheme and the
  preregistered criteria are identical.
- `ground_truth` takes quotas as a parameter; the Python experiment
  fixes QUOTA=2 (the Python src `run_schedule` also takes quotas).
- Capability table is fixed (CLI/MCP defaults); the Python src accepts
  a custom capability dict.
- Balances are `u8`; invalid formula parameters panic (assert) instead
  of raising ValueError; summary key is an enum, encoded as
  `unverified` or a balances CSV for parity.
