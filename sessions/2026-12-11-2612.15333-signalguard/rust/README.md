# SignalGuard Rust port (arXiv:2612.15333)

Rust second stage of the agent-track session: port of
`src/arxiv_lab/agent/signalguard.py` (append-only hypothesis ledger,
Li-Ji effective tests, Bonferroni/BH, certification, Fisher exact).
Std only, no external crates.

## Run

```bash
export PATH="$HOME/.cargo/bin:$PATH"   # wherever cargo lives
CARGO_TARGET_DIR=/tmp/sg-rust-target cargo test --release
CARGO_TARGET_DIR=/tmp/sg-rust-target cargo run --release --bin verify -- parity_cases.txt
```

## Results (2026-12-11, live)

- `cargo test --release`: unit 5/5, deep 4/4 passed. Deep: m_eff bounds
  sweep (2000 random eigenvalue sets), BH vs brute-force oracle +
  monotonicity (2000), Fisher vs exact integer-binomial hypergeometric
  (4096 small tables, tol 1e-9), 1e6-record ledger soak + 8-thread
  identity for stateless functions.
- Parity: `gen_parity.py` (session root) generates 300 random cases
  (m=1..120, skewed p-values, trace-normalized eigenvalues, Fisher
  tables) + Python-expected signatures; `verify` reproduces them:
  **300/300, 0 mismatches** under numeric comparison (m_eff/threshold/
  certified/BH exact; Fisher tol 1e-9).

## Deliberate divergences from Python

- Fisher exact uses a Lanczos lgamma approximation (std has no lgamma);
  Python uses `math.lgamma`. Parity tolerance 1e-9 covers it; deep test
  bounds error vs exact binomial oracle at 1e-9.
- Invalid p-value panics (assert) instead of raising ValueError.
- Signature float formatting differs in exponent padding (e-4 vs e-04);
  parity comparison is numeric, not string.
