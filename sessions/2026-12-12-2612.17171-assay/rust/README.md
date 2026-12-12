# ASSAY Rust port (arXiv:2612.17171)

Rust second stage of the agent-track session: port of
`src/arxiv_lab/agent/assay.py` (trajectory prefix tree with divergence
nodes, paired SPRT on discordant branch outcomes, exact one-sided sign
test, naive unpaired selection rule, selection metrics). Std only, no
external crates.

## Run

```bash
export PATH="$HOME/.cargo/bin:$PATH"   # wherever cargo lives
CARGO_TARGET_DIR=/tmp/assay-rust-target cargo test --release
CARGO_TARGET_DIR=/tmp/assay-rust-target cargo run --release --bin verify -- parity_cases.txt
```

## Results (2026-12-12, live)

- `cargo test --release`: unit 6/6, deep 6/6 passed. Deep: divergence
  nodes vs brute-force oracle (2000 random pools), SPRT LLR identity +
  tie-insertion invariance + boundary sweep (5000 random configurations),
  SPRT false-accept rate under H0 (4000 trials, < 0.16 at alpha=0.10),
  sign test vs exact Pascal-triangle oracle + monotonicity (all n<=60),
  metrics/naive-z properties (2000), soak (200k trajectories, 1e6 SPRT
  updates) + 8-thread identity for stateless functions.
- Parity: `gen_parity.py` (session root) generates 300 random cases
  (trajectory pools/divergence queries, SPRT pair sequences, sign-test
  counts, naive rates, selection vectors) + Python-expected signatures;
  `verify` reproduces them: **300/300, 0 mismatches** under numeric
  comparison (divergence signatures/counts exact; floats tol 1e-9).

## Deliberate divergences from Python

- Sign test uses the binomial pmf recurrence instead of `math.comb`
  exact integers; deep test bounds error vs Pascal oracle at 1e-9 for
  n<=60, parity tolerance covers the rest.
- Invalid SPRT parameters panic (assert) instead of raising ValueError.
- Trajectory tokens are `u8` step flags; Python accepts any hashable
  token sequence. Divergence semantics are identical for flag tokens.
- Signature float formatting differs in exponent padding (e-4 vs e-04);
  parity comparison is numeric, not string.
