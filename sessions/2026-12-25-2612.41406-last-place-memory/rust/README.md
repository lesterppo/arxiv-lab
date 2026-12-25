# Rust port — last-place memory / prepaid account (arXiv:2612.41406)

Zero-dependency Rust port of the session `mechanism.py` core: prepaid
loss account (paper Table A1), oracle-selector bound (Thm. 3),
net-gain / break-even formulas (Prop. 6). Lane A of the 2026-12-25
arxiv-lab 3-lane run. Python stays the primary verdict carrier
(WORKFLOW §4.4); this leg checks parity and the invariant at scale.

## Layout

- `src/lib.rs` — `PrepaidAccount`, `selector_gain_bound`, `net_gain_v`,
  `break_even`, plus 9 unit tests.
- `src/main.rs` — verify/parity binary: `--verify` runs self-checks
  (worked example, tightness, 800-case selector grid); no argument
  reads parity cases on stdin (CASE/S/E/A/H/END protocol, see header).
- `tests/parity.rs` — 3 integration tests: dirty-stream invariant soak
  (4 budgets × 4000 steps), 20,000-case selector sweep, suspension.
- `results.json` — parity/verify numbers (from session experiment C7).
- `Cargo.toml`, `Cargo.lock` — no dependencies; `target/` not banked.

## Results

- `cargo test --offline`: 12/12 pass (9 unit + 3 integration).
- `--verify`: ALL VERIFY PASS.
- Python-vs-Rust parity: 2,500 seed-generated account cases (admission
  bitstrings + final U/N/Z), 0 mismatches, max abs diff 6.9e-18
  (session `experiment.py` C7).

## Known divergences from Python

- Invalid inputs panic (`assert!`) instead of raising `ValueError`;
  the parity protocol only feeds valid inputs.
- The `LastPlaceRule` issue-level wrapper is Python-only; the Rust leg
  ports the account + formulas it is built from (admission, ending,
  assessment, external harm, selector bound), which is where the
  arithmetic lives. No numeric divergence observed.

## How to run

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --offline
cargo build --release --offline
./target/release/lastplace41406 --verify
```
