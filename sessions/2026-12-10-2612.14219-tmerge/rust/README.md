# Rust second stage — TMerge (arXiv:2612.14219)

Std-only Rust port of the Python mechanism
(`src/arxiv_lab/multiagent/tmerge.py`): concurrent agents on workspace
forks, naive last-writer-wins merge, and TMerge validated replay
(re-execute cheap tool calls on the latest committed workspace, reuse a
recorded model reply iff the rebuilt input hash — FNV-1a over the same
canonical encoding as Python — is unchanged, else re-call the model).

## Run

```bash
export PATH="$HOME/.cargo/bin:$PATH"   # wherever cargo lives
CARGO_TARGET_DIR=/tmp/tmerge-rust-target cargo test --release
CARGO_TARGET_DIR=/tmp/tmerge-rust-target cargo run --release --bin verify -- parity_cases.txt
```

## Results (2026-12-10)

- `cargo test --release`: unit 5/5, deep 4/4 passed.
  - unit: hash/reply determinism + input sensitivity, no-conflict zero
    re-calls + naive exact, high-conflict TMerge exact / naive < 10%,
    moderate-conflict savings, single-agent/empty.
  - deep: 2,000-group property sweep over p ∈ {0, .1, .3, .5, .7, .9, 1}
    (TMerge == serial oracle always; re-calls + reused = steps),
    exhaustive 256 read/write patterns (2 agents × 2 steps × 2 keys;
    TMerge exact everywhere, naive diverges somewhere), soak
    (64 agents × 200 steps at p=0.5, exact), thread identity
    (8 threads, identical result).
- `verify`: **parity 300 cases, 0 mismatches** (serial/naive/TMerge
  final workspaces, recall/reuse counts, wall costs vs the
  Python-generated `parity_cases.txt`, 75 cases per conflict regime);
  internal seeded suite (400 groups/regime, own RNG): p=0 naive 1.0000 /
  TMerge 1.0000 / recall 0.0000 / 2.709×; p=0.2: 0.2125 / 1.0000 /
  0.3245 / 1.435×; p=0.5: 0.0350 / 1.0000 / 0.6177 / 1.032×;
  p=0.9: 0.0050 / 1.0000 / 0.7134 / 0.937×. VERIFY PASS.
  See `results.json`.

## Deliberate divergences from Python

1. **RNG stream**: internal suites use a xorshift64* RNG, Python uses
   `random.Random`; group draws differ, structure and regimes mirror.
   Exact cross-language equality is carried by the parity file instead.
2. **Integer width**: Rust uses `i64`/`u64`, Python bigints. All values
   are bounded (replies mod 1,000,003, hash masked to 64 bits), so
   results are identical for every input the generator/parity produces;
   `rem_euclid` matches Python `%` for the positive modulus.
3. No other behavioural divergence: hash encoding, model function,
   cost constants (model 100 / tool 1) and wall accounting are identical.
