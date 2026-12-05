# LongMemOS — Rust second stage (arXiv:2612.04831)

Std-only Rust port of `src/arxiv_lab/memory/longmemos.py`: append-only
store with SHA-256 hash chain (implemented from spec, no crates), 32 KiB
UTF-8 chunking, deterministic extraction, supersedes chains, lexical +
graph retrieval paths, the three baselines, and the seeded synthetic
world (SplitMix64, identical generation order).

## Run

```bash
cargo test --release --offline   # 6 unit + 6 deep
./target/release/longmemos verify   # mirrors the Python CPU test
./target/release/longmemos parity   # integer counts for Python comparison
./target/release/longmemos soak 2000
```

## Results

- `verify`: PASS. Benchmark (200 users × 240 turns) counts identical to
  Python: longmemos cur 14352/14352, upd 4424/4424, prev 4424/4424;
  rag_top1 cur 10981/14352, upd 1053/4424, stale 3371; rolling_summary
  cur 4763/14352; truncated40 cur 3931/14352, prev 217/4424.
- Parity: **0 mismatches** — all integer counts, the hash-chain sample
  (`e22b4912…`), and `sha256("abc")` known vector.
- Deep tests: property sweep over 200 random histories (current/previous
  vs ground truth, chain verify, exact abstention), exhaustive 3-turn
  histories (64 sequences), unseen-phrasing degradation, summary
  structural limits, thread identity (4 threads), soak 2000 users ×
  240 turns (480k turns) holding the ordering.

## Deliberate divergences from Python

- `extract_fact` is hand-written string parsing (std has no regex);
  agreement with the Python regexes is checked on all templates,
  chatter, and unseen phrasing in unit tests.
- SHA-256 is implemented from the spec in Rust vs `hashlib` in Python;
  verified against known vectors and the chain sample.
- No other divergence: world generation consumes the RNG stream in the
  identical order, including short-circuit draws.
