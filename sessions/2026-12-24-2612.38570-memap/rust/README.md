# MemAP Rust second stage (arXiv:2612.38570)

Port of `src/arxiv_lab/memory/memap.py` policy core (return-grounded
values, violation-rate admissibility mask with sim^4 kernel, novelty
bonus, lazy-decay sufficient statistics). No dependencies.

- `cargo test --release` — 8/8 unit tests (similarity, mask,
  context-specific mask, novelty, decay, advisory, all-masked
  fallback, 100k soak).
- `./target/release/memap verify` — bandit sim, 20 seeds x 3000
  episodes, own xorshift RNG: memap return 0.6701, violations 95.1,
  post-shift 0.6018 vs advisory 0.6157 / 126.5 / 0.4884. VERIFY_OK.
- `python3 parity.py` — 300 random observe/query sequences vs Python:
  0 mismatches (chosen action exact, values within 1e-9).

Deliberate divergence: BTreeMap (sorted) cell iteration vs Python dict
insertion order; float sums may differ in last ulps only. Contexts are
integer feature vectors instead of arbitrary hashables.
