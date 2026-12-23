# BeliefGraph Rust second stage (2612.36217)

Port of `src/arxiv_lab/memory/beliefgraph.py` (deterministic contract
layer). `cargo run --release` = verify: mirrors the Python benchmark
(single_detect=30 single_repair=30 cross_detect=30 cross_repair=30
contested_ok=15 owner_ok=15 fp=0 recall=90 decisions=120) plus a
200,000-write soak (330,333 decisions, serving invariants hold).
Unit tests: 2 passed. Parity (`python3 parity.py` after release
build): 300 random write sequences, decisions + final serving
compared against Python, 0 mismatches.

Deliberate divergences from Python (behavior-identical on the tested
surface, parity-verified):
- Cross-topic implications support the greater-than form
  `value(attr_b) > value(attr_a)` only; Python takes an arbitrary
  predicate. The benchmark rule (vendor_cost > budget_cap) is this form.
- Write-time scan uses an entity index instead of Python's full scan;
  conflicts only occur within a linked page (same entity), so outcomes
  are identical (soak would be O(n^2) otherwise).
