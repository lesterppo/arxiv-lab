# Rust parity leg — Certified Escalation (arXiv:2612.41020)

Zero-dependency port of `../mechanism.py` (Algorithm 1: pairwise
COPY/INDEP/PARTIAL labels, representative partition, joint certificate,
audit; f = weighted coverage + GF(2) rank). `ce-parity` binary reads
`../parity_cases.json` and emits per-case selected/value/accepted/valid/
queries/optimum/surface_value/pairwise_value for Python comparison.

Results (Antigravity VM + local, identical): cargo 9/9 tests pass;
2,400 parity cases, 0 mismatches vs Python. No deliberate divergences
(integer arithmetic, same tie-breaking: singleton-descending, smallest
index). No `target/` committed.
