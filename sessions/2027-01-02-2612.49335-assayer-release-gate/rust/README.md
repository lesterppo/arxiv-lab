# Assayer Release Gate — Rust Second Stage (`arXiv:2612.49335`)

Zero-dependency Rust port of `../assayer_gate.py` implementing:
- `SplitMix64` deterministic PRNG (bit-exact with Python)
- `WriteGuard v2` pure action guardrail (`check_write_guard`)
- Exact Clopper-Pearson upper confidence bound (`clopper_pearson_upper`) and zero-flip sample-size bound (`min_zero_flip_scenarios`)
- Paired cluster-bootstrap non-inferiority, latency-ratio, budget, guardrail, provenance, and stratified release gate (`evaluate_release_gate`)

## Known Divergences
- `BuildContract` / `PreregBinding` SHA-256 hashing is kept in Python only (zero-dependency Rust omits SHA-256 to avoid extra crates).
- `lgamma_approx` uses a Lanczos approximation (~1e-15 relative accuracy) in place of Python's `math.lgamma`.
- Parity check compares `evaluate_release_gate` outputs formatted to 6 decimals over 2,500 random cases via FNV-1a 64-bit digest.

## Verification Results
- `cargo test`: **5/5 passed**
- `cargo run --release -- verify 25000`: `soak_cases=25000 violations=0 digest=dc43802e87d38496`
- `cargo run --release -- parity 2500`: `parity_cases=2500 fnv1a64=4795ca26af37cb5d`
- Python matching 2,500-case parity: `parity_cases=2500 fnv1a64=4795ca26af37cb5d` (**bit-exact match**)
