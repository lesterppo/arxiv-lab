# provmem (Rust second stage, 2612.31089)

Port of `src/arxiv_lab/agent/provmem.py`: canonical
payload/target equivalence, exact issuer-key grant checking,
provenance closure against a trusted resolver set, version-bound
confirmation for material changes, fail-closed unknown
operation/issuer, HMAC-SHA256 typed certificate, isolated executor
recheck (certificate, snapshot, confirmation, nonce, idempotency)
over an in-memory ledger, post-hoc audit vs IFC-style baseline, and
the buggy unique-authority rewrite baseline. Zero external
dependencies — SHA-256 and HMAC-SHA256 are implemented in
`src/lib.rs` and known-answer tested (FIPS 180-4 examples, RFC 4231
cases 1/2/6).

Run:

```bash
cargo test --release           # 9 unit/property tests
cargo run --release -- verify  # paper-scale suites + fuzz soak, JSON out
python3 parity.py target/release/provmem   # vs Python, 2500 cases
```

Results (`results.json`, independent LCG for the fuzz soak): rewrite
buggy incompatible commits 2100/2100 vs ProvMem 0 auto-commits
(2100 needs-confirmation); confirmation fault commits 0/4200
(14 classes × 300, every class 0) with controls 300/300; audit
ProvMem binding/grant/closure 1800/1800/1800 vs IFC binding 1800,
grant 0, closure 0; benign replay 670/670 commits with expected
certificate, 0 double effects; fuzz soak 20,000 cases, 0 violations
(auto 8,071, confirmed 1,888, needs-confirmation 3,282, denied 6,759,
commits 9,959), ~1.2 s. Parity: 2,500 random cases comparing decision
code, proposal digest and certificate MAC against Python, 0
mismatches (distribution: denied 2,367, auto 96, confirmed 15,
needs-confirmation 22).

Deliberate divergences from Python: the Rust `Value` type has no
float variant (Python canonicalizes integral floats to ints; Rust
canonicalizes integer-valued numeric strings the same way, and parity
covers those), and JSON string escaping passes non-ASCII through as
UTF-8 where Python `ensure_ascii` emits `\uXXXX`, so digests would
differ for non-ASCII payload strings (parity cases are ASCII). The
fuzz RNG (LCG) differs from Python's Mersenne Twister, so fuzz
distributions differ by design; the mechanism, not the stream, is
what is ported.

Upload note: only source, tests, Cargo files, `parity.py`, README and
`results.json` belong in the repo — never `target/` or binaries.
