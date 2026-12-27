# 2612.41297 — PACT (Lane B, 2026-12-28)

Paper: *A Polynomial-Time Proportional and Committee-Monotone Rule for
Ranked Ballots with Ties and General Constraints* (PACT: Purchasing
with Adaptive Contributions over Time).

Lane B: Muse agent authored exact rational-arithmetic PACT
(Algorithm 1 + Algorithm 2 + Lemma 4 minimax update + Lemma 5 tau),
independent seq-Phragmen, and a brute-force IPSC checker
(Definition 2); executed in the Antigravity remote VM via
antigravity-vm-access bash-mode dispatch (no DeepSeek, no Gemini
message, no Drive path). Session tarball reached the VM via a
sha256-verified public file host after typed-channel `--put` proved
throughput-bound (~150s per 2KB chunk, timed out at 600s); results
fetched/verified by hash. Gemini quota unchanged (100% before/after).

## Criteria vs results (preregistered in PREREG.md)

- C1 Example 1 exact: **pass** — order [a, b], chains
  [{a,b}@1, {a}@3/2] then [{a,b}@2, {b}@3], matching Figure 2.
- C2 Approval = seq-Phragmen: **pass** — 300/300 seeded instances,
  exact order equality, digest `183afbfdd25aa8ae`.
- C3 IPSC brute force: **pass** — 0 violations / 200 ranked-ties
  committee instances; 0 / 100 category-cap instances.
- C4 Committee monotonicity: **pass** — 200/200, per-k reruns equal
  full-order prefixes.
- C5 Feasibility/determinism/oracle: **pass** — max oracle ratio
  exactly 1 vs the m(m+1)/2 bound (bound is tight; duplicate
  available() computation initially exceeded it, fixed by caching per
  partial outcome as the paper assumes).
- C6 Rust parity: **pass** — cargo in VM recomputed approval digest
  `183afbfdd25aa8ae` and IPSC 0/60 shared instances.

VM `results.json` sha256 `a4c8e6fc…` byte-identical to local re-run;
`instances.txt` identical. Unit tests 5/5 both sides.

## Verdict: VERIFIED

All preregistered criteria exact. Limits: small instances only
(brute-force axiom/oracle), deterministic tie-breaking where the paper
allows arbitrary choices, participatory-budgeting costs (Section 7)
not tested, polynomial-time bound evidenced by oracle/operation
counts rather than proven. Screening: 200 newest cs.AI (7-day window,
2026-12-24 listings), 188 fresh; PACT picked for exact testability.
