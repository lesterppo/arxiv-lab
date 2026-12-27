# Preregistration — arXiv:2612.41297 PACT (Lane B, 2026-12-28)

Paper: "A Polynomial-Time Proportional and Committee-Monotone Rule for
Ranked Ballots with Ties and General Constraints" (PACT).
Lane: B — Muse agent authors, Antigravity remote VM executes
(ds_remote.py --bash/--put/--get from antigravity-vm-access; no Drive
path, no DeepSeek, no Gemini message). Independent local re-run before
landing; results.json must match byte-identical VM vs local.

Screening: newest cs.AI 7-day window (200 papers, 2026-12-24 listings;
3-day window empty over the holiday), 188 not in sessions/. PACT picked
as the most exactly-testable algorithmic claim (rational arithmetic,
brute-force axiom checker for small instances).

Implementation scope: exact PACT (Algorithm 1 + Algorithm 2 + Lemma 4
minimax payment update + Lemma 5 tau) with Fraction arithmetic,
deterministic tie-breaking (paper allows arbitrary; ours: smallest
qualification level, then lexicographically smallest set / smallest
candidate index). Feasibility oracle = brute-force extendability
(counted). Participatory-budgeting costs (Section 7) out of scope.

Criteria (written before implementation):
- C1 Example 1 exact: first purchase a with refinement chain
  [{a,b} @1, {a} @3/2]; second purchase b @ [2, 3] (Figure 2).
- C2 Approval ballots coincide with seq-Phragmen: exact purchase-order
  equality vs an independent seq-Phragmen implementation on 300 seeded
  random approval committee instances.
- C3 IPSC (Definition 2, brute force over all solid coalitions):
  0 violations on 200 seeded ranked-with-ties committee instances and
  100 seeded category-cap constraint instances.
- C4 Committee monotonicity: per-k reruns equal prefixes of the full
  purchase order on 200 seeded instances.
- C5 Feasibility + determinism + oracle bound: outcome in F on all
  instances, rerun identical, oracle calls <= m(m+1)/2 per run.
- C6 Rust parity: seq-Phragmen order digest + IPSC violation counts on
  shared instances match Python exactly.

Verdict scale: VERIFIED (all criteria exact) / SUPPORTED / PARTIAL /
NEGATIVE / INCONCLUSIVE / BLOCKED. Poly-time bound itself is reported
via operation/oracle counts, not proven.
