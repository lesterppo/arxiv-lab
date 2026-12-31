# PREREG — 2612.47799 Certified Recovery after Partial Batch Execution

Lane B (Muse agent + Antigravity VM direct, no model). Written BEFORE
implementation. Full text fetched from arXiv HTML (not abstract-only).

## Paper claim under test (core mechanism)

After a batch tool call partially executes and the original endpoint is
gone, fallback actions map to disjoint unconditional-append `U(a)` and
cross-history idempotent-guard `G(a)` target sets over effects `E`, with a
nonempty belief set `B ⊆ 2^E` of observation-compatible committed-effect
worlds. A fixed write plan `π` is valid for `B` iff for every `w ∈ B` and
every effect `e`: prefix multiplicity `c_e^(t)(w) ≤ 1` for all `t`, and
terminal `c_e^(m)(w) = 1` (Def. 2; `U`: `c+=1`, `G`: `c=max(1,c)`, Def. 1).

Theorem 1: `π` valid for `B` iff for every `e`, `proj_e(π)` (the U/G
subsequence touching `e`) satisfies exactly one of: (1) empty and
`e ∈ L(B)=∩B`; (2) in `G+`; (3) in `UG*` and `e ∉ H(B)=∪B`.
Corollary 1: validity depends on `B` solely through `(L(B),H(B))`; at most
`3^|E|` interval pairs; `(L,H)`-state solver transition: action admissible
iff `U(a) ∩ H = ∅`, then `L,H |= U(a)∪G(a)`, goal `L=E`.
Proposition 1 (T04): `E={a,b,c}`, `B={{a},{b},{c}}`,
`U(t_i)={i}`, `G(t_i)=E\{i}` — every 2-world subset has a valid plan,
the full `B` has none; one `has(a)` query resolves both branches.

Out of scope (not reproduced, caps verdict): contract probes on real
services, git end-to-end benchmark, 288-cell grid, sealed task families,
live frontier-LLM calls, WAL runtime/verifier, speedup claims.

## Criteria (fixed before implementation)

- **C1 Theorem-1 equivalence, exhaustive small n.** For `|E| = 1,2,3`:
  ALL nonempty belief sets `B` × ALL plans of length ≤ 3 over ALL
  `3^|E|` actions (each effect ∈ {untouched,U,G}): brute-force validity
  (direct multiplicity simulation per world; singleton decomposition
  unit-tested against direct simulation) equals the projection
  criterion on `(L(B),H(B))`. Pass: 0 mismatches.
- **C2 Theorem-1 equivalence, exhaustive n=4.** ALL 65,535 nonempty `B`
  × ALL plans of length ≤ 2 over all 81 actions, exact set comparison
  (valid-B set by simulation vs criterion-valid B set). Pass: 0
  mismatches; pair count reported.
- **C3 (L,H) collapse.** Number of distinct `(L,H)` pairs equals `3^n`
  for n=1..5 (interval enumeration); at n=4 all 65,535 belief sets map
  onto exactly 81 pairs; at n=3, belief sets sharing `(L,H)` admit
  identical valid-plan sets over all plans of length ≤ 2 (explicit
  grouping check). Pass: exact counts, 0 plan-set disagreements.
- **C4 Necessity / counterexamples.** (a) Projection-string
  classification: every string over {U,G} of length ≤ 4 × every effect
  status (in L / in H\L / outside H) matches brute simulation, and the
  only ever-valid shapes are `ε` (needs e∈L), `G+`, `UG*` (needs e∉H);
  in particular `GU` (paper T14), `UU`, `UGU` are invalid for every B.
  (b) L/H-difference witnesses: same plan valid for one belief set and
  invalid for another differing only in L (empty-plan witness) and only
  in H (single-U witness), verified by simulation. Pass: all exact.
- **C5 Corollary-1 solver + Proposition 1.** `(L,H)`-BFS solver
  (existence + minimum plan length) agrees with brute-force plan
  enumeration on randomized catalogs (`|E|≤5`, catalog ≤ 6 actions,
  ≥ 2,000 instances, depth bound ≥ |E|). Proposition 1 instance: each
  2-world subset solvable by `[t_k]`, full B unsolvable (solver +
  brute force to depth 4), `has(a)` branches both solvable. Pass: 0
  disagreements, Prop. 1 exact.
- **C6 Randomized larger sweep + determinism.** ≥ 20,000 random
  `(B, π)` cases, `|E| ∈ 5..10`, direct per-world simulation vs
  criterion: 0 mismatches. `results.json` elapsed-free and
  byte-identical across reruns and across VM/local.

## Verdict rule

All C1–C6 pass → SUPPORTED (capped: real-service/LLM/git legs not
reproduced). Any criterion mismatch → NEGATIVE if it refutes the
theorem as formalized, PARTIAL if only solver/Prop.1 legs fail,
INCONCLUSIVE if execution cannot complete. Rust leg only if Python
passes; failed Rust never overturns Python.
