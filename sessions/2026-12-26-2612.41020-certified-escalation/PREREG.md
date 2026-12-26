# Preregistration — arXiv:2612.41020 Certified Escalation (written before implementation)

Paper: "Surface, Pairwise, or Joint: When to Escalate Context Selection under
Reducible Uncertainty" (Qi, He, Zhang, Xu, 2026-12-24). Lane B, 2026-12-26:
Muse authors locally; execution in Antigravity VM (devbox) via
`ds_remote.py --bash` only — no DeepSeek tokens, no Gemini message (zero
quota/API). Full text retrieved (arXiv HTML); mechanism follows Algorithm 1
and Theorems 1–6 / Proposition 2 (certificate soundness) as stated there.
AGENT 5 / TUNE 2.

## Mechanism as operationalized (exact queries, integer arithmetic)

Objective f(S) = weighted coverage of latent facts + GF(2) rank of parity
masks — a normalized monotone submodular function (sum of a coverage
function and a matroid rank function), standing in for retained task
information I(Z; Y_S) under the paper's conditional-independence model.
Each message e = (cover_mask over weighted facts, gf2_mask); singleton
value f({e}). All values are integers (unit = 1 fact/bit; paper's ln 2
factor dropped, ratios unchanged).

Certified Escalation (Algorithm 1): drop zero-singleton items; classify
every pair COPY (f(pair)=max singleton) / INDEP (f(pair)=sum) / PARTIAL
(otherwise); COPY connected components, one max-singleton representative
per component (tie: smallest index) forming R; partition valid iff COPY
pairs form cliques and cross-block pairs are all INDEP. If valid and the
one joint query accepts, f(R) = sum of singleton values over R, return the
top-min(K,|R|) representatives and stop. Otherwise audit: scan top-K of R
then remaining R (singleton-descending, tie index), add e iff marginal
f(U+e) > f(U), stop at |U|=K. Query counts: n singletons, C(m,2) pairs
(m = nonzero-singleton items), 1 joint iff valid partition, <= |R| audit.

Baselines: surface = top-K by singleton score (tie index; no pair queries);
pairwise = representative top-K (copy-merged, no joint query/audit).
Oracle: brute-force optimum over |S|<=K.
Compression: unit-word facts, word budget B; a compressor applied only to
the selected window retains at most min(B, f(S)) and exactly t<= that for a
lossy compressor; decomposition f(S*)-f_tilde = [f(S*)-f(S)] omission +
[f(S)-f_tilde] compression loss (Theorem 5).

Families: copy construction (K restatements of one bit + K private facts,
surface tie order puts copies first); pairwise-recap menu (K distinct
nonzero GF(2) masks of rank r + K-r private facts, budget K, recaps first);
disjoint copy-plus-recap (copy blocks + recap menu + private facts on
disjoint coordinates, unit values, K <= r + #blocks + #private).

## Criteria (thresholds fixed before implementation)

- C1 Certificate soundness: >=10,000 random monotone-submodular instances
  (mixture: copy-block coverage, general weighted coverage, coverage+rank,
  recap) vs brute-force oracle: whenever CE accepts, selected value =
  optimum (0 violations); accepts >= 1,000 and rejects/invalid >= 1,000 so
  both branches are exercised; accepted branch uses exactly 1 joint query
  and 0 audit queries.
- C2 Surface limit (Thm 2, Prop 3): K=2..12 copy construction: surface
  ratio exactly 1/K, CE ratio exactly 1; random-selection expected ratio
  by exact enumeration (K<=8) equals 1/K + (K-1)/(2K) exactly (rational).
- C3 Pairwise limit (Thm 6): recap cells (r,K) in {(2,3),(3,6),(3,7),
  (4,10),(5,20),(6,63)}: every pair INDEP, pairwise ratio exactly r/K,
  joint certificate rejects, CE audit ratio exactly 1; singleton+pair
  table identical to the all-private instance with the same labels.
- C4 Audit families (Thms 3–4): >=2,000 randomized recap and disjoint
  copy-plus-recap instances (small enough for brute force, plus large
  recap cells checked against the K bound): CE value = optimum in all;
  audit queries <= n; total queries = n + C(m,2) + joint + audit exactly.
- C5 Compression separation (Thm 5): >=2,000 random instances/windows/
  compressors: identity holds exactly, both terms >= 0, omission term
  invariant across compressors on the same window, no compressor output
  exceeds f(S) (omission unrecoverable), and the paper's K=B=4 example
  reproduces (omission 3, perfect-compression loss 0; distinct-facts
  window omission 0, keep-2 compressor loss 2).
- C6 Query hierarchy / escalation discipline: on the C1 sweep, joint
  query spent iff partition valid; audit only on reject/invalid; audit
  queries <= |R|; any PARTIAL pair makes the partition invalid (never silently
  merged into a certified branch — checked; a PARTIAL pair can sit inside
  a COPY-linked component transitively, which is exactly the invalid case); zero-singleton items never
  selected.
- C7 Rust parity: >=2,000 shared deterministic cases evaluated by Python
  and the Rust binary: 0 mismatches (selected set, value, accepted,
  valid, query counts, brute optimum, surface/pairwise values); cargo
  unit tests pass.
- C8 Determinism: experiment re-run inside itself produces identical
  summary hash; results.json elapsed-free (VM vs local byte identity
  checked by driver after fetch).

Edge/adversarial unit tests (not criteria): K=0, K>=n, empty pool, all
zero-singleton, duplicate exact copies, PARTIAL overlap (weighted coverage
sharing a fact), XOR triple (all INDEP, joint rejects, audit drops one),
invalid partition (COPY chain with non-COPY ends; cross-block PARTIAL),
weighted copy block (representative = max singleton), tie-breaking
determinism, validation errors (negative weights, K<0).

Verdict cap SUPPORTED: exact-oracle mechanism only — prompted-judge /
LongMemEval-S / controlled-history accuracy claims (0.705->0.840 etc.)
and judge-error bound are not reproduced (no LLM in this leg); the
objective is coverage+rank, not measured mutual information of real
messages.
