# 2612.47799 — What Must an Agent Know Before Switching Tools? Certified Recovery after Partial Batch Execution

- Article: https://arxiv.org/abs/2612.47799 (full HTML text read, not
  abstract-only)
- Lane: **B** (Muse agent + Antigravity VM direct, bash-mode dispatch;
  no DeepSeek tokens, no Gemini message into the remote conversation)
- AGENT score: 5 (assigned). Why picked: exact, falsifiable core theorem
  about cross-tool recovery after partial batch execution — directly
  reusable in agent tool-switching logic; mechanism is pure combinatorics,
  exhaustively testable.
- Repo fit: graduated to `src/arxiv_lab/agent/certified_recovery.py` +
  `tests/test_certified_recovery_cpu.py`.

## What was built

Stdlib-only Python mechanism (`certified_recovery.py`): effects as bits,
worlds/belief sets as bitmasks, actions as disjoint `(U, G)` mask pairs
(unconditional append `c+=1`, idempotent guard `c=max(1,c)`), direct
multiplicity simulation (Def. 2 validity: prefix ≤ 1 everywhere,
terminal = 1, for every world in B), Theorem-1 projection criterion on
`(L(B), H(B)) = (∩B, ∪B)`, Corollary-1 `(L,H)`-state BFS solver, and an
independent brute-force plan enumerator. `experiment.py` runs the
preregistered criteria C1–C6 (`PREREG.md`, written before implementation)
and writes elapsed-free `results.json`. Rust port in `rust/` (zero
dependencies): same mechanism, verify binary, unit tests.

## Provenance (what ran where)

- Authored locally; executed in the Antigravity VM (Python 3.12.16,
  cargo/rustc 1.100.0, 4 vCPU) via bash-mode dispatch.
- Transfer: session payload as a gzipped tarball, base64 in chunks over
  the typed bash channel; sha256 verified in the VM before extraction
  (matched local). One chunking bug on the driver side initially dropped
  the final 16 base64 chars; caught by size/sha check, tail appended,
  sha then matched exactly. No public file host, no Drive route.
- One Rust bug found by the parity leg (FNV-1a prime literal had an
  extra zero digit); fixed identically locally and in the VM via sed,
  patched file sha256 matched across both.
- Fetched back sha256-verified: `rust/results.json`, `rust/Cargo.lock`.
  VM `results.json` sha256 equals local — byte-identical.
- Gemini quota (`agy usage`): 100% weekly remaining before and after —
  unchanged, as Lane B requires. Cost: zero model tokens.
- Independent local re-run: Python tests + experiment rerun,
  `results.json` byte-identical across reruns and VM/local.

## Results vs preregistered criteria

| Criterion | Measured | Pass |
|---|---|---|
| C1 exhaustive n≤3, all B × all plans len≤3 | 5,224,620 pairs (n=3: 255 B × 20,440 plans), 0 mismatches | yes |
| C2 exhaustive n=4, all 65,535 B × all plans len≤2 | 435,349,005 pairs, 0 mismatches, 81 (L,H) classes | yes |
| C3 (L,H) collapse | interval pairs = 3^n exact for n=1..5 (3/9/27/81/243); 65,535 belief sets → 81 pairs at n=4; same-(L,H) plan-set disagreements 0 (757 plans, n=3) | yes |
| C4 necessity | all 31 projection strings len≤4 × 3 effect statuses match brute force; only ever-valid shapes ε, G+, UG*; GU/UU/UGU valid nowhere; L-only and H-only witnesses flip validity as predicted | yes |
| C5 solver + Prop. 1 | 2,200 randomized catalogs, 772 solvable, 0 disagreements (existence + min length + plan validity); Prop. 1: each pair solvable in 1 step, full triple unsolvable (solver + brute depth 4), `has(a)` branches solvable | yes |
| C6 randomized + determinism | 20,000 cases n=5..10, 0 mismatches (34 valid plans — random plans are rarely valid; valid side is covered exhaustively by C1/C2); results.json byte-identical | yes |

Python unit tests: 15/15 (VM and local). Rust: 8/8 cargo tests;
verify binary exhaustive n≤3 5,224,620 pairs 0 mismatches, 30,000-case
soak 0 mismatches, parity 2,500 LCG cases digest `70e2115f588ce7dc`
matching Python exactly, 0 mismatches.

## Verdict: SUPPORTED

Theorem 1, Corollary 1 (collapse + solver transition), and Proposition 1
reproduce exactly under exhaustive verification far beyond the paper's
own grid scale for the core criterion (435M belief-set/plan pairs at
n=4). Capped at SUPPORTED, not VERIFIED: the paper's real-world legs
were not reproduced — contract probes on real services, native git
end-to-end recovery, the 288-cell factorial grid, sealed task families,
live frontier-LLM calls, the WAL runtime/verifier, and the speedup
claims. Also untested: conditional read-tree synthesis beyond the
single-query Prop. 1 branch check (Theorem 3 / minimum observation),
cost/permission budgets, `extra(a)` side effects, and any claim that a
real tool's documented contract actually holds — the certificate is
only as good as the adapter-supplied `(U,G)` contract, as the paper
itself states.

## Files

`PREREG.md`, `certified_recovery.py`, `experiment.py`,
`test_certified_recovery.py`, `results.json`, `rust/` (Cargo.toml,
Cargo.lock, src/lib.rs, src/main.rs, tests/, results.json, README.md).
No `target/` committed.
