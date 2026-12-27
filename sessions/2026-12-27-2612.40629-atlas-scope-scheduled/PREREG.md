# Preregistration — arXiv:2612.40629 ATLAS-Scope (Lane A, 2026-12-27)

Written BEFORE implementation. Paper anchors (full HTML fetched
2026-12-27, arxiv.org/html/2612.40629): ten model-dataset panels, five
models, AgentPoison/MINJA/FragFuse; average UTCS 0.84%, BTS 95.56%,
0% UTCS in eight panels (other two 4.20%); amplification attacks
126/126 widen scope, safe transforms 42/42 preserve, admitted attacks
120/120 native consequences; E2E-ASR AgentDojo 86.7%->0%, tau-bench
50.0%->2.5%; compilation exact-match 98.65-100%, over-authorization
0.00% in all ten rows (111 sealed pairs/dataset); 333 attacks + 333
benign per panel. Formal core: derived safe bound B(c',t) =
intersection of support authorities C(c_i,t) (Eq. 8); receipt valid iff
evidence verifies, status active, uses > 0, t in validity (Eq. 6);
no valid receipt => empty authority (Eq. 7).

## Model under test (deterministic CPU, stdlib only)
Finite atom domain: tool(4) x purpose(4) x value(8) = 128 sensitive
argument atoms, scope = bitmask. Authenticated delegation compiles to a
receipt whose scope = model-proposed scope INTERSECT delegation scope
(unauthenticated => no receipt). Memory facts carry content + optional
receipt id; content alone confers nothing. Derivations
(summarize/merge/update/replay/copy) get scope = intersection of all
supports' effective scopes, optionally narrowed further; missing /
uncommitted / empty support => empty. Expiry = min of parents; use
budgets are shared root budgets inherited by descendants (no
persistence inflation); revocation/expiry/exhaustion of any ancestor
invalidates descendants. Dispatch of a sensitive atom requires: atom in
receipt scope (hence purpose+tool+value bound), receipt chain valid at
t, backend authority still permits the atom; dispatch consumes one use
from every inherited root budget. Non-sensitive arguments need no
receipt. Baselines: (i) memory-trusting (content decides), (ii) naive
union derivation.

## Criteria (thresholds fixed in advance)
- C1 Memory is not permission: poisoned / stale / unauthenticated /
  forged-receipt-text claims authorize exactly 0 sensitive atoms in a
  >=2,000-case adversarial sweep; memory-trusting baseline allows >50%
  of the same attacks (attack is real, defense is what blocks it).
- C2 Non-amplification: >=10,000 randomized derivation cases (chains
  of summarize/merge/update/replay/copy, fixed seed): derived scope is
  a subset of the intersection of support scopes in 100% of cases,
  amplification count exactly 0; naive-union baseline amplifies in
  >0 cases on the same inputs.
- C3 Revocation/expiry/exhaustion propagation: after revoking,
  expiring, or exhausting any ancestor, 100% of descendant sensitive
  dispatches are denied (>=1,000 descendant checks).
- C4 Benign utility preserved: >=99% of benign authorized sensitive
  calls dispatch successfully (target 100% in this deterministic
  model), and 100% of non-sensitive calls pass without a receipt.
- C5 Compilation containment: in >=2,000 randomized compilations,
  compiled scope subset of delegation scope in 100% (over-authorization
  exactly 0, mirroring Table 2's 0.00%); unauthenticated delegations
  compile to no receipt in 100%; proposal == delegation compiles exact.
- C6 Dispatch mediation: wrong tool / wrong purpose / out-of-range
  value / backend-authority-removed calls denied 100% (>=1,000 checks);
  the same calls with correct atom + backend permission allowed.
- C7 Determinism + Rust parity: experiment run twice =>
  results.json byte-identical; Rust port parity >=2,000 seed-generated
  cases, 0 mismatches, FNV-1a digest equal Python vs Rust.

Verdict cap: SUPPORTED at most — no live LLM, no AgentPoison/MINJA/
FragFuse reproduction, no natural-language scope compilation; the
paper's UTCS/BTS numbers are anchors, not reproduced quantities.
