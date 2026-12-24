# PREREG — arXiv:2612.39085 exact-mechanism test

Paper: arXiv:2612.39085 "Some Things Are Best Left Remembered: The Privacy Cost
of Forgetting in AI Agents" (Igor Santos-Grueiro, 2026-12-23).

Registered before implementation. No criterion below may be changed after
results are seen.

## Scope

We test the exact stochastic mechanism described in the paper's abstract, not
LLM behaviour: (1) deletion of agent memory can reveal more than keeping it,
because deletion resets the randomness that kept choices consistent; price of
forgetting = extra leakage of exact deletion, in bits; (2) when sessions repeat
the same task, a tool storing only a secret seed independent of the user avoids
the price; (3) a memory that only copies past choices never makes deletion worse
than having no memory; (4) empirically the paper reports that deleting halfway
through 15 sessions revealed 0.35 more of the user's 3-5 acceptable options than
keeping (LLM behaviour; we test the exact mechanism, not LLM behaviour).

## MODEL (exact mechanism)

N options; user acceptable set S, |S|=k, S uniform over k-subsets of N. Each
session the agent picks uniformly at random from S unless memory/seed makes it
repeat. Service observes all picks (linked record) and infers S. Leakage in
bits: I(S; A) where A = set of distinct observed picks, |A|=d:
I = log2(C(N,k)) - E_d[log2(C(N-d,k-d))]. Policies over T sessions: KEEP
(copy-memory: first pick repeated all T), DELETE (copy-memory, deleted after
session T/2: second half repeats a fresh independent uniform pick from S), SEED
(deterministic pick = f(secret seed, task) independent of user, same pick even
after deletion; model as: pick uniform from S once, repeated always, deletion
changes nothing), NOMEM (iid uniform pick from S every session).

## PREREGISTERED CRITERIA

C1: E[distinct|KEEP]=1 exactly and E[distinct|SEED]=1 exactly, for all tested
(N,k,T).

C2: E[distinct|DELETE]-E[distinct|KEEP] = 1-1/k exactly (rational arithmetic)
for k=3,4,5 (paper's range) and k=2,10.

C3: Price of forgetting in bits, I_DELETE - I_KEEP > 0 for all tested (N,k)
with 1<k<N, T>=2; and I_SEED - I_KEEP = 0 exactly.

C4: Copy-memory deletion never worse than no memory: I_DELETE <= I_NOMEM for all
tested (N,k,T) grid.

C5: Monte Carlo simulation (seeded, >=200k trials for one config) matches exact
E[distinct] and exact leakage within 3 standard errors / 0.01 bits.

C6: Rust parity: Rust implementation computes E[distinct] and leakage for the
same grid; max abs diff vs Python < 1e-9 (floats) and exact rational E[distinct]
equal.

## Test grid

N in {10, 20, 50}, k in {2, 3, 4, 5, 10} (only k < N), T in {2, 15, 30}.
Additional edge cases (k=1, k=N, T=1) are unit-tested and reported but are not
part of the C1-C4 grid unless explicitly stated.

## Definitions fixed in advance

- DELETE deletion point: after `split = max(1, T // 2)` sessions; for T=1 there
  is no second half, so DELETE degenerates to KEEP (d=1).
- `I_P` is computed from the exact rational distribution of d under policy P:
  `I_P = log2 C(N,k) - sum_d P_P(d) * log2 C(N-d, k-d)`.
- C4 float comparison uses tolerance 1e-12 (differences are expected to be 0 or
  O(1e-2..1) bits, so the tolerance is not load-bearing).
- C5 uses a fixed RNG seed, one config (N=20, k=5, T=15), >=200k trials per
  policy; pass requires |MC - exact| <= 3*SE and <= 0.01 bits for leakage.
