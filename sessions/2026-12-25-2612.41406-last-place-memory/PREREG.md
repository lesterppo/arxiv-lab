# PREREG — arXiv:2612.41406 last-place memory exact-mechanism test

Paper: arXiv:2612.41406 "Memory in the Last Place: Stored Records for
Coding Agents with a Bounded Net Loss" (submitted 2026-12-24).
Lane: **Lane A — Muse + Muse VM** (local only), 2026-12-25 3-lane run.
Scores assigned by driver: AGENT 5 / TUNE 2.

Registered: 2026-12-25T04:27:06Z, BEFORE any implementation or run.
No criterion below may be changed after results are seen. (Abstract in
papers.json and HTML full text at arxiv.org/html/2612.41406 were read
before registration; no code existed.)

## Scope

We test the exact mechanism (Algorithm 1, §2.3–2.5, Appendix A:
Proposition 1 preservation, Proposition 2 identifiable gain, Theorem 3 /
Corollary 4 oracle-selector bound, Proposition 6 net gain / break-even,
Theorem 7 / Lemma 1 prepaid account, Corollary 8 two accounts), NOT the
LLM-empirical leg (Qwen3.5-4B / Qwen2.5-1.5B on 274 MBPP+ + 108
HumanEvalFix functions; net gain 0.461 [0.346, 0.576]; budget-5 replay
max net loss 4.0 vs 30.8 without over 400 streams), which needs the
authors' logged LLM outputs. Where empirical anchors are used (C4) they
calibrate a stated simulation only; that cannot reproduce the LLM leg,
so the verdict ceiling is SUPPORTED.

Mechanism fixed in advance: reward 1 correct / 0 incorrect-flagged /
−L incorrect-accepted (worst-case harm M ≥ L, reserve a = 1+M); memory-free
plan first (baseline + optional clean-context retry), record retrieved
only after all memory-free attempts fail verifier, last attempt in clean
context kept only if accepted (Q=1); each extra-attempt source has a
prepaid account, budget B, available U, admission only if U ≥ c+a
(cost cap c), deduct c+a at start, refund (c−e)+ plus a if not returned
at end (actual cost e), assessment replaces credit ℓ (initially −a for a
returned attempt) by ℓ′ with U += ℓ′−ℓ, never lowering U below 0;
uncovered loss Z accumulates cost-over-cap (e−c)+, harm beyond reserve
(−a−d)+, external harm z, and assessment overcredit (ℓ′−d)+ − (ℓ−d)+,
exactly per Table A1. d = y − g (attempt reward minus replaced-solution
reward, g∈{0,1} for a rejected memory-free solution; unassessed replaced
solution counted correct, g=1, in the conservative credit).

## PREREGISTERED CRITERIA

C1 (Preservation + identifiable gain, Props. 1–2): on an exhaustive grid
plus ≥20,000 seeded random issues (adversarial records included: records
that would flip a passing solution to −M), whenever the memory-free
solution is accepted (S=1) the returned reward equals it exactly, no
record is retrieved and no account is charged (0 violations). A correct
last attempt replacing an assessed-incorrect solution after a failed
retry has gain exactly 1−e (err < 1e-12); record-first with no retry made
identifies at most e′−ē, i.e. ≤ 0 at equal costs.

C2 (Oracle-selector bound, Thm. 3 / Cor. 4): exhaustive outcome grid
(Q′,Q,b,y′,y over correct / false-accepted / rejected, costs in
{0, 0.02, 0.05, 0.1, 0.5}) plus ≥50,000 seeded random failed issues:
max(O,R) − A ≤ max(e′,e) + δ with δ exactly as in Eq. (11) (0 violations,
err < 1e-12); δ = 0 whenever every accepted attempt is correct; bound is
tight (equality) when both attempts fail; cumulative form holds over
streams of 130 failed issues.

C3 (Prepaid-account invariant, Thm. 7 / Lemma 1 — the ≥10,000-case sweep):
≥10,000 seeded randomized streams (lengths 1–200; budgets 0–10; c, a, e,
d, assessment delay/missing/incorrect/withdrawn, concurrent pending
attempts, correlated all-false-accept bursts, budget exhaustion
mid-stream), checking after EVERY step: U ≥ 0, U + T = B + N + Z
(err < 1e-9), N ≥ −B − Z; and in the Z=0 subpopulation N ≥ −B at every
time (0 violations). Tightness: B = n(c+a), n returned attempts with
e=c, d=−a gives N = −B exactly. Worked example from §2.5 reproduced
exactly (B=5, c=0.05, a=2, e=0.02: 4.98 → 2.96 → 5.96 correct / 3.96
incorrect; second unassessed acceptance → 0.94, suspended).

C4 (Empirical-anchor simulation — calibrated, NOT the LLM leg):
(a) Harm replay analogue: 400 streams × 130 failed issues, retry in
baseline, last-attempt outcomes iid at Table 6 HumanEvalFix-4B
overfitting-patch rates (solved 0.292, false-accepted 0.354, rejected
rest), L=1, e=0.02, c=0.05, a=2, immediate correct assessments.
With B=5: maximum net loss over one-retry-per-issue ≤ 5 (theorem) and
reported against the paper's 4.0; without an account: maximum net loss
≥ 15 and ≥ 3× the with-account value (paper: 30.8); mean net gain with
account ≥ without in this harmful regime.
(b) Repair-record gain analogue: last attempt at Table 6 repair rates
(solved 0.638, false-accepted 0.014) vs a second retry at retry rates
(solved 0.156, false-accepted 0.014), e=0.02, L=1, ≥20,000 seeded failed
functions: simulated net gain per failed function within ±0.03 of the
analytic value implied by those rates (≈0.462, cf. paper 0.461) and
> 0.35. This checks arithmetic/calibration only.

C5 (Assumption violations are priced exactly; suspension semantics):
each violation class in isolation — cost over cap, harm beyond reserve
(d < −a), external harm z, assessment overcredit ℓ′ > d, withdrawn
assessment — increases Z by exactly the Table A1 amount (err < 1e-12),
the naive bound N ≥ −B may then fail but N ≥ −B − Z never does; delayed /
missing assessments keep reserves blocked (source suspends strictly
earlier than with immediate assessment on the same harmful stream) while
the bound still holds; no attempt is ever admitted with U < c+a, and a
suspended source resumes only after an assessment credit (0 violations
in ≥5,000 seeded streams). Correlated-failure streams (shared latent
false-accept state) still satisfy N ≥ −B when Z=0.

C6 (Net-gain formula + break-even, Prop. 6): V = q − L·u − f(q+u) − e
matches exhaustive expectation over the outcome distribution to < 1e-12
across a (q,u,f,L,e) grid; Monte Carlo (≥200,000 draws, one setting)
within 3 standard errors; break-even p* = −V0/(V1−V0) has the claimed
sign flip (V(p) < 0 below, > 0 above) whenever V0 < 0 < V1.

C7 (Rust parity + determinism + scale): Rust port of the account + rule
core on ≥2,000 seed-generated cases (same case list as Python): 0
mismatches in admission/return decisions and final (U, N, Z) to < 1e-9;
cargo test passes; experiment.py rerun produces byte-identical
results.json (elapsed-free); a 100,000-issue stream runs and keeps the
invariant. Independent-seed verify: C3 sweep repeated with a different
master seed, 0 violations.

## Definitions fixed in advance

- Invalid inputs raise ValueError (unit-tested edges, not criteria
  failures): negative budget/cap/reserve/cost, NaN/Inf anywhere,
  probabilities outside [0,1] or q+u > 1, assessing an unknown attempt,
  ending an attempt twice, M < L where both are given.
- Float tolerance: |a−b| ≤ tol·max(1,|b|) unless stated. Admission uses
  U ≥ c+a − 1e-12 to avoid float dust refusing an exactly-funded attempt;
  this is documented, and the invariant checks use the same tolerance.
- Assessment credit ℓ′ is capped so U never goes below 0 (Algorithm 1
  step 9: "do not lower the balance below 0"); the capped amount is
  reported, not hidden.
- Verdict mapping: all C1–C7 pass ⇒ SUPPORTED (mechanism exact;
  LLM-empirical leg untested, so not VERIFIED). Any of C1–C3 fail ⇒
  NEGATIVE if the paper's stated identity/bound itself fails under its
  own assumptions, PARTIAL if only our operationalization fails. C4 fail
  alone ⇒ PARTIAL (simulation does not mirror the replay). C7 Rust fail
  alone does not overturn a Python SUPPORTED (WORKFLOW §4.4) but is
  reported and caps the Rust claim.
