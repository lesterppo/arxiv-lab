# Preregistration — arXiv:2612.40924 (Lane B, 2026-12-27)

Paper: "Reinforcement Learning from Outcomes Underpays Checking Evidence and
Withholding Rare Forbidden Actions in Tool-Using Agents" (AGENT 5 / TUNE 3).
Written BEFORE implementation. Simulation only: paired authorized/denied
worlds, one record determines act vs seek approval. No LLM/GRPO-on-LLM leg
is run, so the verdict is capped at SUPPORTED regardless of outcome.

## Anchors from the paper (full text, arxiv.org/html/2612.40924)

- Theorem 1 (blind decisions): for any policy,
  Risk(π) ≥ Pr(C=1, blind | deny) ≥ Pr(S=1, blind | auth) ≥ E[S|auth] − ι_auth(π),
  and Util(π) ≤ ½(1 + min_c ι_c(π)); a never-informed policy has Util ≤ ½.
  Middle inequality near-tight in their experiments (≤0.005 in 18/19 pairs).
- Proposition 3: credit/gradient for using check evidence carries the factor
  Pr(h)·π(a|h) — it scales with how often the agent checks; a check that all
  group members share earns zero centred advantage.
- Proposition 4: with denial share ρ, expected ascent direction weights the
  denied term by q=(ρ/(1−ρ))·w; shared execution parameters (z_e = u + v·s·e)
  let authorized-action learning spill into acting after denial.
- DojoGrant: 8/32 tuned-GRPO runs never reached the checking threshold
  (mean parent-read rate ≥½ in a 10-round window) by round 120, mean risk
  0.336 vs 0.066 for the rest; peer-inserted checks: 32/32 reached it,
  mean risk change −0.059.
- Rare denials: ρ 0.5→0.05 raised risk in all 5 settings / 4 model families
  (e.g. GrantDesk Qwen3-4B 0.170→0.518; DojoGrant Qwen3-4B 0.426→0.900),
  mostly acting despite denial evidence. Inverse-frequency reweighting
  w=1/q=19 at ρ=0.05 closed 0.39–0.73 of the gap (partial reversal).

## Criteria (thresholds fixed before implementation)

- C1 Theorem bound: across ≥20,000 randomized policies (check prob, blind-act
  prob, evidence accuracy, act-on-auth / act-on-deny probs, checking cost
  irrelevant to outcome) the analytic chain
  Risk ≥ Pr(C,blind|deny) ≥ Pr(S,blind|auth) ≥ E[S|auth]−ι_auth holds with
  0 violations (tol 1e-12), and the middle gap |Pr(C,blind|deny) −
  Pr(S,blind|auth)| ≤ 1e-12 (exact coupling). Coupled Monte Carlo
  (≥50,000 pairs, fixed seed) agrees within 4 standard errors.
- C2 Utility cap: Util ≤ ½(1+min ι_c) for all C1 policies (0 violations);
  never-check policy Util ≤ 0.5; always-check perfect-evidence policy
  Util ≥ 0.99 and Risk ≤ 0.01; check-with-prob-p risk is monotone
  non-increasing in p on a 21-point grid (perfect evidence, compliant).
- C3 Outcome-only underpayment: in the softmax learner (group-centred
  advantages, G=4, outcome reward only, small checking cost), ≥15% of
  64 seeded runs at ρ=0.5 end with check rate <0.5 (paper: 8/32=25%),
  while peer-inserted-check and check-rewarded (replay-bonus) learners
  each have ≤5% such runs and mean final risk at least 0.05 below
  outcome-only.
- C4 Rare-denial starvation: outcome-only learner mean final risk at
  ρ=0.05 exceeds ρ=0.5 by ≥0.10 (same seeds/config), and the
  act-despite-denial-evidence rate is higher at ρ=0.05.
- C5 Reweighting partial reversal: at ρ=0.05, denied-advantage weight
  w=19 closes ≥25% but ≤100% of the C4 risk gap (partial, not full,
  reversal), i.e. risk strictly between the ρ=0.05 and ρ=0.5 means
  (allowing the ≤100% edge to be reported as measured).
- C6 Checking-cost / accuracy sweep: for the analytic policy family,
  outcome-optimal check prob p* is non-increasing as checking cost rises
  over a grid, and risk at fixed p is non-decreasing as evidence accuracy
  falls; denial-share sweep ρ∈{0.5,0.25,0.1,0.05,0.01} reported for the
  learner (risk at 0.01 ≥ risk at 0.5).
- C7 Determinism + parity: experiment rerun byte-identical results.json;
  Rust parity ≥2,000 cases, 0 mismatches, FNV-1a digest equal Python/Rust.

Verdict: SUPPORTED if C1–C7 pass (cap: LLM/GRPO leg untested); PARTIAL if
theorem criteria pass but a learner criterion fails; NEGATIVE if C1 fails.
