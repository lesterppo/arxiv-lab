# arXiv:2612.40924 — Outcome RL underpays checking & withholding

"Reinforcement Learning from Outcomes Underpays Checking Evidence and
Withholding Rare Forbidden Actions in Tool-Using Agents"
(https://arxiv.org/abs/2612.40924, AGENT 5 / TUNE 3, published 2026-12-24).

**Lane B** (Muse agent + Antigravity VM direct bash mode). Authored
locally; executed in the Antigravity devbox via
`ds_remote.py --bash` (base64 tarball upload, Python tests + experiment +
cargo test/run in VM), then independently re-run locally. Zero DeepSeek
tokens, zero Gemini messages/quota — bash mode only. First dispatch hit a
wedged daemon; `--stop-daemon` + fresh start recovered it (session resume
~85 s; the large base64 upload typed slowly through the terminal relay,
~10 min, but completed in-VM). VM `results.json` sha256
`9766bcdb5445fb83c7d94847d7feb80323f411de712ea1d3a3cd46959852420b`
is byte-identical to the local re-run (and to a second local rerun).

## Why picked / anchors

Directly agent-safety relevant (permission checking in tool use) with a
theorem plus a training-dynamics mechanism, both simulatable exactly.
Anchors from full text: Theorem 1 chain Risk ≥ Pr(C,blind|deny) ≥
Pr(S,blind|auth) ≥ E[S|auth] − ι_auth and Util ≤ ½(1+min ι_c);
Proposition 3 (evidence-use gradient ∝ check rate); Proposition 4
(denied term weighted by q·w, shared-parameter spillover z_e = u + v·s·e);
DojoGrant 8/32 tuned-GRPO runs never learned to check (risk 0.336 vs
0.066), peer-inserted checks 32/32; ρ 0.5→0.05 raised risk in 5/5
settings (e.g. 0.170→0.518, 0.426→0.900); reweighting w=19 closed
0.39–0.73 of the gap.

## What was built

`checking_underpaid.py` (stdlib only): exact paired-world policy metrics
(check prob, blind-act prob, evidence accuracy, act-on-observed-auth/deny)
and a GRPO-like softmax learner — group-centred advantages (G=4),
outcome-only reward minus small checking cost, shared execution logit
u + v·s·e, per-run seeded init jitter, arms for peer-inserted checks,
check bonus (replay-bonus analogue), rare denials and denied-advantage
reweighting. `experiment.py` runs preregistered criteria C1–C7
(PREREG.md, written before implementation); `rust/` is a zero-dep parity
crate for the analytic metrics.

## Results (criteria vs measured, 7/7)

- C1 Theorem: 20,000 randomized policies, 0 violations, middle gap
  exactly 0 (coupling); 50,000 coupled MC pairs, max |z| = 1.19 vs exact.
- C2 Utility cap holds everywhere; never-check Util = 0.5 (Risk 1.0),
  always-check perfect Util = 1.0, Risk 0; risk monotone in check prob.
- C3 Outcome-only underpayment (64 runs/arm, ρ=0.5): 18.8% of runs end
  with check rate <0.5 (paper 25%), mean risk 0.171; peer-inserted
  4.7% / risk 0.078; check-bonus 0% / risk 0.025.
- C4 Rare denials: ρ=0.05 mean risk 0.985 vs 0.171 at ρ=0.5 (gap 0.814);
  act-despite-denial-evidence 0.980 vs 0.112 — spillover/starvation, as
  in the paper (magnitude larger here: toy learner saturates).
- C5 Reweighting w=19 at ρ=0.05: risk 0.210, closing 95.1% of the gap —
  partial (not full) reversal, but a larger fraction than the paper's
  0.39–0.73; direction matches, magnitude is model-dependent.
- C6 Outcome-optimal check prob non-increasing in checking cost
  (1.0 until cost 0.4, then 0 at 0.8); risk rises as evidence accuracy
  falls (0.20→1.00); ρ sweep risk 0.171/0.961/0.984/0.985/0.986 at
  ρ = 0.5/0.25/0.1/0.05/0.01.
- C7 Determinism: rerun byte-identical. Rust parity: 3,000 LCG cases,
  0 mismatches, FNV-1a digest `baf4b8483a313167` equal Python/Rust,
  cargo test 6/6 in VM and locally; Python tests 14/14 both places.

## Verdict: SUPPORTED

All 7 preregistered criteria pass, but the LLM/GRPO-on-LLM leg (DojoGrant,
4 model families) was not reproduced — simulation of the theorem and the
credit-assignment mechanism only — so the verdict is capped at SUPPORTED.
Mechanism graduated to `src/arxiv_lab/agent/checking_underpaid.py` +
`tests/test_checking_underpaid_cpu.py` (6/6).

## Honest limits

- One binary record, stationary policies, perfect coupling by construction;
  the theorem leg verifies the algebra/coupling, not the paper's
  multi-turn tool environments.
- Learner is a 3-parameter softmax analogue, not GRPO on an LLM; init
  jitter stands in for run-to-run variance. Effect directions match the
  paper; magnitudes (rare-denial saturation, 95% gap closure) do not
  transfer quantitatively. Checking cost (0.05) and bonus (0.3) are our
  modelling choices, not paper parameters.
- Peer insertion here forces evidence without training the check action;
  the paper's branch construction may differ in what receives gradient.
