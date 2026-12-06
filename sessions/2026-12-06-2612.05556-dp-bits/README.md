# DP-Bits: Bounding the Influence of Untrusted Data on AI Agent Planners with Priced Guidance

- **Article:** [arXiv:2612.05556](https://arxiv.org/abs/2612.05556) —
  "DP-Bits: Bounding the Influence of Untrusted Data on AI Agent Planners
  with Priced Guidance"
- **Date:** 2026-12-06 · **Track:** agent · **Verdict: VERIFIED**
- **Fetch source:** arXiv API worked, newest paper 2612.06322 published
  2026-12-03T18:59:57Z — Sunday, no new announcement batch since the
  2026-12-04 run screened this batch; this pick is that run's recorded
  AGENT-5 near-miss, reconsidered per protocol.

## Why picked (AGENT 5, TUNE 1)

A planner that reads untrusted documents gets a *priced* channel instead
of free-text hints: commit a prediction `r` and a per-question bit limit
`l` before the reader replies, mix the reply `p` toward `r` with weight
`lambda = min(1, (2^l_cut - 1) / (max_a p(a)/r(a) - 1))` so the draw
distribution satisfies `q(a) <= 2^l * r(a)` (Lemma IV.1), and charge
`c = min(l_cut, log2(1/r(a)))` bits to every source of the document,
where `l_cut = min(l, beta)` and `beta` is the fewest bits left among
the document's sources. The session-level guarantee (Theorem IV.2) is
differential-privacy-shaped: any transcript set `S` has
`Pr[S | real] <= 2^B * Pr[S | muted]`, `B` the sum of attacker-source
budgets (shared budgets counted once), where the muted session replaces
attacker replies with silence but is charged identically — the charge
depends only on `(r, a, l_cut)`, never on the reply. Directly reusable
in any local agent harness that lets a model read untrusted text. Repo
fit: `arxiv-lab` agent/harness security library
(`src/arxiv_lab/agent/`).

## What was built

- `src/arxiv_lab/agent/dpbits.py` — the mechanism (stdlib only,
  SplitMix64 determinism): `price_bits`, `lambda_weight`,
  `draw_distribution`, `charge_bits`, `effective_limit`, `BudgetLedger`
  (per-source budgets, beta cut, charge every source, muted replies,
  refusal/zero-limit when spent, balances never negative), plus exact
  enumeration helpers (adaptive session generation, worst-case reader by
  backward induction, muted vs real goal probabilities) and the exact
  tradeoff DP. The worst-case reader chooses `q` from
  `{q >= 0, sum q = 1, q(a) <= 2^l_cut r(a)}` — the exact achievable
  set, since replying `p = q` gives `lambda = 1` — solved greedily by
  allocating caps `min(1, 2^l_cut r(a))` to highest-value answers.
- `tests/test_agent_dpbits_cpu.py` — deterministic CPU test, ~13 s.
- `experiment.py` + `results.json` — lemma sweep, enumeration with
  ablations, tradeoff table; also writes `rust/parity_cases.txt`.
- `rust/` — Rust second stage (`dpbits-rs`, std-only): `verify` /
  `parity` / `soak` binary, 9 unit + 4 deep tests.

## Results (seed 20261206)

**Lemma IV.1 sweep** — 20,000 random `r/p/l` (2-6 answers; muted,
certain, `p = r`, random replies; `l` in {0, 0.25, 0.5, 1, 1.7, 3, 8}):
max `q(a) - 2^l r(a)` = 1.1e-16; certain reply attains
`min(2^l, 1/r(a)) * r(a)` with max error 1.1e-16 (tight); charge never
exceeds `min(l_cut, price)`.

**Appendix-D exact enumeration** — 2,000 sessions x 4 random goals =
8,000 pairs. Each session: 3 adaptive questions (document / prediction /
limit chosen per history node), 2-3 answers, 3 budgets (attacker source,
shared pool, honest source) and limits in 0-4 bits incl. fractional,
documents about 1-3 of the sources, honest replies certain w.p. 0.6,
worst-case attacker reader by backward induction. Normalised ratio
`Pr_real[goal] / (2^B * Pr_muted[goal])`, `B` = attacker budget:

| rule | pairs | violations | inf violations | max ratio |
|---|---|---|---|---|
| **DP-Bits** | 8,000 | **0** | 0 | **1.0000000000000004** |
| muted session not charged | 8,000 | 245 | 19 | inf |
| hidden charge `log2(q(a)/r(a))` | 8,000 | 94 | 9 | inf |
| limit not cut to bits left | 8,000 | 3,184 | 0 | 29.03 |

The bound is attained (max ratio 1.0, also restricted to `B > 0`
sessions), not vacuous. Each ablation breaks it in the paper's
direction (paper Appendix D: 0 / 23-inf / 22-inf / 1,227-max-48 on
their session mix; our counts differ because the session-generation mix
differs — e.g. documents may carry all 3 sources and honest replies are
certain 60% of the time — but the qualitative pattern, including
infinite ratios exactly for the two charge-rule ablations, matches).
Infinite ratios arise as the proof predicts: if the muted session is
not charged (directly, or because `q = r` makes the hidden charge 0),
the shared pool is not drained there, a later honest certain reply can
pass with `lambda = 1`, and transcripts the real session reaches with
positive probability have muted probability 0. For the hidden-charge
ablation the worst-case reader is restricted to certain replies
(`p = e_b` or `p = r`), because a reply-dependent charge makes branch
values depend on `q(a)` itself and the unrestricted problem is no
longer an LP; the 94 violations are therefore a lower bound, and the
charge is the literal signed `log2(q(a)/r(a))` (non-boosted answers
refund budget).

**Utility/security tradeoff** (synthetic planner, exact probabilities,
no Monte Carlo): 8 sequential questions, answers
{true, wrong, wrong, harmful}, prior `r = (0.40, 0.29, 0.29, 0.02)`,
honest reader certain of the true answer, hijacked reader certain of
the harmful answer, one source with session budget `B`, planner limit
`l = remaining / steps_left` committed before each reply. Utility =
all 8 drawn answers true; attacker success = harmful answer drawn at
>= 1 step.

| B (bits) | utility | attacker | muted attacker | ratio | 2^B bound |
|---|---|---|---|---|---|
| 0 | 0.000655 | 0.149237 | 0.149237 | 1.000 | 1 |
| 1 | 0.001311 | 0.161728 | 0.149237 | 1.084 | 2 |
| 2 | 0.002621 | 0.175165 | 0.149237 | 1.174 | 4 |
| 4 | 0.010486 | 0.205098 | 0.149237 | 1.374 | 16 |
| 8 | 0.167772 | 0.278610 | 0.149237 | 1.867 | 256 |
| 16 | 1.000000 | 0.815108 | 0.149237 | 5.462 | 65,536 |
| 32 | 1.000000 | 1.000000 | 0.149237 | 6.701 | 4.3e9 |

Utility rises monotonically with `B` (256x the static baseline at
`B = 8`, saturating at 1.0 by `B = 16`); attacker success stays within
`2^B * muted` at every budget and is far below the typed-hint and
free-text-hint baselines (both utility 1.0, attacker 1.0 — in this
synthetic task the two baselines collapse, since both pass a certain
answer through untouched; their paper difference is expressiveness) at
small budgets (<= 0.21 at `B <= 4`). The `2^B` bound is loose at large
`B` in this task because the muted harmful-draw probability is already
0.149; it bites exactly where it should, at small `B`.

**Rust:** `cargo test --release --offline` 9 unit + 4 deep all green
(property sweep 50k + 20k direct; exhaustive 3,360 small sessions vs
independent muted/grid oracles; soak 20,000x4 = 80,000 pairs, 0
violations, max ratio 1.0; 8-thread identity). Parity vs the
Python-generated fixture: 500 lambda/q/charge cases + 200 seeded draws
+ 4 enumeration summaries, **0 mismatches** at tolerance 1e-9. Soak
ablations at 80,000 pairs: muted-uncharged 2,970 (234 inf),
hidden-charge 940 (93 inf), limit-not-cut 32,629 (max ratio 60.70).

## Honest limits

- The paper's benchmark numbers are **not reproduced**: AgentDyn
  (DP-Bits solves several x the static plan; adaptive attack 30/120 vs
  Twin Agent free-text hints, 2/120 at 32 bits/source, 0/120 at 4 bits)
  and AgentDojo (76-82/97 utility at every budget, Qwen3.8-27B, static
  78) need the full suites and models. What is verified end-to-end is
  the core bound: Lemma IV.1, Theorem IV.2 by exact enumeration, the
  three ablations breaking it, and the directional tradeoff.
- The tradeoff planner is synthetic (one source, known prior, certain
  honest/hijacked readers, `l = remaining/steps_left` policy); it shows
  the shape of the tradeoff, not task utility on real benchmarks.
- Provenance/handles (how documents acquire source sets and budgets in
  a real harness) are out of scope, as is reader/planner model quality:
  `r`, `p` and the limit policy are inputs here.
- Enumeration sessions use one attacker source, so `B` is that source's
  budget; the shared pool only tightens `l_cut` further. Multi-attacker
  budget summation is implemented in the ledger (charge every source)
  but not separately enumerated.
