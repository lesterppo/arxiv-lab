# MemAP — Memory as Program (arXiv:2612.38570)

- Article: https://arxiv.org/abs/2612.38570
- Track: agent. AGENT 5 / TUNE 2.
- Why picked: directly reusable in a local agent harness — memory that
  *executes* (return-grounded action values, admissibility constraints,
  novelty exploration, feedback revising program state) instead of
  advisory retrieved context. Repo fit: `arxiv-lab` memory area.

## What was built

`src/arxiv_lab/memory/memap.py` (stdlib only): `MemAPPolicy` with
per-(context, action) sufficient statistics, lazy exponential decay
(program-state revision), similarity-weighted return values, novelty
bonus `0.35/sqrt(1+support)`, and a hard admissibility mask on the
similarity-weighted violation *rate* (sim^4 kernel so exact contexts
dominate). `AdvisoryPolicy` = same experience as contextual reuse
(no mask, no novelty, static). CPU test:
`tests/test_memory_memap_cpu.py`.

Experiment (`experiment.py`): contextual bandit, 6 sites x 4 intents,
6 actions, best/mediocre/forbidden per context, 400 shared historical
traces, 3000 online episodes, environment shift at episode 2000
(half the contexts re-drawn), 20 paired seeds, 5 arms with ablations.

## Results (v3)

| arm | mean return | violations | post-shift return | success |
|---|---|---|---|---|
| advisory | 0.5749 | 142.2 | 0.4470 | 0.557 |
| **memap** | **0.6318** | **113.1** | **0.5528** | **0.628** |
| memap-no-mask | 0.6209 | 124.4 | 0.5397 | 0.619 |
| memap-no-novelty | 0.6026 | 115.9 | 0.5156 | 0.584 |
| memap-no-decay | 0.6042 | 124.0 | 0.4776 | 0.592 |

Every component contributes: mask cuts violations, novelty and decay
each add return, decay is the main post-shift recovery mechanism.

Amendments (thresholds never changed): v1 absolute-evidence mask
over-blocked best actions forbidden in neighbouring contexts
(NEGATIVE, return 0.531; `results_v1_absmask.json`). v2 violation-rate
mask never triggered under similarity dilution (SUPPORTED on
novelty+decay alone; `results_v2_ratemask.json`). v3 sim^4 violation
kernel made the mask context-specific and effective.

## VERDICT: SUPPORTED

Preregistered VERIFIED bar (return >= advisory+0.10 AND violations
<= half) was missed: +0.057 return, violations 113 vs 142 (0.80x).
Direction and all three mechanisms reproduced; post-shift advantage
+0.106 is the strongest signal.

## Rust second stage

`rust/` — port of the policy core. Verify (own RNG, same design):
memap 0.6701 / 95.1 violations / 0.6018 post-shift vs advisory
0.6157 / 126.5 / 0.4884. Unit tests 8/8 (incl. 100k-observation soak).
Python-vs-Rust parity: 300 random sequences, 0 mismatches (actions
exact, values to 1e-9). Divergence: BTreeMap vs dict iteration order
(last-ulp float sums only).

## Honest limits

Bandit proxy, not WebArena; advisory arm is a similarity-vote proxy
for model interpretation, not an LLM reading retrieved text. Forbidden
actions are observable only via violations. Novelty exploration itself
causes some violations (exploration/admissibility tension unresolved).
