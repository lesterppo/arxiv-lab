# Intervened Partial Replay for Multi-Turn Agent Trajectory Repair

- **Paper**: https://arxiv.org/abs/2612.17271
- **Date**: 2026-12-13 · **Track**: agent · **Scores**: AGENT 5 / TUNE 1
- **Why picked**: offline repair of failed long-horizon trajectories by a
  separate agent's single localized, best-of-N-selected feedback
  intervention at failure onset is directly reusable in the arxiv-lab /
  hermes agent harness setting (trajectory replay around a detected
  derailment point instead of full restarts), and its claims — success
  rate, turn-indexed survival, inference cost vs alternatives — are
  testable with known ground truth in a synthetic environment. Repo
  fit: `arxiv-lab` mechanism library (graduation gated on verdict, see
  below).

## What was built

`experiment.py` (stdlib only, self-contained; no LLM in the loop):
T=24-turn trajectories, success = >=18 good turns, per-task difficulty
N(0, 0.07), healthy good-prob ~0.88+d, a rising context-dependent
derailment hazard h_t = 0.004 + 0.0022t flipping the agent to a
derailed state (good-prob ~0.45+d, spontaneous recovery 0.03/turn).
Repair arms see only a noisy health signal (healthy 0.80 / derailed
0.30, sd 0.25); `detect_onset` estimates the insertion point k
imperfectly. Intervention quality q can help, do nothing, or harm:
separate-agent q ~ N(0.10, 0.16), self-repair q ~ N(0.02, 0.18)
(assumed, per the paper's premise), clipped to [-0.30, 0.45]; BoN
selects argmax of noisy verifier scores q + N(0, 0.12). In replay the
intervention can clear derailment at k, boosts per-turn success with
locality attenuation exp(-|k-tau|/3) and 0.85/turn decay, and scales
derailment hazard (negative q raises it). The prefix before k — good
and bad turns alike — is kept; turns from k re-roll.

Arms (failed originals only, 5,610/20,000 tasks; same tasks/originals
across arms, paired; 4 seeds x 5,000): no repair; full restart;
partial replay BoN=8 (primary); BoN=1 ablation; self-repair BoN=8;
oracle-onset BoN=8; replay-from-k with no intervention (replay-luck
ablation). Cost in agent-turns, counted honestly: 1 per candidate
generation + replayed turns (T-k); restart = T; the original failed
trajectory is sunk cost for every arm. Preregistered criteria are in
the `experiment.py` docstring (fixed before the run; a disclosed
post-hoc BoN-size sweep was added afterwards with a separate RNG —
primary numbers are bit-identical with and without it).

## Results (pooled, 20,000 tasks)

| arm | success [95% CI] | incr. cost / failed | total cost / task | S(23) | survival AUC |
|---|---|---|---|---|---|
| no_repair | 0.7195 [0.7132, 0.7257] | 0.00 | 24.00 | 0.486 | 0.784 |
| restart | 0.9002 [0.8960, 0.9043] | 24.00 | 30.73 | 0.586 | 0.856 |
| **partial_bon8** | **0.9084 [0.9044, 0.9124]** | **21.15** | **29.93** | 0.566 | 0.840 |
| partial_bon1 | 0.8650 [0.8602, 0.8697] | 14.15 | 27.97 | 0.538 | 0.822 |
| partial_self_bon8 | 0.8963 [0.8920, 0.9005] | 21.15 | 29.93 | 0.562 | 0.836 |
| partial_oracle_bon8 | 0.9281 [0.9244, 0.9315] | 20.87 | 29.85 | 0.609 | 0.868 |
| replay_no_intervention | 0.8083 [0.8028, 0.8137] | 13.15 | 27.69 | 0.498 | 0.795 |

Paired differences: partial_bon8 − no_repair = +18.90pp
[+18.35, +19.44]; partial_bon8 − restart = +0.83pp [+0.35, +1.30]
(positive in all 4 seeds); partial_bon8 − BoN1 = +4.35pp;
partial_bon8 − replay-no-intervention = +10.02pp. So the BoN-selected
intervention itself does substantial work beyond replay luck
(+8.88pp over no-repair) and beyond a single unselected candidate.
Separate-agent beats self-repair by +1.21pp at equal cost under the
assumed quality distributions. Detection: k−tau mean −0.33, median 0,
49% exact, 18% early, 9% late by >2 turns; oracle onset adds a further
+1.97pp over detected onset, so detection quality is a real lever.
Selected q under BoN8: mean 0.276, only 0.9% negative (vs BoN1 mean
0.096) — noisy-verifier selection mostly filters harmful feedback.

Two honest complications. (1) **Cost**: partial_bon8 dominates restart
on both axes (higher success, 21.15 vs 24.00 incremental turns per
failed trajectory, 0.88x), but that misses the preregistered
<=0.85x-restart cost bar (20.40 turns) by 0.75 turns/failed —
candidate generation (8 turns) eats most of the replay saving
(mean replay 13.15 turns). The post-hoc sweep shows the frontier:
BoN2 = 0.8841 success at 15.15 turns, BoN4 = 0.8980 at 17.15
(0.71x restart, within 0.22pp of restart success), BoN16 = 0.9142
at 29.15 (more expensive than restart). Smaller N trades a little
success for much lower cost; N=8 was not the cost-optimal point.
(2) **Turn-indexed survival**: partial_bon8 S(23)=0.566 / AUC 0.840
does *not* beat restart (0.586 / 0.856) despite higher final success,
because a late-detected onset leaves the original derailment in the
kept prefix (first-derailment survival already lost) while a restart
re-rolls the whole horizon. Only oracle onset (0.609 / 0.868) beats
restart on survival. The paper's survival claim thus hinges on
detection timeliness in this environment.

Sensitivity (secondary): q-mean-0 separate agent still reaches 0.8890
(BoN selection exploits quality variance even when mean feedback is
worthless); verifier sd 0.30 → 0.8941; signal sd 0.40 (worse
detection) → 0.9046.

## Verdict: INCONCLUSIVE

Preregistered criteria: (1) beats no-repair by >=5pp with CI > 0 —
met (+18.90pp); (2) within 3pp of restart — met (+0.83pp above);
(3) incremental cost <= 0.85x restart — **not met** (21.15 vs 20.40
turns/failed); (4) BoN and intervention ablations — met (+4.35pp
over BoN1, +10.02pp over replay-only). Three of four criteria met and
the primary arm dominates restart on success and cost jointly, but
the cost bar as preregistered was missed, so the controlled verdict
is INCONCLUSIVE rather than SUPPORTED; the post-hoc BoN2/BoN4 points
would have met all four criteria, which is reported as frontier
evidence, not used to relabel the verdict. Because the verdict is not
SUPPORTED/VERIFIED, the mechanism was not graduated to
`src/arxiv_lab/agent/` and the Rust second stage was not run (both
gated on SUPPORTED/VERIFIED by standing rule); the mechanism
functions are inlined in `experiment.py` so the session is
self-contained.

## Honest limits

Synthetic environment, no LLM: derailment dynamics, the
intervention-quality distributions (separate vs self), the noisy
verifier, and the locality/decay effect model are assumptions, not
measurements — the test shows the mechanism's arithmetic (selection
value, detection timeliness, cost frontier) conditional on those
inputs, not that real feedback interventions have q ~ N(0.10, 0.16).
Candidate generation is charged 1 agent-turn each; if real
intervention sampling costs more per candidate, the cost case
weakens further (BoN16 already exceeds restart cost here). Success
threshold and hazard shape are chosen, not fitted to any benchmark;
magnitudes are not comparable to the paper's long-horizon results.
