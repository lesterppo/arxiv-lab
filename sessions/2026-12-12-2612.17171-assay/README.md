# ASSAY: Testing Harness Edits Where the Agent Fails

- **Paper**: https://arxiv.org/abs/2612.17171
- **Date**: 2026-12-12 · **Track**: agent · **Scores**: AGENT 5 / TUNE 1
- **Why picked**: harness evolution around a frozen model is exactly the
  arxiv-lab agent-harness setting, and the paper's core complaint —
  trajectory outcomes neither localize failure nor prove an edit helped,
  because a rerun may succeed with the original harness or on a path
  where the edit never activates — is testable with known ground truth:
  plant helpful / placebo / harmful / spurious edits and measure which
  selection rule keeps which. Repo fit: `arxiv-lab` mechanism library
  (graduated module below).

## What was built

`src/arxiv_lab/agent/assay.py` (stdlib): `PrefixTree` with divergence
nodes (prefixes with both outcomes below them), `PairedSPRT` sequential
test on discordant paired branch outcomes (ties — including paths where
the edit never activates — never move the LLR), exact sign test, the
naive unpaired selection rule, selection metrics. CPU test
`tests/test_agent_assay_cpu.py`.

`experiment.py`: no LLM in the loop — the selection mechanism is tested.
Synthetic 10-step stochastic episodes (success = >=7 steps; failure-mode
steps base 0.48, routine 0.78, rare 0.70; per-task difficulty). Tasks
come in a seen cluster (80% of proposal trajectories) and an unseen
cluster (80% held-out) — proposal/held-out distribution shift. 960
candidate edits (4 seeds x 60/type): helpful (delta +0.08..0.26 on
failure-mode steps, 0.5–1.05x transfer to unseen), placebo (delta only
on rare steps, ~3%/step activation), harmful (−0.06..−0.22), spurious
(+0.14..0.30 seen, −0.20..+0.03 unseen — overfit to proposal states,
some partially transfer). Ground truth by held-out effect: beneficial
iff true held-out gain > +0.02 (800 paired episodes/instance; 316/960
beneficial, incl. 66/240 spurious and 10/240 placebo).

Arms under an equal evaluation-rollout cap of 240/edit (160-trajectory
proposal/held-out pools are shared sunk cost): **naive** = 120 unpaired
episodes without + 120 with edit on the proposal distribution, keep iff
one-sided z > 1.645; **ASSAY** = prefix-tree divergence states at depth
3, 20 paired same-state/same-seed branch runs as a screen (wins >=
losses), then SPRT (alpha=0.10, beta=0.15, theta1=0.75) on up to 100
paired branches from held-out divergence states, keep iff accept;
**paired_no_heldout** ablation = SPRT on up to 120 paired branches from
proposal states only. Preregistered criteria are in the `experiment.py`
docstring.

## Results (pooled, 960 edit instances)

| arm | false-keep [95% CI] | true-keep [95% CI] | precision | F1 | held-out success | mean rollouts |
|---|---|---|---|---|---|---|
| naive | 0.256 [0.224, 0.291] | 0.864 [0.822, 0.897] | 0.623 | 0.724 | 0.4974 | 240.0 |
| **assay** | **0.002 [0.000, 0.009]** | 0.728 [0.676, 0.774] | **0.996** | **0.841** | **0.5038** | **147.8** |
| paired_no_heldout | 0.248 [0.217, 0.283] | 0.956 [0.927, 0.973] | 0.654 | 0.776 | 0.4999 | 120.3 |

Keep-none held-out success 0.4618, oracle (keep iff truly beneficial)
0.5091. Keep rate by type — naive: helpful 0.871, placebo 0.087,
harmful 0.000, spurious 0.867; ASSAY: 0.908 / 0.000 / 0.000 / 0.054;
paired_no_heldout: 0.983 / 0.000 / 0.000 / 0.942. Per-seed held-out
success advantage of ASSAY over naive: +0.31 to +1.04pp (all 4 seeds
positive).

The ablation decomposes the mechanism: pairing alone (same state, same
seed) eliminates placebo keeps (0.087 -> 0.000) and raises true-keep to
0.956, but keeps spurious edits at 0.942 — proposal states cannot see
overfitting to proposal states. The held-out sequential stage is what
cuts spurious keeps to 0.054 and false-keep from 0.248 to 0.002, at a
true-keep cost (0.956 -> 0.728; weak-transfer helpful edits fail the
held-out SPRT). Net held-out success still favours ASSAY over both
naive (+0.64pp) and the ablation (+0.39pp), using ~38% fewer rollouts
than naive's cap via SPRT early stopping.

## Verdict: SUPPORTED

Preregistered criteria met: ASSAY false-keep 0.002 <= 0.5 x naive 0.256;
held-out success 0.5038 >= naive 0.4974 + 0.5pp; true-keep 0.728 >=
naive 0.864 − 15pp. Direction matches the paper (better edit selection
at equal rollout budget); magnitude here (+0.64pp held-out success over
naive, oracle gap 0.53pp remaining) is not comparable to the paper's
+5.6pts over the strongest baseline on
WebShop/ScienceWorld/AppWorld/GAIA2.

Honest limits: (1) Synthetic environment, no LLM, abstract-level recipe
— edit types, cluster shift, and activation sparsity are modelled, not
measured from a real harness; spurious edits are defined to not
transfer, so the held-out stage's advantage is partly by construction
(mitigated: heterogeneous magnitudes, 66/240 spurious edits do transfer
enough to count as beneficial, helpful edits transfer only partially).
(2) Divergence localization is weak in this environment: at depth 3
with 160 pool trajectories, ~7 of 8 prefixes are divergence nodes and
~151/160 trajectories are branchable, so the measured win is pairing +
held-out sequential testing, not state localization. (3) ASSAY pays for
precision with recall: true-keep 0.728 vs naive 0.864 — at a tighter
rollout cap the SPRT would reject more weak-but-real edits and the
held-out-success advantage could invert. (4) Proposal/held-out pools
are uncounted sunk cost shared by all arms; a real deployment pays for
held-out trajectories. (5) SPRT alpha=0.10 is a keep-decision error
rate, not a publication threshold.

## Rust second stage

`rust/` port (std only): unit 6/6, deep 6/6 (divergence vs brute-force
oracle 2000 pools, SPRT LLR identity + tie-insertion invariance 5000,
false-accept under H0 4000 trials, sign test vs Pascal oracle n<=60,
soak 200k trajectories + 1e6 SPRT updates, 8-thread identity),
Python-vs-Rust parity 300/300 cases 0 mismatches (numeric comparison,
tol 1e-9). See `rust/README.md`, `rust/results.json`.
