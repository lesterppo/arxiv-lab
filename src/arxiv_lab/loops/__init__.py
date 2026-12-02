"""Self-improvement loop mechanisms (arXiv read-and-test).

- ``winners_curse`` — The Winner's Curse in LLM self-improvement loops:
  keep-if-better on a small selection set as selection under measurement
  noise; correlated candidate errors, lock-in from mostly-harmful
  proposals, and acceptance-rule comparison (arXiv:2610.09239).
- ``tame`` — TAME: a unified acceptance model for self-improvement
  loops (tolerance, anchor, margin, held-out evaluation data);
  start/record anchors keep every category within tolerance +
  estimation error, the incumbent anchor does not, and the margin
  bounds the average's fall (arXiv:2611.40416).
"""

from arxiv_lab.loops.winners_curse import (
    make_selection_set,
    score_candidates,
    heldout_score,
    generate_candidates,
    error_correlation,
    winners_curse_gap,
    run_greedy_loop,
    run_loop_with_rule,
    selection_bias,
)

from arxiv_lab.loops.tame import (
    CANONICAL_SEED,
    N_SEEDS,
    RULES,
    SplitMix64,
    run_experiment,
    run_loop,
    se_held,
    se_seen,
)

__all__ = [
    "make_selection_set",
    "score_candidates",
    "heldout_score",
    "generate_candidates",
    "error_correlation",
    "winners_curse_gap",
    "run_greedy_loop",
    "run_loop_with_rule",
    "selection_bias",
    "CANONICAL_SEED",
    "N_SEEDS",
    "RULES",
    "SplitMix64",
    "run_experiment",
    "run_loop",
    "se_held",
    "se_seen",
]
