#!/usr/bin/env python3
"""ASSAY (arXiv:2612.17171) live CPU test: paired counterfactual +
held-out sequential edit selection vs naive outcome-based selection.

Environment (synthetic, no LLM): a 10-step stochastic agent episode;
success = >=7 successful steps. Each step is a "failure-mode" step with
prob 0.5 (base success 0.48+difficulty), a routine step (0.78+difficulty),
or a rare step (prob 0.03, 0.70+difficulty); difficulty ~ N(0, 0.07) per
task. Tasks come in a seen cluster (dominant in proposal trajectories,
80%) and an unseen cluster (dominant held-out, 80%) -- distribution shift
between proposal and held-out states. Candidate harness edits, drawn with
heterogeneous magnitudes per instance:
  helpful   delta +U(0.08,0.26) on failure-mode steps in seen cluster,
            scaled by U(0.5,1.05) in unseen cluster (partial transfer)
  placebo   delta U(-0.10,0.30) only on rare steps (activation ~3%/step)
  harmful   delta -U(0.06,0.22) on failure-mode steps, both clusters
  spurious  delta +U(0.14,0.30) seen cluster, U(-0.20,0.03) unseen
            (overfit to proposal states; some partially transfer)
Ground-truth label: an edit is "beneficial" iff its true held-out episode
gain > +0.02, estimated with 800 paired held-out episodes (common random
numbers) per instance -- labels are by held-out effect, not by type.

Arms, equal evaluation-rollout cap B=240 per edit (proposal/held-out
trajectory pools are shared sunk cost, given to every arm):
  naive   120 unpaired full episodes without + 120 with edit, tasks from
          the proposal distribution; keep iff one-sided two-proportion
          z > 1.645.
  assay   prefix tree over 160 proposal trajectories; divergence states
          at depth 3 (both outcomes below the prefix); 20 paired
          same-state/same-seed branch runs as a screen (proceed iff
          wins >= losses); then sequential paired SPRT (alpha=0.10,
          beta=0.15, theta1=0.75) on up to 100 pairs branched from
          divergence states of 160 held-out trajectories; keep iff the
          SPRT accepts. Early stopping means actual rollouts < cap.
  paired_no_heldout (ablation)
          SPRT on up to 120 paired branch runs from proposal
          divergence states only -- pairing without the held-out stage.

PREREGISTERED VERDICT CRITERIA (fixed before this run):
  SUPPORTED    ASSAY false-keep <= 0.5 x naive false-keep AND ASSAY
               held-out success >= naive + 0.5pp AND ASSAY true-keep
               >= naive true-keep - 15pp (not winning by rejecting all).
  NEGATIVE     ASSAY false-keep > 0.8 x naive, or ASSAY held-out
               success <= naive.
  INCONCLUSIVE anything in between (effects within noise / mixed).
VERIFIED is not attainable here: the paper's +5.6pts on
WebShop/ScienceWorld/AppWorld/GAIA2 cannot be reproduced synthetically.

4 seeds x 240 edit instances (60/type/seed) = 960 instances, each arm
evaluated on every instance. Deterministic given seeds.
"""
import json, math, os, random, sys
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.agent.assay import PairedSPRT, PrefixTree, naive_keep, selection_metrics

H, THR, BR = 10, 7, 3
SEEN_PROPOSAL, SEEN_HELDOUT = 0.80, 0.20
POOL, LABEL_EPS = 160, 800
SEEDS = [20261212, 20261213, 20261214, 20261215]
PER_TYPE = 60
TYPES = ["helpful", "placebo", "harmful", "spurious"]
ARMS = ["naive", "assay", "paired_no_heldout"]


def make_edit(rng, kind):
    if kind == "helpful":
        d = rng.uniform(0.08, 0.26)
        return (kind, d, d * rng.uniform(0.5, 1.05))
    if kind == "placebo":
        return (kind, rng.uniform(-0.10, 0.30), 0.0)
    if kind == "harmful":
        d = -rng.uniform(0.06, 0.22)
        return (kind, d, d * rng.uniform(0.7, 1.1))
    return (kind, rng.uniform(0.14, 0.30), rng.uniform(-0.20, 0.03))


def run_steps(edit, cluster, difficulty, uniforms, challenges, start, prefix_succ):
    succ, outs = prefix_succ, []
    for t in range(start, H):
        ch = challenges[t]
        if ch < 0.5:
            p = 0.48 + difficulty
            if edit is not None and edit[0] != "placebo":
                p += edit[1] if cluster == 0 else edit[2]
        elif ch <= 0.97:
            p = 0.78 + difficulty
        else:
            p = 0.70 + difficulty
            if edit is not None and edit[0] == "placebo":
                p += edit[1]
        p = 0.97 if p > 0.97 else (0.03 if p < 0.03 else p)
        o = 1 if uniforms[t] < p else 0
        outs.append(o)
        succ += o
    return (1 if succ >= THR else 0), outs


def draw_task(rng, seen_prob):
    cluster = 0 if rng.random() < seen_prob else 1
    return cluster, rng.gauss(0, 0.07)


def fresh_episode(rng, edit, seen_prob):
    cluster, diff = draw_task(rng, seen_prob)
    u = [rng.random() for _ in range(H)]
    c = [rng.random() for _ in range(H)]
    return run_steps(edit, cluster, diff, u, c, 0, 0)[0]


def divergence_states(rng, seen_prob):
    """Original-harness pool -> prefix tree -> branchable states.

    Returns list of (cluster, difficulty, prefix_succ) for pool
    trajectories whose depth-BR prefix is a divergence node.
    """
    tree, pool = PrefixTree(), []
    for _ in range(POOL):
        cluster, diff = draw_task(rng, seen_prob)
        u = [rng.random() for _ in range(H)]
        c = [rng.random() for _ in range(H)]
        success, outs = run_steps(None, cluster, diff, u, c, 0, 0)
        tree.add(outs, bool(success))
        pool.append((cluster, diff, tuple(outs[:BR])))
    div = {prefix for prefix, _, _ in tree.divergence_nodes(BR, min_count=3)}
    states = [(cl, df, sum(pfx)) for cl, df, pfx in pool if pfx in div]
    return states, len(div)


def branch_pair(rng, edit, state):
    """Paired counterfactual: same state, same future seed, +/- edit."""
    cluster, diff, prefix_succ = state
    u = [rng.random() for _ in range(H)]
    c = [rng.random() for _ in range(H)]
    without = run_steps(None, cluster, diff, u, c, BR, prefix_succ)[0]
    with_ = run_steps(edit, cluster, diff, u, c, BR, prefix_succ)[0]
    return bool(with_), bool(without)


def eval_instance(rng, edit):
    # ground truth on held-out distribution (paired MC, common seeds)
    base = gain = 0
    for _ in range(LABEL_EPS):
        cluster, diff = draw_task(rng, SEEN_HELDOUT)
        u = [rng.random() for _ in range(H)]
        c = [rng.random() for _ in range(H)]
        s0 = run_steps(None, cluster, diff, u, c, 0, 0)[0]
        s1 = run_steps(edit, cluster, diff, u, c, 0, 0)[0]
        base += s0
        gain += s1 - s0
    base_rate, gain_rate = base / LABEL_EPS, gain / LABEL_EPS

    prop_states, n_div_prop = divergence_states(rng, SEEN_PROPOSAL)
    held_states, n_div_held = divergence_states(rng, SEEN_HELDOUT)

    # naive: unpaired reruns on proposal distribution, 120 + 120
    r0 = sum(fresh_episode(rng, None, SEEN_PROPOSAL) for _ in range(120)) / 120
    r1 = sum(fresh_episode(rng, edit, SEEN_PROPOSAL) for _ in range(120)) / 120
    keep_naive, _ = naive_keep(r0, 120, r1, 120)

    # assay: proposal divergence screen, then held-out sequential SPRT
    screen = [branch_pair(rng, edit, rng.choice(prop_states)) for _ in range(20)]
    wins = sum(1 for w, wo in screen if w and not wo)
    losses = sum(1 for w, wo in screen if wo and not w)
    keep_assay, roll_assay = False, 40
    if wins >= losses:
        sprt = PairedSPRT(alpha=0.10, beta=0.15, theta1=0.75)
        pairs = (branch_pair(rng, edit, rng.choice(held_states))
                 for _ in range(100))
        keep_assay, used = sprt.run(pairs)
        roll_assay += 2 * used

    # ablation: paired SPRT on proposal states only, up to 120 pairs
    sprt = PairedSPRT(alpha=0.10, beta=0.15, theta1=0.75)
    pairs = (branch_pair(rng, edit, rng.choice(prop_states)) for _ in range(120))
    keep_abl, used_abl = sprt.run(pairs)

    return {
        "type": edit[0], "beneficial": gain_rate > 0.02,
        "base_rate": base_rate, "gain_rate": gain_rate,
        "kept": {"naive": keep_naive, "assay": keep_assay,
                 "paired_no_heldout": keep_abl},
        "rollouts": {"naive": 240, "assay": roll_assay,
                     "paired_no_heldout": 2 * used_abl},
        "n_divergence_proposal": n_div_prop, "n_divergence_heldout": n_div_held,
        "n_branch_states_proposal": len(prop_states),
        "n_branch_states_heldout": len(held_states),
    }


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, centre - half), min(1.0, centre + half)]


def summarize(rows):
    out = {}
    for arm in ARMS:
        m = selection_metrics([r["kept"][arm] for r in rows],
                              [r["beneficial"] for r in rows])
        m["false_keep_ci95"] = wilson(m["fp"], m["fp"] + m["tn"])
        m["true_keep_ci95"] = wilson(m["tp"], m["tp"] + m["fn"])
        m["heldout_success"] = sum(
            r["base_rate"] + (r["gain_rate"] if r["kept"][arm] else 0.0)
            for r in rows) / len(rows)
        m["mean_rollouts"] = sum(r["rollouts"][arm] for r in rows) / len(rows)
        m["keep_rate_by_type"] = {
            t: (sum(1 for r in rows if r["type"] == t and r["kept"][arm]) /
                max(1, sum(1 for r in rows if r["type"] == t))) for t in TYPES}
        out[arm] = m
    out["keep_none_success"] = sum(r["base_rate"] for r in rows) / len(rows)
    out["oracle_success"] = sum(
        r["base_rate"] + (r["gain_rate"] if r["beneficial"] else 0.0)
        for r in rows) / len(rows)
    out["n_instances"] = len(rows)
    out["n_beneficial"] = sum(1 for r in rows if r["beneficial"])
    out["beneficial_by_type"] = {
        t: sum(1 for r in rows if r["type"] == t and r["beneficial"]) for t in TYPES}
    return out


def main():
    all_rows, per_seed = [], {}
    for seed in SEEDS:
        rng = random.Random(seed)
        rows = []
        for kind in TYPES:
            for _ in range(PER_TYPE):
                rows.append(eval_instance(rng, make_edit(rng, kind)))
        per_seed[str(seed)] = summarize(rows)
        all_rows.extend(rows)
        s = per_seed[str(seed)]
        print(f"seed {seed}: beneficial {s['n_beneficial']}/{s['n_instances']} "
              f"false naive {s['naive']['false_keep_rate']:.3f} "
              f"assay {s['assay']['false_keep_rate']:.3f} | "
              f"true naive {s['naive']['true_keep_rate']:.3f} "
              f"assay {s['assay']['true_keep_rate']:.3f} | heldsucc naive "
              f"{s['naive']['heldout_success']:.4f} assay "
              f"{s['assay']['heldout_success']:.4f}")
    pooled = summarize(all_rows)
    naive, assay = pooled["naive"], pooled["assay"]
    if (assay["false_keep_rate"] <= 0.5 * naive["false_keep_rate"]
            and assay["heldout_success"] >= naive["heldout_success"] + 0.005
            and assay["true_keep_rate"] >= naive["true_keep_rate"] - 0.15):
        verdict = "SUPPORTED"
    elif (assay["false_keep_rate"] > 0.8 * naive["false_keep_rate"]
          or assay["heldout_success"] <= naive["heldout_success"]):
        verdict = "NEGATIVE"
    else:
        verdict = "INCONCLUSIVE"
    results = {"pooled": pooled, "per_seed": per_seed, "verdict": verdict,
               "budget_cap_rollouts_per_edit": 240,
               "mean_divergence_nodes_proposal": sum(
                   r["n_divergence_proposal"] for r in all_rows) / len(all_rows),
               "mean_divergence_nodes_heldout": sum(
                   r["n_divergence_heldout"] for r in all_rows) / len(all_rows),
               "mean_branch_states_proposal": sum(
                   r["n_branch_states_proposal"] for r in all_rows) / len(all_rows),
               "mean_branch_states_heldout": sum(
                   r["n_branch_states_heldout"] for r in all_rows) / len(all_rows)}
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    for arm in ARMS:
        m = pooled[arm]
        print(f"{arm:18s} false-keep {m['false_keep_rate']:.3f} "
              f"{[round(x,3) for x in m['false_keep_ci95']]} "
              f"true-keep {m['true_keep_rate']:.3f} "
              f"{[round(x,3) for x in m['true_keep_ci95']]} "
              f"precision {m['precision']:.3f} F1 {m['f1']:.3f} "
              f"heldsucc {m['heldout_success']:.4f} "
              f"rollouts {m['mean_rollouts']:.1f} "
              f"keep-by-type {{}}".format(
                  {t: round(v, 3) for t, v in m['keep_rate_by_type'].items()}))
    print(f"keep-none {pooled['keep_none_success']:.4f} "
          f"oracle {pooled['oracle_success']:.4f} "
          f"beneficial {pooled['n_beneficial']}/{pooled['n_instances']} "
          f"{pooled['beneficial_by_type']}")
    print("VERDICT:", verdict)


if __name__ == "__main__":
    main()
