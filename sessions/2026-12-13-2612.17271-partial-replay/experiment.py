#!/usr/bin/env python3
"""Intervened partial replay (arXiv:2612.17271) live CPU test.

Paper claim: a single localized feedback intervention around the failure
onset of a multi-turn trajectory, generated offline via best-of-N (BoN)
sampling by a separate agent and inserted into a replay from that point,
repairs long-horizon agent failures -- higher success rate and
turn-indexed survival at lower inference cost than alternatives, with no
model capability enhancement. Self-initiated repair is argued to need
cognitive capacity the failing agent lacks, hence the separate agent.

Environment (synthetic, no LLM): T=24-turn trajectories; success = >=18
good turns. Per-task difficulty d ~ N(0, 0.07). Healthy per-turn good
prob clip(0.88+d); a context-dependent derailment hazard
h_t = 0.004 + 0.0022*t (rising with horizon) can flip the agent into a
derailed state (good prob clip(0.45+d), spontaneous recovery 0.03/turn).
Failure onset tau = first derailed turn. The repair arms see only a
noisy health signal (healthy mean 0.80, derailed 0.30, sd 0.25);
detect_onset() estimates the insertion point k imperfectly (false-early
and late detections both occur; derailed turns before a late k stay in
the kept prefix).

Interventions: latent quality q can help, do nothing, or harm.
Separate-agent q ~ N(0.10, 0.16) clipped to [-0.30, 0.45]; self-repair
q ~ N(0.02, 0.18) (same agent, weaker/noisier -- the paper's premise,
assumed, not proven here). BoN picks argmax of verifier scores
q + N(0, 0.12), so selection is noisy and can pick a harmful candidate.
Effect in replay: derailed state at k clears with prob
clip(0.35 + 1.6*q*locality(k,tau), 0.02, 0.92); per-turn good prob gets
intervention_boost() (locality-attenuated, decaying); derailment hazard
is multiplied by exp(-4*q*locality*decay**(t-k)) capped to [0.15, 2.5]
(negative q raises hazard). If the original failed without ever
derailing, tau := k (no locality penalty). Replay re-rolls all turns
from k on; the prefix before k (good and bad turns alike) is kept.

Arms (applied only to failed originals; successes carry over; same
tasks/originals across arms -- paired):
  no_repair               original outcome, incremental cost 0
  restart                 fresh trajectory, same difficulty, cost T
  partial_bon8            detected k, separate agent, BoN=8
  partial_bon1            ablation: single candidate, no selection
  partial_self_bon8       ablation: self-repair quality distribution
  partial_oracle_bon8     ablation: k = true tau (detection headroom)
  replay_no_intervention  ablation: replay from detected k, q=0
                          (isolates intervention from replay luck)
Cost = agent-turns: 1 per candidate generation + replayed turns
(T-k); restart = T. Original trajectory is sunk cost for all arms;
total cost (T + incremental) also reported. Metrics: success rate
(Wilson CI), paired success differences vs no_repair / restart
(normal CI on per-task differences), incremental cost per failed
trajectory, turn-indexed survival S(t) of the final trajectory
(first-derailment based; S(23) and AUC reported), detection error
k-tau distribution, selected-q distribution.

Sensitivity (secondary, not verdict-gating): partial_bon8 rerun with
(a) separate-agent q mean 0 (feedback no better than chance),
(b) verifier sd 0.30, (c) signal sd 0.40 (worse detection).

POST-HOC ADDITION (after the primary run, disclosed): a BoN-size sweep
N in {2,4,16} on the same failed originals with a separate RNG stream,
to map the cost/success frontier. It does not change the preregistered
criteria, the primary arms, or the verdict; the primary numbers above
are bit-identical with and without the sweep.

PREREGISTERED VERDICT CRITERIA (fixed before this run):
  SUPPORTED    all of: (1) partial_bon8 success >= no_repair + 5pp
               with paired 95% CI lower bound > 0; (2) partial_bon8
               success >= restart - 3pp; (3) incremental cost per
               failed trajectory <= 0.85 x restart incremental cost;
               (4) partial_bon8 >= partial_bon1 + 1pp AND
               >= replay_no_intervention + 2pp (the BoN-selected
               intervention itself, not mere replay luck, does work).
  NEGATIVE     partial_bon8 <= no_repair + 1pp, or (partial_bon8
               < restart - 5pp AND its cost >= restart cost).
  INCONCLUSIVE anything in between.
VERIFIED is not attainable here: the paper's long-horizon benchmark
gains cannot be reproduced in a synthetic environment; the assumed
intervention-quality distribution is an input, not a finding.

4 seeds x 5000 tasks = 20000 tasks, every arm on every task.
Deterministic given seeds. Stdlib + the graduated mechanism module.
"""
import json, math, os, random, sys
# Mechanism functions inlined (detect_onset / select_best_of_n /
# locality / intervention_boost / repair_cost / restart_cost /
# survival_curve / wilson_ci): the verdict gate for graduating this
# mechanism to src/arxiv_lab/agent/ was not met, so the session stays
# self-contained. Pure stdlib.
def detect_onset(signals, threshold=0.45, confirm=0.55):
    """Estimate failure onset from a noisy per-turn health signal.

    `signals[t]` is an observed health score (higher = healthier). The
    detector returns the first turn whose signal drops below `threshold`
    and is confirmed by the next turn staying below `confirm` (a single
    noisy dip does not trigger). If no confirmed drop exists, it falls
    back to the turn with the lowest 3-turn centred moving average --
    the most suspicious point -- so a repair point is always returned
    for a non-empty trajectory. Returns None for an empty signal.
    Detection is deliberately imperfect: noise can make it fire early
    (false alarm on a healthy prefix) or late (derailed turns before the
    insertion point are kept in the replayed prefix).
    """
    n = len(signals)
    if n == 0:
        return None
    for t in range(n):
        if signals[t] < threshold:
            if t + 1 >= n or signals[t + 1] < confirm:
                return t
    best_t, best_v = 0, None
    for t in range(n):
        lo, hi = max(0, t - 1), min(n, t + 2)
        v = sum(signals[lo:hi]) / (hi - lo)
        if best_v is None or v < best_v:
            best_t, best_v = t, v
    return best_t


def select_best_of_n(verifier_scores):
    """Index of the best-of-N winner: argmax of verifier scores.

    Ties go to the earliest candidate. The verifier is assumed noisy, so
    the winner is the candidate that *looks* best, not necessarily the
    truly best intervention -- that gap is part of the mechanism.
    """
    if not verifier_scores:
        raise ValueError("need at least one candidate")
    best = 0
    for i in range(1, len(verifier_scores)):
        if verifier_scores[i] > verifier_scores[best]:
            best = i
    return best


def locality(insert_at, true_onset, scale=3.0):
    """Effect attenuation from inserting away from the true onset.

    exp(-|insert_at - true_onset| / scale): 1.0 exactly at onset,
    decaying as the insertion point moves away in either direction
    (too early wastes the feedback on a healthy prefix; too late leaves
    derailed turns in the kept prefix and gives the feedback less
    trajectory to act on).
    """
    if scale <= 0:
        raise ValueError("scale must be positive")
    return math.exp(-abs(insert_at - true_onset) / scale)


def intervention_boost(quality, insert_at, true_onset, turn,
                       scale=3.0, decay=0.85):
    """Per-turn success-probability shift from one intervention.

    `quality` is the intervention's latent effect (can be negative --
    feedback can mislead). The shift at `turn` is
    quality * locality(insert_at, true_onset) * decay**(turn-insert_at)
    for turn >= insert_at, and 0 before insertion: a single localized
    feedback whose influence fades as the replay moves past it.
    """
    if turn < insert_at:
        return 0.0
    return quality * locality(insert_at, true_onset, scale) * decay ** (turn - insert_at)


def repair_cost(horizon, insert_at, n_candidates, gen_cost=1.0):
    """Incremental agent-turns to repair one failed trajectory.

    Counts every candidate generation turn (n_candidates * gen_cost,
    one feedback message per candidate by default) plus the replayed
    turns from the insertion point to the end of the horizon. The
    original failed trajectory is a sunk cost shared by every repair
    arm and is not counted here.
    """
    if not 0 <= insert_at <= horizon:
        raise ValueError("insert_at must lie in [0, horizon]")
    if n_candidates < 0 or gen_cost < 0:
        raise ValueError("candidate count / gen cost must be >= 0")
    return n_candidates * gen_cost + (horizon - insert_at)


def restart_cost(horizon):
    """Incremental agent-turns for a full restart: a whole new trajectory."""
    return float(horizon)


def survival_curve(failure_times, horizon):
    """Turn-indexed survival S(t) for t = 0..horizon-1.

    `failure_times` holds, per trajectory, the first derailed turn or
    None if the trajectory never derailed. S(t) is the fraction of
    trajectories still on track at turn t, i.e. with failure time > t
    or None. This is the paper's turn-indexed survival metric: a repair
    that only postpones derailment shows up here even when final
    success does not move.
    """
    n = len(failure_times)
    if n == 0:
        return [0.0] * horizon
    return [sum(1 for ft in failure_times if ft is None or ft > t) / n
            for t in range(horizon)]


def wilson_ci(successes, n, z=1.959964):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


T, THR = 24, 18
SEEDS = [20261213, 20261214, 20261215, 20261216]
N_TASKS = 5000
ARMS = ["no_repair", "restart", "partial_bon8", "partial_bon1",
        "partial_self_bon8", "partial_oracle_bon8",
        "replay_no_intervention"]


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def run_turns(rng, difficulty, start, derailed, boost_q=0.0, k=None,
              tau=None):
    """Simulate turns [start, T). Returns (good_flags, derailed_flags,
    first_derail_turn_or_None). Intervention terms apply if k is set."""
    good, der = [], []
    first_der = None
    p_h = clip(0.88 + difficulty, 0.50, 0.98)
    p_d = clip(0.45 + difficulty, 0.10, 0.80)
    for t in range(start, T):
        if not derailed:
            h = 0.004 + 0.0022 * t
            if k is not None:
                q_eff = boost_q * locality(k, tau)
                mult = clip(math.exp(-4.0 * q_eff * 0.85 ** (t - k)),
                            0.15, 2.5)
                h *= mult
            if rng.random() < h:
                derailed = True
        elif rng.random() < 0.03:
            derailed = False
        if derailed and first_der is None:
            first_der = t
        p = p_d if derailed else p_h
        if k is not None:
            p = clip(p + intervention_boost(boost_q, k, tau, t), 0.02, 0.99)
        good.append(rng.random() < p)
        der.append(derailed)
    return good, der, first_der


def original(rng):
    difficulty = rng.gauss(0.0, 0.07)
    good, der, tau = run_turns(rng, difficulty, 0, False)
    return {"difficulty": difficulty, "good": good, "der": der,
            "tau": tau, "success": sum(good) >= THR}


def signals(rng, der, sd=0.25):
    return [rng.gauss(0.30 if d else 0.80, sd) for d in der]


def partial_arm(rng, orig, n_cand, q_mean, q_sd, k, verifier_sd=0.12,
                intervene=True):
    """Replay from k with a BoN-selected intervention. Returns
    (success, incremental_cost, final_first_derail, selected_q)."""
    tau = orig["tau"] if orig["tau"] is not None else k
    if intervene:
        qs = [clip(rng.gauss(q_mean, q_sd), -0.30, 0.45)
              for _ in range(n_cand)]
        scores = [q + rng.gauss(0.0, verifier_sd) for q in qs]
        q = qs[select_best_of_n(scores)]
    else:
        q = 0.0
    derailed_at_k = orig["der"][k] if k < T else False
    if intervene and derailed_at_k:
        p_clear = clip(0.35 + 1.6 * q * locality(k, tau), 0.02, 0.92)
        if rng.random() < p_clear:
            derailed_at_k = False
    good, der, first_der = run_turns(
        rng, orig["difficulty"], k, derailed_at_k,
        boost_q=q if intervene else 0.0, k=k if intervene else None,
        tau=tau)
    total_good = sum(orig["good"][:k]) + sum(good)
    # final trajectory first-derailment: prefix derailment before k counts
    prefix_tau = next((t for t in range(k) if orig["der"][t]), None)
    final_tau = prefix_tau if prefix_tau is not None else first_der
    cost = repair_cost(T, k, n_cand if intervene else 0)
    return total_good >= THR, cost, final_tau, q


def run_seed(seed):
    rng = random.Random(seed)
    # per-arm per-task records: (success, incremental_cost, final_tau)
    rec = {a: [] for a in ARMS}
    sens = {s: [] for s in ("q_mean_0", "verifier_sd_0.30",
                             "signal_sd_0.40")}
    det_err, sel_q, bon1_q = [], [], []
    failed_cases = []  # (orig, k) for the post-hoc BoN sweep
    n_failed = 0
    for _ in range(N_TASKS):
        orig = original(rng)
        if orig["success"]:
            for a in ARMS:
                rec[a].append((True, 0.0, orig["tau"]))
            for s in sens:
                sens[s].append(True)
            continue
        n_failed += 1
        k = detect_onset(signals(rng, orig["der"]))
        failed_cases.append((orig, k))
        if orig["tau"] is not None:
            det_err.append(k - orig["tau"])
        rec["no_repair"].append((False, 0.0, orig["tau"]))
        g, d, tau_r = run_turns(rng, orig["difficulty"], 0, False)
        rec["restart"].append((sum(g) >= THR, restart_cost(T), tau_r))
        s, c, ft, q = partial_arm(rng, orig, 8, 0.10, 0.16, k)
        rec["partial_bon8"].append((s, c, ft)); sel_q.append(q)
        s, c, ft, q1 = partial_arm(rng, orig, 1, 0.10, 0.16, k)
        rec["partial_bon1"].append((s, c, ft)); bon1_q.append(q1)
        rec["partial_self_bon8"].append(
            partial_arm(rng, orig, 8, 0.02, 0.18, k)[:3])
        k_or = orig["tau"] if orig["tau"] is not None else k
        rec["partial_oracle_bon8"].append(
            partial_arm(rng, orig, 8, 0.10, 0.16, k_or)[:3])
        rec["replay_no_intervention"].append(
            partial_arm(rng, orig, 0, 0.0, 0.0, k, intervene=False)[:3])
        # sensitivity variants of partial_bon8
        sens["q_mean_0"].append(
            partial_arm(rng, orig, 8, 0.00, 0.16, k)[0])
        sens["verifier_sd_0.30"].append(
            partial_arm(rng, orig, 8, 0.10, 0.16, k,
                        verifier_sd=0.30)[0])
        k_noisy = detect_onset(signals(rng, orig["der"], sd=0.40))
        sens["signal_sd_0.40"].append(
            partial_arm(rng, orig, 8, 0.10, 0.16, k_noisy)[0])
    return rec, sens, det_err, sel_q, bon1_q, n_failed, failed_cases


def paired_diff(a, b):
    """Mean paired success difference a-b with normal 95% CI."""
    diffs = [(1.0 if x[0] else 0.0) - (1.0 if y[0] else 0.0)
             for x, y in zip(a, b)]
    n = len(diffs)
    m = sum(diffs) / n
    var = sum((d - m) ** 2 for d in diffs) / (n - 1)
    half = 1.959964 * math.sqrt(var / n)
    return m, m - half, m + half


def main():
    pooled = {a: [] for a in ARMS}
    sens_pool = {}
    det_err, sel_q, bon1_q = [], [], []
    failed_all = []
    per_seed = {}
    total_failed = 0
    for seed in SEEDS:
        rec, sens, de, sq, bq, nf, fc = run_seed(seed)
        failed_all.extend(fc)
        total_failed += nf
        det_err += de; sel_q += sq; bon1_q += bq
        per_seed[str(seed)] = {
            a: round(sum(r[0] for r in rec[a]) / N_TASKS, 4) for a in ARMS}
        for a in ARMS:
            pooled[a] += rec[a]
        for s, v in sens.items():
            sens_pool.setdefault(s, []).extend(v)
    n = len(pooled["no_repair"])
    arms = {}
    for a in ARMS:
        succ = sum(r[0] for r in pooled[a])
        incr_failed = (sum(r[1] for r in pooled[a]) / total_failed
                       if total_failed else 0.0)
        surv = survival_curve([r[2] for r in pooled[a]], T)
        arms[a] = {
            "success_rate": succ / n,
            "success_ci95": list(wilson_ci(succ, n)),
            "incr_cost_per_failed": incr_failed,
            "total_cost_per_task": T + sum(r[1] for r in pooled[a]) / n,
            "survival_S23": surv[T - 1],
            "survival_auc": sum(surv) / T,
            "survival_curve": [round(x, 4) for x in surv],
        }
    diffs = {}
    for a in ARMS[1:]:
        for base in ("no_repair", "restart"):
            if a != base:
                m, lo, hi = paired_diff(pooled[a], pooled[base])
                diffs[f"{a}_minus_{base}"] = {"diff": m, "ci95": [lo, hi]}
    m_bon1, lo_bon1, _ = paired_diff(pooled["partial_bon8"],
                                     pooled["partial_bon1"])
    m_replay, lo_replay, _ = paired_diff(
        pooled["partial_bon8"], pooled["replay_no_intervention"])
    diffs["partial_bon8_minus_partial_bon1"] = {"diff": m_bon1,
                                                "ci95_lo": lo_bon1}
    diffs["partial_bon8_minus_replay_no_intervention"] = {
        "diff": m_replay, "ci95_lo": lo_replay}

    p = arms["partial_bon8"]
    crit = {
        "c1_beats_no_repair_5pp_ci": (
            diffs["partial_bon8_minus_no_repair"]["diff"] >= 0.05
            and diffs["partial_bon8_minus_no_repair"]["ci95"][0] > 0),
        "c2_within_3pp_of_restart": (
            p["success_rate"] >= arms["restart"]["success_rate"] - 0.03),
        "c3_cost_le_0.85_restart": (
            p["incr_cost_per_failed"]
            <= 0.85 * arms["restart"]["incr_cost_per_failed"]),
        "c4_bon_and_intervention_work": (m_bon1 >= 0.01
                                         and m_replay >= 0.02),
    }
    if all(crit.values()):
        verdict = "SUPPORTED"
    elif (diffs["partial_bon8_minus_no_repair"]["diff"] <= 0.01
          or (p["success_rate"] < arms["restart"]["success_rate"] - 0.05
              and p["incr_cost_per_failed"]
              >= arms["restart"]["incr_cost_per_failed"])):
        verdict = "NEGATIVE"
    else:
        verdict = "INCONCLUSIVE"

    # post-hoc BoN sweep (separate RNG; primary arms untouched)
    sweep_rng = random.Random(20261213 + 999)
    sweep = {}
    n_succ_orig = n - total_failed
    for n_cand in (2, 4, 16):
        succ = n_succ_orig
        cost_sum = 0.0
        for orig, k in failed_all:
            s, c, _ft, _q = partial_arm(sweep_rng, orig, n_cand,
                                        0.10, 0.16, k)
            succ += 1 if s else 0
            cost_sum += c
        sweep[f"partial_bon{n_cand}"] = {
            "success_rate": succ / n,
            "incr_cost_per_failed": cost_sum / total_failed,
        }
    det_sorted = sorted(det_err)
    results = {
        "paper": "arXiv:2612.17271",
        "seeds": SEEDS, "n_tasks": n, "n_failed_originals": total_failed,
        "horizon": T, "success_threshold_good_turns": THR,
        "arms": arms, "paired_diffs": diffs,
        "per_seed_success": per_seed,
        "detection_error_k_minus_tau": {
            "mean": sum(det_err) / len(det_err),
            "median": det_sorted[len(det_sorted) // 2],
            "frac_exact": sum(1 for e in det_err if e == 0) / len(det_err),
            "frac_early": sum(1 for e in det_err if e < 0) / len(det_err),
            "frac_late_gt2": sum(1 for e in det_err if e > 2) / len(det_err),
        },
        "selected_q_bon8_mean": sum(sel_q) / len(sel_q),
        "selected_q_bon8_frac_negative":
            sum(1 for q in sel_q if q < 0) / len(sel_q),
        "q_bon1_mean": sum(bon1_q) / len(bon1_q),
        "sensitivity_partial_bon8_success": {
            s: sum(v) / len(v) for s, v in sens_pool.items()},
        "posthoc_bon_sweep": sweep,
        "preregistered_criteria": crit,
        "verdict": verdict,
    }
    out = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"tasks={n} failed_originals={total_failed} "
          f"({total_failed / n:.3f})")
    print(f"{'arm':26s} {'success':>8s} {'95% CI':>17s} "
          f"{'incr/failed':>11s} {'total/task':>10s} {'S(23)':>6s} "
          f"{'S-AUC':>6s}")
    for a in ARMS:
        r = arms[a]
        print(f"{a:26s} {r['success_rate']:8.4f} "
              f"[{r['success_ci95'][0]:.4f},{r['success_ci95'][1]:.4f}] "
              f"{r['incr_cost_per_failed']:11.2f} "
              f"{r['total_cost_per_task']:10.2f} {r['survival_S23']:6.3f} "
              f"{r['survival_auc']:6.3f}")
    for k_, v in diffs.items():
        print(k_, round(v["diff"], 4),
              [round(x, 4) for x in v.get("ci95", [])])
    print("detection k-tau:", results["detection_error_k_minus_tau"])
    print("selected q bon8 mean", round(results["selected_q_bon8_mean"], 4),
          "frac<0", round(results["selected_q_bon8_frac_negative"], 4),
          "| bon1 q mean", round(results["q_bon1_mean"], 4))
    print("sensitivity:", {s: round(v, 4) for s, v in
                           results["sensitivity_partial_bon8_success"].items()})
    print("posthoc BoN sweep:", {s: (round(v["success_rate"], 4),
          round(v["incr_cost_per_failed"], 2))
          for s, v in sweep.items()})
    print("criteria:", crit)
    print("VERDICT:", verdict)


if __name__ == "__main__":
    main()
