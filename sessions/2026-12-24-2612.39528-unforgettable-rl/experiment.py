"""Deep test of PURL (arXiv:2612.39528) against PREREG.md criteria C1-C6.
Deterministic, stdlib only, writes elapsed-free results.json.
Rust parity leg uses rust/target/release/purl-parity if built
(RUST_BIN overrides); parity_cases.json is regenerated deterministically.
"""
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mechanism import (MDP, Uncertainty, box_around, certificate,
                       confidence_uncertainty, greedy_action, grow_box,
                       in_box, init_theta, intersect_boxes, log_volume,
                       logits, metrics, min_interval_simplex, offsets,
                       sample_counts, scaled, train_ce, uniform_box)

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 39528


def r10(x):
    if isinstance(x, float):
        return round(x, 10)
    if isinstance(x, dict):
        return {k: r10(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r10(v) for v in x]
    return x


# ------------------------------------------------------------ builders ---
def gridworld(goal, n=5):
    nS, nA = n * n, 4
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    trans, reward = [], []
    for s in range(nS):
        r, c = divmod(s, n)
        trow, rrow = [], []
        for a in range(nA):
            outcomes = [(a, 0.8)]
            outcomes += [(2, 0.1), (3, 0.1)] if a in (0, 1) else \
                [(0, 0.1), (1, 0.1)]
            probs = {}
            for da, pa in outcomes:
                dr, dc = dirs[da]
                nr, nc = r + dr, c + dc
                if not (0 <= nr < n and 0 <= nc < n):
                    nr, nc = r, c
                sp = nr * n + nc
                probs[sp] = probs.get(sp, 0.0) + pa
            entries = sorted(probs.items())
            trow.append(entries)
            rrow.append(sum(p * (1.0 if sp == goal else -0.01)
                            for sp, p in entries))
        trans.append(trow)
        reward.append(rrow)
    rho = [0.0] * nS
    rho[nS // 2] = 1.0
    return MDP(nS, nA, 50, 0.98, trans, reward, rho, terminal={goal})


def random_mdp(rng, nS, nA, horizon, gamma, reward_lo=-1.0, reward_hi=1.0,
               n_terminal=1):
    trans, reward = [], []
    for s in range(nS):
        trow, rrow = [], []
        for a in range(nA):
            k = rng.randint(2, min(4, nS))
            succ = rng.sample(range(nS), k)
            w = [rng.random() + 0.05 for _ in succ]
            z = sum(w)
            trow.append(sorted((succ[i], w[i] / z) for i in range(k)))
            rrow.append(rng.uniform(reward_lo, reward_hi))
        trans.append(trow)
        reward.append(rrow)
    rho_w = [rng.random() + 0.05 for _ in range(nS)]
    z = sum(rho_w)
    rho = [x / z for x in rho_w]
    terminal = set(rng.sample(range(nS), n_terminal))
    return MDP(nS, nA, horizon, gamma, trans, reward, rho, terminal)


def widened_uncertainty(rng, mdp, eps_max=0.05):
    trans_unc, r_lower = [], []
    for s in range(mdp.nS):
        trow, rrow = [], []
        for a in range(mdp.nA):
            true = dict(mdp.trans[s][a])
            entries = []
            for sp in range(mdp.nS):
                eps = rng.uniform(0.0, eps_max)
                p = true.get(sp, 0.0)
                entries.append((sp, max(0.0, p - eps), min(1.0, p + eps)))
            trow.append(entries)
            rrow.append(mdp.reward[s][a] - rng.uniform(0.0, eps_max))
        trans_unc.append(trow)
        r_lower.append(rrow)
    rho_lo = [max(0.0, p - rng.uniform(0, 0.02)) for p in mdp.rho]
    rho_hi = [min(1.0, p + rng.uniform(0, 0.02)) for p in mdp.rho]
    return Uncertainty(trans_unc, r_lower, rho_lo, rho_hi)


def theta_return(mdp, theta, nIn, H, actives):
    acts = [greedy_action(theta, nIn, H, mdp.nA, actives[s])[0]
            for s in range(mdp.nS)]
    return mdp.evaluate_actions(acts), acts


# ------------------------------------------------------------------ C1 ---
def leg_soundness():
    rng = random.Random(SEED + 1)
    cases, samples_per = 160, 100
    violations = cover_checks = cover_misses = 0
    min_slack = float("inf")
    singleton_checked = singleton_max_diff = 0
    singleton_max_diff = 0.0
    for _ in range(cases):
        nS = rng.randint(8, 12)
        nA, H = 3, 8
        mdp = random_mdp(rng, nS, nA, 15, 0.95)
        theta = init_theta(rng, nS, H, nA, scale1=0.8, scale2=0.6)
        half = [10 ** rng.uniform(-3.0, -0.6) for _ in theta]
        lo, hi = box_around(theta, half)
        actives = [[(s, 1.0)] for s in range(nS)]
        unc = widened_uncertainty(rng, mdp)
        L, cover = certificate(mdp, unc, lo, hi, nS, H, actives)
        for k in range(samples_per):
            if k % 2 == 0:
                th = [rng.uniform(lo[i], hi[i]) for i in range(len(theta))]
            else:
                th = [lo[i] if rng.random() < 0.5 else hi[i]
                      for i in range(len(theta))]
            J, acts = theta_return(mdp, th, nS, H, actives)
            if L > J + 1e-9:
                violations += 1
            min_slack = min(min_slack, J - L)
            for s in range(nS):
                cover_checks += 1
                if acts[s] not in cover[s]:
                    cover_misses += 1
        # singleton tightness, known MDP
        margins = []
        for s in range(nS):
            lg = sorted(logits(theta, nS, H, nA, actives[s]), reverse=True)
            margins.append(lg[0] - lg[1])
        if min(margins) > 1e-6:
            Ls, _ = certificate(mdp, Uncertainty.known(mdp), list(theta),
                                list(theta), nS, H, actives)
            J, _ = theta_return(mdp, theta, nS, H, actives)
            singleton_checked += 1
            singleton_max_diff = max(singleton_max_diff, abs(Ls - J))
    return {
        "cases": cases, "samples_per_case": samples_per,
        "violations": violations, "min_slack_J_minus_L": min_slack,
        "cover_checks": cover_checks, "cover_misses": cover_misses,
        "singleton_checked": singleton_checked,
        "singleton_max_abs_diff": singleton_max_diff,
        "pass": violations == 0 and cover_misses == 0
        and singleton_max_diff <= 1e-9 and singleton_checked >= 100,
    }


# ------------------------------------------------------------------ C5 ---
def brute_interval_simplex(values, lo, hi):
    n = len(values)
    best = float("inf")
    for frac in range(-1, n):
        others = [i for i in range(n) if i != frac]
        for mask in range(1 << len(others)):
            p = [0.0] * n
            for k, i in enumerate(others):
                p[i] = hi[i] if (mask >> k) & 1 else lo[i]
            if frac >= 0:
                p[frac] = 1.0 - sum(p[i] for i in others)
                if not (lo[frac] - 1e-12 <= p[frac] <= hi[frac] + 1e-12):
                    continue
            elif abs(sum(p) - 1.0) > 1e-12:
                continue
            best = min(best, sum(p[i] * values[i] for i in range(n)))
    return best


def leg_lp_and_monotonicity():
    rng = random.Random(SEED + 5)
    lp_cases, lp_max_diff = 1200, 0.0
    for _ in range(lp_cases):
        n = rng.randint(2, 6)
        lo = [rng.uniform(0.0, 0.15) for _ in range(n)]
        hi = [x + rng.uniform(0.05, 0.6) for x in lo]
        if sum(lo) > 1.0:
            lo = [x * 0.9 / sum(lo) for x in lo]
            hi = [max(h, l) for h, l in zip(hi, lo)]
        if sum(hi) < 1.0:
            hi[rng.randrange(n)] += 1.0 - sum(hi) + 0.1
        values = [rng.uniform(-2, 2) for _ in range(n)]
        diff = abs(min_interval_simplex(values, lo, hi)
                   - brute_interval_simplex(values, lo, hi))
        lp_max_diff = max(lp_max_diff, diff)
    mono_cases, mono_violations = 200, 0
    for _ in range(mono_cases):
        nS, nA, H = 8, 3, 6
        mdp = random_mdp(rng, nS, nA, 12, 0.95)
        theta = init_theta(rng, nS, H, nA)
        base_half = [10 ** rng.uniform(-2.5, -0.7) for _ in theta]
        actives = [[(s, 1.0)] for s in range(nS)]
        unc = widened_uncertainty(rng, mdp)
        prev_L = None
        for scale in (0.0, 0.25, 0.5, 1.0, 2.0):
            lo, hi = box_around(theta, [w * scale for w in base_half])
            L, _ = certificate(mdp, unc, lo, hi, nS, H, actives)
            if prev_L is not None and L > prev_L + 1e-12:
                mono_violations += 1
            prev_L = L
    # huge box: cover = all actions, L = adversarial return (known MDP)
    mdp = random_mdp(rng, 8, 3, 12, 0.95)
    theta = init_theta(rng, 8, 6, 3)
    lo, hi = box_around(theta, [50.0] * len(theta))
    L_huge, cover_huge = certificate(
        mdp, Uncertainty.known(mdp), lo, hi, 8, 6,
        [[(s, 1.0)] for s in range(8)])
    return {
        "lp_cases": lp_cases, "lp_max_abs_diff": lp_max_diff,
        "monotonicity_cases": mono_cases,
        "monotonicity_violations": mono_violations,
        "huge_box_cover_all": all(len(c) == 3 for c in cover_huge),
        "huge_box_L_minus_Jlow": L_huge - mdp.adversarial_return(),
        "pass": lp_max_diff <= 1e-9 and mono_violations == 0,
    }


# ------------------------------------------------------- sequential leg --
def leg_sequential():
    goals = [0, 4, 24, 20]
    tasks = [gridworld(g) for g in goals]
    K = len(tasks)
    nIn, H, nA = 29, 16, 4
    epochs, lr, zeta = 1500, 0.01, 0.9
    j_high = [t.optimal()[0] for t in tasks]
    j_low = [t.adversarial_return() for t in tasks]
    opt_actions = [t.optimal()[1] for t in tasks]

    def actives(task):
        return [[(s, 1.0), (25 + task, 1.0)] for s in range(25)]

    def scaled_row(theta):
        row = []
        for i, t in enumerate(tasks):
            J, _ = theta_return(t, theta, nIn, H, actives(i))
            row.append(scaled(J, j_low[i], j_high[i]))
        return row

    def examples(i):
        return [(actives(i)[s], opt_actions[i][s]) for s in range(25)
                if s not in tasks[i].terminal]

    rng = random.Random(SEED)
    theta0 = init_theta(rng, nIn, H, nA)
    init_row = scaled_row(theta0)
    methods = {}

    # --- PURL (coordinate GrowBox) ---
    theta = list(theta0)
    box = ([-1e18] * len(theta), [1e18] * len(theta))
    boxes, j_mins, j_hats, stage_rows = [], [], [], []
    grow_info = []
    improvements = []
    for i, t in enumerate(tasks):
        before = scaled_row(theta)[i]
        theta = train_ce(theta, nIn, H, nA, examples(i), epochs=epochs,
                         lr=lr, box=box)
        stage_rows.append(scaled_row(theta))
        improvements.append(stage_rows[-1][i] - before)
        unc = Uncertainty.known(t)
        jhat, _ = certificate(t, unc, list(theta), list(theta), nIn, H,
                              actives(i))
        j_hats.append(jhat)
        j_min = j_low[i] + zeta * (jhat - j_low[i])
        j_mins.append(j_min)
        if i < K - 1:
            gbox, L, calls = grow_box(t, unc, theta, box, j_min, nIn, H,
                                      actives(i))
            ubox, uL = uniform_box(t, unc, theta, box, j_min, nIn, H,
                                   actives(i))
            half = [(gbox[1][k] - gbox[0][k]) / 2
                    for k in range(len(theta))]
            grow_info.append({
                "task": i, "j_hat": jhat, "j_min": j_min, "L_box": L,
                "cert_calls": calls,
                "halfwidth_median": statistics.median(half),
                "halfwidth_max": max(half),
                "frac_halfwidth_pos": sum(1 for x in half if x > 1e-9)
                / len(half),
                "log_volume_grown": log_volume(gbox),
                "log_volume_uniform": log_volume(ubox),
                "uniform_halfwidth": (ubox[1][0] - ubox[0][0]) / 2,
            })
            boxes.append(gbox)
            box = intersect_boxes(box, gbox)
    final_theta = theta
    ap, aip, af = metrics([row[:] for row in stage_rows])
    scaled_jmin = [max(0.0, scaled(j_mins[i], j_low[i], j_high[i]))
                   if i < K - 1 else
                   max(0.0, scaled(j_hats[i], j_low[i], j_high[i]))
                   for i in range(K)]
    ap_bound = sum(scaled_jmin) / K
    aip_bound = sum(sum(scaled_jmin[:j + 1]) / (j + 1)
                    for j in range(K)) / K
    af_bound = sum(1.0 - scaled_jmin[i] for i in range(K - 1)) / (K - 1)
    final_J = []
    for i, t in enumerate(tasks):
        J, _ = theta_return(t, final_theta, nIn, H, actives(i))
        final_J.append(J)
    methods["purl"] = {
        "stage_scaled_rows": stage_rows, "AP": ap, "AIP": aip, "AF": af,
        "AP_bound": ap_bound, "AIP_bound": aip_bound, "AF_bound": af_bound,
        "j_hats": j_hats, "j_mins": j_mins, "final_J": final_J,
        "retention_slack_min": min(final_J[i] - j_mins[i]
                                   for i in range(K - 1)),
        "final_in_all_boxes": all(in_box(final_theta, b, tol=1e-12)
                                  for b in boxes),
        "mean_stage_improvement": sum(improvements) / K,
        "grow": grow_info,
    }

    # --- baselines: unconstrained FT, frozen, L2-to-previous, uniform box
    def run_baseline(name, box_mode=None, l2=0.0, freeze_after_first=False):
        theta = list(theta0)
        box = ([-1e18] * len(theta), [1e18] * len(theta))
        rows, anchor = [], None
        for i, t in enumerate(tasks):
            if not (freeze_after_first and i > 0):
                theta = train_ce(theta, nIn, H, nA, examples(i),
                                 epochs=epochs, lr=lr, box=box,
                                 anchor=anchor, l2=l2)
            rows.append(scaled_row(theta))
            anchor = list(theta)
            if box_mode == "uniform" and i < K - 1:
                unc = Uncertainty.known(t)
                jhat, _ = certificate(t, unc, list(theta), list(theta),
                                      nIn, H, actives(i))
                j_min = j_low[i] + zeta * (jhat - j_low[i])
                ubox, _ = uniform_box(t, unc, theta, box, j_min, nIn, H,
                                      actives(i))
                box = intersect_boxes(box, ubox)
        b_ap, b_aip, b_af = metrics([r[:] for r in rows])
        methods[name] = {"stage_scaled_rows": rows, "AP": b_ap,
                         "AIP": b_aip, "AF": b_af}

    run_baseline("unconstrained_ft")
    run_baseline("frozen_after_task1", freeze_after_first=True)
    for lam in (1.0, 10.0, 100.0):
        run_baseline(f"l2_lambda_{lam:g}", l2=lam)
    run_baseline("uniform_box_ablation", box_mode="uniform")

    p, ft, fr = methods["purl"], methods["unconstrained_ft"], \
        methods["frozen_after_task1"]
    c2 = (p["final_in_all_boxes"] and p["retention_slack_min"] >= -1e-9
          and p["AF"] <= p["AF_bound"] + 1e-9 and p["AF"] <= 0.10
          and p["AF"] <= ft["AF"] - 0.10)
    c3 = (p["AP"] >= 0.55 and p["AP"] >= fr["AP"] + 0.15
          and p["mean_stage_improvement"] >= 0.10)
    c5_grow = all(g["L_box"] >= g["j_min"] - 1e-12
                  and g["frac_halfwidth_pos"] >= 0.5
                  and g["log_volume_grown"] > g["log_volume_uniform"]
                  for g in grow_info)
    return {"init_scaled_row": init_row, "j_high": j_high,
            "j_low": j_low, "zeta": zeta, "epochs": epochs, "lr": lr,
            "methods": methods, "C2_pass": c2, "C3_pass": c3,
            "C5_grow_pass": c5_grow}



def leg_sequential_extra_seeds():
    """Descriptive robustness: PURL sequential leg on 2 extra init seeds
    (criteria C2/C3 remain on the preregistered main seed)."""
    goals = [0, 4, 24, 20]
    tasks = [gridworld(g) for g in goals]
    nIn, H, nA, epochs, lr, zeta = 29, 16, 4, 1500, 0.01, 0.9
    j_high = [t.optimal()[0] for t in tasks]
    j_low = [t.adversarial_return() for t in tasks]
    opt_actions = [t.optimal()[1] for t in tasks]

    def actives(task):
        return [[(s, 1.0), (25 + task, 1.0)] for s in range(25)]

    out = {}
    for seed in (SEED + 1, SEED + 2):
        rng = random.Random(seed)
        theta = init_theta(rng, nIn, H, nA)
        box = ([-1e18] * len(theta), [1e18] * len(theta))
        rows, j_mins, boxes = [], [], []
        for i, t in enumerate(tasks):
            examples = [(actives(i)[s], opt_actions[i][s])
                        for s in range(25) if s not in t.terminal]
            theta = train_ce(theta, nIn, H, nA, examples, epochs=epochs,
                             lr=lr, box=box)
            row = []
            for k, tk in enumerate(tasks):
                J, _ = theta_return(tk, theta, nIn, H, actives(k))
                row.append(scaled(J, j_low[k], j_high[k]))
            rows.append(row)
            unc = Uncertainty.known(t)
            jhat, _ = certificate(t, unc, list(theta), list(theta), nIn,
                                  H, actives(i))
            j_min = j_low[i] + zeta * (jhat - j_low[i])
            j_mins.append(j_min)
            if i < len(tasks) - 1:
                gbox, L, calls = grow_box(t, unc, theta, box, j_min, nIn,
                                          H, actives(i))
                boxes.append(gbox)
                box = intersect_boxes(box, gbox)
        ap, aip, af = metrics([r[:] for r in rows])
        final_J = [theta_return(tasks[i], theta, nIn, H, actives(i))[0]
                   for i in range(len(tasks))]
        out[str(seed)] = {
            "stage_scaled_rows": rows, "AP": ap, "AIP": aip, "AF": af,
            "retention_slack_min": min(final_J[i] - j_mins[i]
                                       for i in range(len(tasks) - 1)),
            "final_in_all_boxes": all(in_box(theta, b, tol=1e-12)
                                      for b in boxes),
        }
    return out


# ------------------------------------------------------------------ C4 ---
def leg_confidence():
    rng = random.Random(SEED + 4)
    nS, nA, H = 8, 3, 6
    mdp = random_mdp(rng, nS, nA, 15, 0.95, reward_lo=-0.4, reward_hi=0.4)
    theta = init_theta(rng, nS, H, nA)
    lo, hi = box_around(theta, [0.02] * len(theta))
    actives = [[(s, 1.0)] for s in range(nS)]
    J_theta, _ = theta_return(mdp, theta, nS, H, actives)
    delta, n_per, trials = 0.05, 1000, 400
    covered = cond_violations = cond_checks = 0
    for _ in range(trials):
        counts = sample_counts(rng, mdp, n_per)
        reward_means = [[mdp.reward[s][a] + sum(
            rng.random() - 0.5 for _ in range(n_per)) / n_per
            for a in range(nA)] for s in range(nS)]
        unc, _eps = confidence_uncertainty(mdp, counts, n_per, delta,
                                           reward_means=reward_means)
        ok = True
        for s in range(nS):
            for a in range(nA):
                true = dict(mdp.trans[s][a])
                for sp, plo, phi in unc.trans_unc[s][a]:
                    if not (plo <= true.get(sp, 0.0) <= phi):
                        ok = False
                if unc.r_lower[s][a] > mdp.reward[s][a]:
                    ok = False
        if ok:
            covered += 1
            L, _ = certificate(mdp, unc, lo, hi, nS, H, actives)
            for _ in range(10):
                th = [rng.uniform(lo[i], hi[i])
                      for i in range(len(theta))]
                J, _ = theta_return(mdp, th, nS, H, actives)
                cond_checks += 1
                if L > J + 1e-9:
                    cond_violations += 1
    # gap vs n: exact-count (phat = p) width scaling over 20 configs
    gaps = {}
    for n in (100, 1000, 10000, 100000):
        rng2 = random.Random(SEED + 44)
        tot = 0.0
        for _ in range(20):
            m2 = random_mdp(rng2, nS, nA, 15, 0.95, reward_lo=-0.4,
                            reward_hi=0.4)
            th2 = init_theta(rng2, nS, H, nA)
            lo2, hi2 = box_around(th2, [0.02] * len(th2))
            counts = [[{sp: p * n for sp, p in m2.trans[s][a]}
                       for a in range(nA)] for s in range(nS)]
            unc, _ = confidence_uncertainty(m2, counts, n, delta)
            L, _ = certificate(m2, unc, lo2, hi2, nS, H, actives)
            J2, _ = theta_return(m2, th2, nS, H, actives)
            tot += J2 - L
        gaps[n] = tot / 20
    gap_list = [gaps[n] for n in (100, 1000, 10000, 100000)]
    return {
        "trials": trials, "delta": delta, "n_per_sa": n_per,
        "coverage": covered / trials, "covered": covered,
        "conditional_checks": cond_checks,
        "conditional_violations": cond_violations,
        "mean_gap_by_n": {str(n): gaps[n] for n in gaps},
        "pass": covered / trials >= 0.92 and cond_violations == 0
        and all(x > y for x, y in zip(gap_list, gap_list[1:]))
        and gaps[100000] <= gaps[1000] / 3.0,
    }


# ------------------------------------------------------------------ C6 ---
def leg_rust_parity():
    rng = random.Random(SEED + 6)
    cases = []
    for _ in range(240):
        nS = rng.randint(5, 8)
        nA, H = 3, 6
        mdp = random_mdp(rng, nS, nA, 12, 0.95)
        theta = init_theta(rng, nS, H, nA)
        half = [10 ** rng.uniform(-3.0, -0.7) for _ in theta]
        lo, hi = box_around(theta, half)
        unc = widened_uncertainty(rng, mdp, eps_max=0.03)
        # sparsify: drop entries with phi == 0
        trans_unc = [[[[sp, plo, phi] for sp, plo, phi
                       in unc.trans_unc[s][a] if phi > 0.0]
                      for a in range(nA)] for s in range(nS)]
        case = {
            "nS": nS, "nA": nA, "T": mdp.T, "gamma": mdp.gamma,
            "nIn": nS, "H": H, "theta": theta, "lo": lo, "hi": hi,
            "terminal": sorted(mdp.terminal),
            "rho_lo": unc.rho_lo, "rho_hi": unc.rho_hi,
            "r_lower": unc.r_lower, "trans_unc": trans_unc,
            "actives": [[[s, 1.0]] for s in range(nS)],
        }
        cases.append(r10(case))
    cases_path = os.path.join(HERE, "parity_cases.json")
    with open(cases_path, "w") as f:
        json.dump({"cases": cases}, f)
    # python reference from the rounded cases as written
    py_results = []
    for case in cases:
        nS, nA = case["nS"], case["nA"]
        dummy_trans = [[[(0, 1.0)] for _ in range(nA)] for _ in range(nS)]
        dummy_reward = [[0.0] * nA for _ in range(nS)]
        mdp = MDP(nS, nA, case["T"], case["gamma"], dummy_trans,
                  dummy_reward, case["rho_lo"],
                  terminal=set(case["terminal"]))
        unc = Uncertainty(
            [[[(e[0], e[1], e[2]) for e in case["trans_unc"][s][a]]
              for a in range(nA)] for s in range(nS)],
            case["r_lower"], case["rho_lo"], case["rho_hi"])
        actives = [[(e[0], e[1]) for e in case["actives"][s]]
                   for s in range(nS)]
        L, cover = certificate(mdp, unc, case["lo"], case["hi"],
                               case["nIn"], case["H"], actives)
        py_results.append((L, cover))
    rust_bin = os.environ.get(
        "RUST_BIN", os.path.join(HERE, "rust", "target", "release",
                                 "purl-parity"))
    if not os.path.exists(rust_bin):
        return {"cases": len(cases), "rust_binary_found": False,
                "pass": False}
    out = subprocess.run([rust_bin, cases_path], capture_output=True,
                         text=True, timeout=300)
    if out.returncode != 0:
        return {"cases": len(cases), "rust_binary_found": True,
                "rust_error": out.stderr[-500:], "pass": False}
    rs_results = json.loads(out.stdout)["results"]
    max_diff, cover_mismatches = 0.0, 0
    for (L, cover), rs in zip(py_results, rs_results):
        max_diff = max(max_diff, abs(L - rs["L"]))
        if [list(c) for c in cover] != rs["cover"]:
            cover_mismatches += 1
    return {"cases": len(cases), "rust_binary_found": True,
            "max_abs_L_diff": max_diff,
            "cover_mismatches": cover_mismatches,
            "pass": max_diff <= 1e-9 and cover_mismatches == 0
            and len(rs_results) == len(cases)}


def leg_soak():
    rng = random.Random(SEED + 7)
    nS, nA, H = 200, 4, 16
    mdp = random_mdp(rng, nS, nA, 100, 0.99)
    theta = init_theta(rng, nS, H, nA)
    lo, hi = box_around(theta, [0.01] * len(theta))
    L, cover = certificate(mdp, Uncertainty.known(mdp), lo, hi, nS, H,
                           [[(s, 1.0)] for s in range(nS)])
    J, _ = theta_return(mdp, theta, nS, H, [[(s, 1.0)] for s in range(nS)])
    return {"nS": nS, "T": 100, "L": L, "J_theta": J,
            "sound": L <= J + 1e-9,
            "mean_cover_size": sum(len(c) for c in cover) / nS}


def main():
    results = {"paper": "arXiv:2612.39528", "seed": SEED}
    print("C1 soundness...", flush=True)
    results["C1"] = leg_soundness()
    print("C5 lp/monotonicity...", flush=True)
    results["C5_lp_mono"] = leg_lp_and_monotonicity()
    print("sequential...", flush=True)
    results["sequential"] = leg_sequential()
    print("sequential extra seeds...", flush=True)
    results["sequential_extra_seeds"] = leg_sequential_extra_seeds()
    print("C4 confidence...", flush=True)
    results["C4"] = leg_confidence()
    print("C6 rust parity...", flush=True)
    results["C6"] = leg_rust_parity()
    print("soak...", flush=True)
    results["soak"] = leg_soak()
    seq = results["sequential"]
    criteria = {
        "C1": results["C1"]["pass"],
        "C2": seq["C2_pass"],
        "C3": seq["C3_pass"],
        "C4": results["C4"]["pass"],
        "C5": results["C5_lp_mono"]["pass"] and seq["C5_grow_pass"],
        "C6": results["C6"]["pass"],
    }
    results["criteria"] = criteria
    results["all_pass"] = all(criteria.values())
    results = r10(results)
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=1, sort_keys=True)
        f.write("\n")
    for k, v in criteria.items():
        print(k, "PASS" if v else "FAIL")
    print("OVERALL:", "ALL CRITERIA PASS" if results["all_pass"]
          else "SOME CRITERIA FAIL")
    p = seq["methods"]["purl"]
    print(f"PURL AP={p['AP']:.4f} AIP={p['AIP']:.4f} AF={p['AF']:.4f} "
          f"(bounds AP>={p['AP_bound']:.4f} AF<={p['AF_bound']:.4f})")
    for name in ("unconstrained_ft", "frozen_after_task1",
                 "l2_lambda_1", "l2_lambda_10", "l2_lambda_100",
                 "uniform_box_ablation"):
        m = seq["methods"][name]
        print(f"{name}: AP={m['AP']:.4f} AF={m['AF']:.4f}")


if __name__ == "__main__":
    main()
