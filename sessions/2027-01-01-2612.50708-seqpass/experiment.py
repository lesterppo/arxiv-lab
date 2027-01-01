"""SeqPass session experiment (arXiv 2612.50708, Lane A).

Exact legs by full enumeration + matched-budget pool Monte Carlo +
randomized sweep + parity digest. Deterministic seeds, elapsed-free
results.json. Run: python3 experiment.py
"""
import heapq
import json
import math
import os
import random
import statistics

import seqpass as sp

HERE = os.path.dirname(os.path.abspath(__file__))
PS = [0.01, 0.02, 0.05, 0.1, 0.3, 0.7]
KS = [1, 2, 4, 8, 16]
H = sp.HORIZON


def exact_legs():
    out = {}
    # C1 unbiasedness
    biases = {"indicator": 0.0, "chen": 0.0, "ipw_g0.85": 0.0}
    for p in PS:
        for k in KS:
            theta = sp.pass_at_k(p, k)
            biases["indicator"] = max(
                biases["indicator"], abs(sp.exact_indicator(p, k)[0] - theta))
            biases["chen"] = max(
                biases["chen"], abs(sp.exact_chen(p, H, k)[0] - theta))
            biases["ipw_g0.85"] = max(
                biases["ipw_g0.85"], abs(sp.exact_ipw(p, k, 0.85)[0] - theta))
    out["c1_max_abs_bias"] = biases
    out["c1_pass"] = all(v <= 1e-9 for v in biases.values())

    # C2 naive stopped + plug-in bias
    naive_err = 0.0
    naive_max = 0.0
    plugin_max = 0.0
    for p in PS:
        for k in KS:
            theta = sp.pass_at_k(p, k)
            bias = sp.exact_naive_futility(p, k, 3)[0] - theta
            if k > 3:
                naive_err = max(naive_err,
                                abs(bias + (theta - sp.pass_at_k(p, 3))))
            if k >= 8:
                naive_max = max(naive_max, abs(bias))
            plugin_max = max(plugin_max,
                             abs(sp.exact_plugin_fss(p, k)[0] - theta))
    out["c2_naive_bias_formula_err"] = naive_err
    out["c2_naive_max_abs_bias_kge8"] = naive_max
    out["c2_plugin_max_abs_bias"] = plugin_max
    out["c2_pass"] = naive_err <= 1e-12 and naive_max >= 0.05 \
        and plugin_max >= 0.02

    # C3 post-success variance reduction (equality at k=H, see PREREG)
    reductions = []
    strict_ok = True
    endpoint_equal = True
    for p in PS:
        if p > 0.3:
            continue
        for k in KS:
            if k < 2:
                continue
            vi = sp.exact_indicator(p, k)[1]
            vc = sp.exact_chen(p, H, k)[1]
            reductions.append(1.0 - vc / vi)
            if k < H and not vc < vi:
                strict_ok = False
            if k == H and abs(vc - vi) > 1e-12:
                endpoint_equal = False
    out["c3_median_var_reduction"] = statistics.median(reductions)
    out["c3_strict_k_lt_h"] = strict_ok
    out["c3_endpoint_k_eq_h_equal"] = endpoint_equal
    out["c3_pass"] = strict_ok and endpoint_equal \
        and out["c3_median_var_reduction"] >= 0.30

    # C4 coverage violation witness
    gammas = [0.5, 0.7, 0.85, 1.0]
    ipw_vars = [sp.exact_ipw(0.05, 16, g)[1] for g in gammas]
    ipw_bias = [abs(sp.exact_ipw(0.05, 16, g)[0] - sp.pass_at_k(0.05, 16))
                for g in gammas]
    out["c4_ipw_var_by_gamma"] = dict(zip([str(g) for g in gammas], ipw_vars))
    out["c4_ipw_max_bias_by_gamma"] = max(ipw_bias)
    out["c4_coverage_flags"] = {
        "gamma_zero_flagged": not sp.endpoint_coverage_ok(
            [0.9, 0.9, 0.0] + [0.9] * 12),
        "gamma_pos_ok": sp.endpoint_coverage_ok([0.85] * 15),
        "short_flagged": not sp.endpoint_coverage_ok([0.9] * 5),
    }
    out["c4_pass"] = all(out["c4_coverage_flags"].values()) \
        and all(a > b for a, b in zip(ipw_vars, ipw_vars[1:])) \
        and max(ipw_bias) <= 1e-9

    # C6 variance lower bound + sharpness
    sharp_err = 0.0
    ipw_bound_ok = True
    chen_bound_ok = True
    for p in PS:
        for k in KS:
            theta = sp.pass_at_k(p, k)
            vi = sp.exact_indicator(p, k)[1]
            sharp_err = max(sharp_err, abs(vi - theta * (1.0 - theta)))
            if sp.exact_ipw(p, k, 0.85)[1] < theta * (1.0 - theta) - 1e-12:
                ipw_bound_ok = False
            pi_chen = 1.0 - (1.0 - p) ** H
            if sp.exact_chen(p, H, k)[1] \
                    < sp.variance_lower_bound(theta, pi_chen) - 1e-12:
                chen_bound_ok = False
    theta_rare = sp.pass_at_k(0.01, 8)
    rel_var_rare = sp.exact_indicator(0.01, 8)[1] / theta_rare ** 2
    out["c6_sharpness_err"] = sharp_err
    out["c6_ipw_above_indicator_bound"] = ipw_bound_ok
    out["c6_chen_above_general_bound"] = chen_bound_ok
    out["c6_rare_rel_var_p0.01_k8"] = rel_var_rare
    out["c6_rare_rel_var_bound"] = (1.0 - theta_rare) / theta_rare
    out["c6_pass"] = sharp_err <= 1e-12 and ipw_bound_ok and chen_bound_ok \
        and rel_var_rare >= out["c6_rare_rel_var_bound"] - 1e-12
    return out


def pool_leg(reps=200, seed=20270101, m_pool=200, shuffle_prior=False,
             tune_on_true=False):
    rng = random.Random(seed)
    ps = sp.pool_ps(m_pool, 2.0, 8.0)
    m = len(ps)
    mus = [0.7 * p + 0.3 * 0.2 for p in ps]
    if shuffle_prior:
        random.Random(seed + 1).shuffle(mus)
    true_curve = [sum(sp.pass_at_k(p, k) for p in ps) / m
                  for k in range(1, H + 1)]
    budget = int(7.5 * m)
    cap = 8

    # SeqPass alpha_i tuned on prior-expected attempts to match budget
    leverage = []
    for mu in mus:
        th = sp.pass_at_k(mu, 8)
        leverage.append(th * (1.0 - th))

    def alphas(scale):
        return [min(0.95, max(0.05, 0.05 + scale * lev)) for lev in leverage]

    tune_ps = ps if tune_on_true else mus

    def prior_expected_attempts(scale):
        return sum(a * H + (1 - a) * sp.expected_fss_attempts(mu)
                   for a, mu in zip(alphas(scale), tune_ps))

    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if prior_expected_attempts(mid) < budget:
            lo = mid
        else:
            hi = mid
    scale = 0.5 * (lo + hi)
    alpha = alphas(scale)
    true_expected = sum(a * H + (1 - a) * sp.expected_fss_attempts(p)
                        for a, p in zip(alpha, ps))

    def seqpass_rep():
        curve = [0.0] * H
        attempts = 0
        for i, p in enumerate(ps):
            if rng.random() < alpha[i]:
                c = sum(1 for _ in range(H) if rng.random() < p)
                attempts += H
                for k in range(1, H + 1):
                    curve[k - 1] += sp.chen_estimator(H, c, k)
            else:
                t = None
                for attempt in range(1, H + 1):
                    attempts += 1
                    if rng.random() < p:
                        t = attempt
                        break
                for k in range(1, H + 1):
                    curve[k - 1] += sp.indicator_estimator(t, k)
        return [v / m for v in curve], attempts

    def baseline_rep():
        a0 = [10.0 * mu for mu in mus]
        b0 = [10.0 * (1.0 - mu) for mu in mus]
        n = [0] * m
        c = [0] * m

        def score(i):
            a, b = a0[i] + c[i], b0[i] + n[i] - c[i]
            phat = a / (a + b)
            var_p = a * b / ((a + b) ** 2 * (a + b + 1.0))
            deriv = 8.0 * (1.0 - phat) ** 7
            return deriv * deriv * var_p

        heap = [(-score(i), i) for i in range(m)]
        heapq.heapify(heap)
        spent = 0
        while spent < budget and heap:
            negs, i = heapq.heappop(heap)
            if n[i] >= cap:
                continue
            if -negs != score(i):
                heapq.heappush(heap, (-score(i), i))
                continue
            n[i] += 1
            spent += 1
            if rng.random() < ps[i]:
                c[i] += 1
            if n[i] < cap:
                heapq.heappush(heap, (-score(i), i))
        curve = [0.0] * H
        for i in range(m):
            a, b = a0[i] + c[i], b0[i] + n[i] - c[i]
            phat = a / (a + b)
            for k in range(1, H + 1):
                curve[k - 1] += sp.pass_at_k(phat, k)
        return [v / m for v in curve], spent

    seq_rmses, base_rmses = [], []
    seq_bias, base_bias = [], []
    seq_attempts, base_attempts = [], []
    for _ in range(reps):
        curve, att = seqpass_rep()
        seq_attempts.append(att)
        seq_rmses.append(math.sqrt(sum(
            (curve[k] - true_curve[k]) ** 2 for k in range(H)) / H))
        seq_bias.append(sum(curve[k] - true_curve[k]
                            for k in range(H)) / H)
        curve, att = baseline_rep()
        base_attempts.append(att)
        base_rmses.append(math.sqrt(sum(
            (curve[k] - true_curve[k]) ** 2 for k in range(H)) / H))
        base_bias.append(sum(curve[k] - true_curve[k]
                             for k in range(H)) / H)

    med_seq = statistics.median(seq_rmses)
    med_base = statistics.median(base_rmses)
    return {
        "pool_m": m,
        "pool_mean_p": sum(ps) / m,
        "reps": reps,
        "budget_attempts": budget,
        "baseline_cap": cap,
        "alpha_min": min(alpha),
        "alpha_max": max(alpha),
        "alpha_mean": sum(alpha) / m,
        "seqpass_expected_attempts_true": true_expected,
        "seqpass_mean_attempts": sum(seq_attempts) / reps,
        "baseline_mean_attempts": sum(base_attempts) / reps,
        "attempt_match_rel_err": abs(true_expected - budget) / budget,
        "seqpass_median_curve_rmse": med_seq,
        "baseline_median_curve_rmse": med_base,
        "median_rmse_reduction": 1.0 - med_seq / med_base,
        "seqpass_mean_curve_bias": sum(seq_bias) / reps,
        "baseline_mean_curve_bias": sum(base_bias) / reps,
        "true_curve_k1_k8_k16": [true_curve[0], true_curve[7],
                                 true_curve[15]],
    }


def sweep(n_draws=20000, seed=777):
    rng = random.Random(seed)
    bad = 0
    for _ in range(n_draws):
        p = rng.random() * 0.9 + 0.001
        k = rng.randrange(1, H + 1)
        gamma = 0.3 + rng.random() * 0.7
        # randomized futility policy
        t = None
        for attempt in range(1, H + 1):
            if rng.random() < p:
                t = attempt
                break
            if attempt < H and rng.random() > gamma:
                break
        est_ipw = sp.ipw_estimator(t, k, [gamma] * H)
        c = sum(1 for _ in range(H) if rng.random() < p)
        est_chen = sp.chen_estimator(H, c, k)
        est_ind = sp.indicator_estimator(t, k)
        if not (est_ipw >= 0.0 and 0.0 <= est_chen <= 1.0
                and est_ind in (0.0, 1.0)
                and math.isfinite(est_ipw + est_chen)):
            bad += 1
        if sp.endpoint_coverage_ok([gamma] * (H - 1)) != (gamma > 0):
            bad += 1
    return {"sweep_draws": n_draws, "sweep_violations": bad}


def main():
    results = {"paper": "2612.50708", "lane": "A", "horizon": H}
    results.update(exact_legs())
    pool = pool_leg()
    results["pool"] = pool
    results["c5_pass"] = pool["median_rmse_reduction"] >= 0.15 \
        and abs(pool["seqpass_mean_curve_bias"]) \
        < abs(pool["baseline_mean_curve_bias"]) \
        and pool["attempt_match_rel_err"] <= 0.02
    # Post-hoc exploratory leg (NOT a preregistered criterion): paper-like
    # regime -- larger pool, prior from the wrong pool (shuffled mu),
    # alpha scale tuned on true expected attempts for exact matching.
    exploratory = pool_leg(reps=100, seed=424242, m_pool=1000,
                           shuffle_prior=True, tune_on_true=True)
    exploratory["note"] = ("post-hoc exploratory; not a criterion; "
                           "shuffled prior, oracle alpha tuning")
    results["exploratory_posthoc"] = exploratory
    results.update(sweep())
    values = sp.parity_cases()
    results["parity_cases"] = len(values) // 4
    results["parity_digest_fnv1a"] = format(sp.fnv1a_digest(values), "016x")
    results["criteria_pass"] = {
        c: bool(results[c + "_pass"])
        for c in ["c1", "c2", "c3", "c4", "c5", "c6"]
    }
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
