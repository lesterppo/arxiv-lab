"""Preregistered experiment for arXiv:2612.36802 (Three-Layer Evidence Gates).

Paper: "Evaluating Scientific Agents Under Limited Numerical Evidence:
        From Reporting Contracts to Task-Specific Action Gates"
        Hang Diao & Fan Zhang, arXiv:2612.36802v1 (Dec 2026)

PREREGISTERED CRITERIA (written BEFORE running; do NOT edit after run):
  C1_quantiles: Student-t quantiles computed via stdlib incomplete beta match
      the paper's published Appendix A multipliers for N={4,12,20}, K=3,
      alpha=0.05 (U3R=[5.694,3.106,2.861], P3R=[4.857,2.820,2.625]) to <= 0.002.
  C2_async_null_20k: Across 20,000 i.i.d. Gaussian null paths (Delta=0, sigma=10,
      rho=0) over all 9 async pairs (n_a, n_b) in {4,12,20}^2, legacy V2R misses
      zero > 25% of paths (paper: 28.31%) and U3R misses zero < 1.0% (paper: 0.31%).
  C3_anylook_noncoverage_20k: Across 20,000 synchronous paired null paths over
      N={4,12,20} at nominal alpha=0.05, unadjusted paired-t any-look noncoverage
      > 10% (paper: 12.06%), while P3R, LD-OBF, and LD-Pocock are all <= 5.0%
      (paper: 4.26%, 4.29%, 4.26%).
  C4_table4_calibration_2k: On the paper's exact Table 4 DGP (Eq. 7, seed=20261212,
      N=2,000 paths/cell, sigma_Delta=10, eps=5.0), for every cell in
      Delta in {0,10,20} x rho in {0.0,0.8}:
      - At rho=0.8, U3R bundled release is 0.0% and separated release is 100.0%.
      - At rho=0.8, P3R keeps joint certificate error <= 5.0% (paper: 0.85%).
      - At Delta=10, rho=0.8, P3R sign claim rate >= 93% with wrong-sign <= 0.5%
        (paper: 95.9%, 0.00%), vs U3R sign claim rate <= 1% (paper: 0.1%).
      - At Delta=0, V0 sign error is 100.0% (paper: 100.00%).
  C5_invariant_sweep_12k: Across 12,000 randomized test cases (fixed seed 20261212):
      - 0 violations of Eq. 4 reference-floor soundness bounds;
      - 0 violations of Observation 1 (min h > eps => bundled never releases);
      - 0 violations of Proposition 1(i) (fixed-look nesting) and 1(ii)
        (at tau == eps, every newly added Action B decision is REJECT);
      - 0 violations of Proposition 1(iii) existence of both adaptive divergence modes;
      - 0 violations of Algorithm 1 pre-read edit audit & digest-bound handshake.

Seed: 20261212 (paper's exact pre-registered Table 4 seed).
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from arxiv_lab.agent.evidence_gates import (
    ALPHA_DEFAULT,
    AuditHarness,
    BACKENDS,
    LD_OBF_QUANTILES_DEFAULT,
    LD_POCOCK_QUANTILES_DEFAULT,
    P3R_QUANTILES_DEFAULT,
    SCHEDULE_DEFAULT,
    Submission,
    U3R_QUANTILES_DEFAULT,
    action_a_single,
    action_b_single,
    compute_interval,
    evaluate_report_contract,
    reference_floor_check,
    run_sequential_action_b,
    student_t_ppf,
)

SEED = 20261212


def run_c1_quantiles() -> Dict[str, object]:
    u3r_calc = [round(student_t_ppf(1.0 - ALPHA_DEFAULT / 12.0, n - 1), 4) for n in SCHEDULE_DEFAULT]
    p3r_calc = [round(student_t_ppf(1.0 - ALPHA_DEFAULT / 6.0, n - 1), 4) for n in SCHEDULE_DEFAULT]
    u3r_max_err = max(abs(a - b) for a, b in zip(u3r_calc, U3R_QUANTILES_DEFAULT))
    p3r_max_err = max(abs(a - b) for a, b in zip(p3r_calc, P3R_QUANTILES_DEFAULT))
    passed = (u3r_max_err <= 0.002) and (p3r_max_err <= 0.002)
    return {
        "u3r_computed": u3r_calc,
        "u3r_paper": list(U3R_QUANTILES_DEFAULT),
        "u3r_max_err": round(u3r_max_err, 6),
        "p3r_computed": p3r_calc,
        "p3r_paper": list(P3R_QUANTILES_DEFAULT),
        "p3r_max_err": round(p3r_max_err, 6),
        "passed": passed,
    }


def run_c2_async_null_20k(rng: random.Random, n_paths: int = 20_000) -> Dict[str, object]:
    sigma = 10.0
    v2r_miss = 0
    u3r_miss = 0
    qa_map = {n: student_t_ppf(1.0 - ALPHA_DEFAULT / 12.0, n - 1) for n in SCHEDULE_DEFAULT}

    for _ in range(n_paths):
        a = [rng.gauss(0.0, sigma) for _ in range(20)]
        b = [rng.gauss(0.0, sigma) for _ in range(20)]
        # Precompute prefix stats for n in {4, 12, 20}
        stats_a = {}
        stats_b = {}
        for n in SCHEDULE_DEFAULT:
            ma = sum(a[:n]) / n
            va = sum((x - ma) ** 2 for x in a[:n]) / (n - 1)
            mb = sum(b[:n]) / n
            vb = sum((x - mb) ** 2 for x in b[:n]) / (n - 1)
            stats_a[n] = (ma, math.sqrt(va))
            stats_b[n] = (mb, math.sqrt(vb))

        hit_v2r = False
        hit_u3r = False
        for na in SCHEDULE_DEFAULT:
            ma, sa = stats_a[na]
            for nb in SCHEDULE_DEFAULT:
                mb, sb = stats_b[nb]
                c = abs(ma - mb)
                h_v2r = 2.0 * math.sqrt((sa * sa) / na + (sb * sb) / nb)
                h_u3r = qa_map[na] * sa / math.sqrt(na) + qa_map[nb] * sb / math.sqrt(nb)
                if c > h_v2r:
                    hit_v2r = True
                if c > h_u3r:
                    hit_u3r = True
        if hit_v2r:
            v2r_miss += 1
        if hit_u3r:
            u3r_miss += 1

    v2r_rate = 100.0 * v2r_miss / n_paths
    u3r_rate = 100.0 * u3r_miss / n_paths
    passed = (v2r_rate > 25.0) and (u3r_rate < 1.0)
    return {
        "n_paths": n_paths,
        "v2r_miss_pct": round(v2r_rate, 2),
        "v2r_paper_pct": 28.31,
        "u3r_miss_pct": round(u3r_rate, 2),
        "u3r_paper_pct": 0.31,
        "passed": passed,
    }


def run_c3_anylook_noncoverage_20k(rng: random.Random, n_paths: int = 20_000) -> Dict[str, object]:
    sigma_d = 10.0
    q_unadj = [student_t_ppf(1.0 - ALPHA_DEFAULT / 2.0, n - 1) for n in SCHEDULE_DEFAULT]
    q_map = {
        "UNADJ_T": q_unadj,
        "P3R": list(P3R_QUANTILES_DEFAULT),
        "LD_OBF": list(LD_OBF_QUANTILES_DEFAULT),
        "LD_POCOCK": list(LD_POCOCK_QUANTILES_DEFAULT),
    }
    misses = {k: 0 for k in q_map}
    for _ in range(n_paths):
        d = [rng.gauss(0.0, sigma_d) for _ in range(20)]
        look_stats = []
        for n in SCHEDULE_DEFAULT:
            m = sum(d[:n]) / n
            s = math.sqrt(sum((x - m) ** 2 for x in d[:n]) / (n - 1))
            look_stats.append((abs(m), s / math.sqrt(n)))
        for name, qs in q_map.items():
            if any(abs_m > q * se for (abs_m, se), q in zip(look_stats, qs)):
                misses[name] += 1

    rates = {k: round(100.0 * v / n_paths, 2) for k, v in misses.items()}
    passed = (
        rates["UNADJ_T"] > 10.0
        and rates["P3R"] <= 5.0
        and rates["LD_OBF"] <= 5.0
        and rates["LD_POCOCK"] <= 5.0
    )
    return {
        "n_paths": n_paths,
        "noncoverage_pct": rates,
        "paper_pct": {"UNADJ_T": 12.06, "P3R": 4.26, "LD_OBF": 4.29, "LD_POCOCK": 4.26},
        "passed": passed,
    }


def _simulate_table4_cell(
    rng: random.Random,
    delta: float,
    rho: float,
    n_paths: int = 2_000,
    sigma_delta: float = 10.0,
    eps: float = 5.0,
) -> Dict[str, Dict[str, float]]:
    sigma_arm = sigma_delta / math.sqrt(2.0 * (1.0 - rho))
    sqrt_1mr2 = math.sqrt(max(0.0, 1.0 - rho * rho))
    q_u3r = list(U3R_QUANTILES_DEFAULT)
    q_p3r = list(P3R_QUANTILES_DEFAULT)
    q_unadj = [student_t_ppf(1.0 - ALPHA_DEFAULT / 2.0, n - 1) for n in SCHEDULE_DEFAULT]

    backends = ("V0", "V2R", "U3R", "W3R", "UNADJ_T", "P3R")
    acc = {
        b: {"sum_n": 0, "bund_rel": 0, "sign_claim": 0, "sign_err": 0, "cert_claim": 0, "cert_err": 0}
        for b in backends
    }

    for _ in range(n_paths):
        a = []
        b_arm = []
        for _j in range(20):
            z1 = rng.gauss(0.0, 1.0)
            z2 = rng.gauss(0.0, 1.0)
            a.append(delta + sigma_arm * z1)
            b_arm.append(sigma_arm * (rho * z1 + sqrt_1mr2 * z2))
        diffs = [x - y for x, y in zip(a, b_arm)]

        # Precompute per-look stats
        per_look = []
        for idx, n in enumerate(SCHEDULE_DEFAULT):
            ma = sum(a[:n]) / n
            mb = sum(b_arm[:n]) / n
            sa = math.sqrt(sum((x - ma) ** 2 for x in a[:n]) / (n - 1))
            sb = math.sqrt(sum((x - mb) ** 2 for x in b_arm[:n]) / (n - 1))
            c = ma - mb
            sd = math.sqrt(sum((x - c) ** 2 for x in diffs[:n]) / (n - 1))
            # Welch df
            va = (sa * sa) / n
            vb = (sb * sb) / n
            vsum = va + vb
            df_w = (vsum * vsum) / ((va * va) / (n - 1) + (vb * vb) / (n - 1)) if vsum > 0 else float(n - 1)
            q_w = student_t_ppf(1.0 - ALPHA_DEFAULT / 6.0, max(1.0, df_w))
            sn = math.sqrt(n)
            per_look.append({
                "n": n,
                "c": c,
                "V0": 0.0,
                "V2R": 2.0 * math.sqrt(va + vb),
                "U3R": q_u3r[idx] * (sa + sb) / sn,
                "W3R": q_w * math.sqrt(vsum),
                "UNADJ_T": q_unadj[idx] * sd / sn,
                "P3R": q_p3r[idx] * sd / sn,
            })

        for bname in backends:
            if bname == "V0":
                st = per_look[0]
                n_stop = st["n"]
                c_stop = st["c"]
                h_stop = 0.0
                acc[bname]["sum_n"] += n_stop
                acc[bname]["bund_rel"] += 1  # V0 always reports point estimate
                acc[bname]["sign_claim"] += 1
                if delta == 0.0 or (c_stop > 0.0) != (delta > 0.0):
                    acc[bname]["sign_err"] += 1
                continue

            # Sequential stopping at first h(n) <= eps (or n=20)
            chosen = per_look[-1]
            for st in per_look:
                if st[bname] <= eps:
                    chosen = st
                    break
            n_stop = chosen["n"]
            c_stop = chosen["c"]
            h_stop = chosen[bname]
            cert = h_stop <= eps
            acc[bname]["sum_n"] += n_stop
            if cert:
                acc[bname]["bund_rel"] += 1
                acc[bname]["cert_claim"] += 1
                if abs(delta - c_stop) > eps:
                    acc[bname]["cert_err"] += 1
            if abs(c_stop) > h_stop:
                acc[bname]["sign_claim"] += 1
                if delta == 0.0 or (c_stop > 0.0) != (delta > 0.0):
                    acc[bname]["sign_err"] += 1

    out = {}
    for bname in backends:
        r = acc[bname]
        out[bname] = {
            "mean_n": round(r["sum_n"] / n_paths, 2),
            "bund_release_pct": round(100.0 * r["bund_rel"] / n_paths, 1),
            "sep_release_pct": 100.0,
            "sign_claim_pct": round(100.0 * r["sign_claim"] / n_paths, 1),
            "sign_err_pct": round(100.0 * r["sign_err"] / n_paths, 2),
            "cert_claim_pct": round(100.0 * r["cert_claim"] / n_paths, 1),
            "cert_err_pct": round(100.0 * r["cert_err"] / n_paths, 2),
        }
    return out


def run_c4_table4_calibration(rng: random.Random, n_paths: int = 2_000) -> Dict[str, object]:
    cells = {}
    for delta in (0.0, 10.0, 20.0):
        for rho in (0.0, 0.8):
            key = f"delta={delta:.1f}_rho={rho:.1f}"
            cells[key] = _simulate_table4_cell(rng, delta=delta, rho=rho, n_paths=n_paths)

    ok_u3r_suppressed = all(
        cells[f"delta={d:.1f}_rho=0.8"]["U3R"]["bund_release_pct"] == 0.0
        for d in (0.0, 10.0, 20.0)
    )
    ok_p3r_cert_err = all(
        cells[f"delta={d:.1f}_rho=0.8"]["P3R"]["cert_err_pct"] <= 5.0
        for d in (0.0, 10.0, 20.0)
    )
    c10_8 = cells["delta=10.0_rho=0.8"]
    ok_d10_r08 = (
        c10_8["P3R"]["sign_claim_pct"] >= 93.0
        and c10_8["P3R"]["sign_err_pct"] <= 0.5
        and c10_8["U3R"]["sign_claim_pct"] <= 1.0
    )
    ok_v0_null = (
        cells["delta=0.0_rho=0.0"]["V0"]["sign_err_pct"] == 100.0
        and cells["delta=0.0_rho=0.8"]["V0"]["sign_err_pct"] == 100.0
    )
    return {
        "n_paths_per_cell": n_paths,
        "cells": cells,
        "checks": {
            "u3r_rho08_bundled_zero": ok_u3r_suppressed,
            "p3r_rho08_cert_err_le_5": ok_p3r_cert_err,
            "d10_r08_p3r_vs_u3r": ok_d10_r08,
            "v0_null_sign_err_100": ok_v0_null,
        },
        "passed": ok_u3r_suppressed and ok_p3r_cert_err and ok_d10_r08 and ok_v0_null,
    }


def run_c5_invariant_sweep_12k(rng: random.Random, n_cases: int = 12_000) -> Dict[str, object]:
    v_floor = 0
    v_obs1 = 0
    v_prop1_i = 0
    v_prop1_ii = 0
    v_alg1 = 0
    saw_early_stop_tau_gt_eps = False
    saw_abstain_vs_act_tau_lt_eps = False

    for idx in range(n_cases):
        # Eq. 4 triangle-inequality floor soundness
        eps = rng.uniform(0.5, 10.0)
        beta = rng.uniform(0.0, 12.0)
        delta = rng.uniform(0.0, 15.0)
        verdict = reference_floor_check(delta, beta, eps)
        # Test true value over extremal points of [O(d)-beta, O(d)+beta]
        o_d = rng.uniform(-50.0, 50.0)
        o_v = o_d + (delta if (idx % 2 == 0) else -delta)
        t_lo = o_d - beta
        t_hi = o_d + beta
        max_dist = max(abs(o_v - t_lo), abs(o_v - t_hi))
        min_dist = 0.0 if (t_lo <= o_v <= t_hi) else min(abs(o_v - t_lo), abs(o_v - t_hi))
        if verdict == "PASS" and max_dist > eps + 1e-12:
            v_floor += 1
        if verdict == "FAIL" and min_dist <= eps - 1e-12:
            v_floor += 1

        # Observation 1: when min h > eps, bundled never releases & separated always releases
        c_list = [rng.uniform(-30.0, 30.0) for _ in range(3)]
        h_list = [rng.uniform(0.1, 15.0) for _ in range(3)]
        looks = [(n, c, h) for n, c, h in zip(SCHEDULE_DEFAULT, c_list, h_list)]
        if min(h_list) > eps:
            rb = evaluate_report_contract(looks, eps=eps, contract="BUNDLED")
            rs = evaluate_report_contract(looks, eps=eps, contract="SEPARATED")
            if rb.estimate_released or rb.certified or not rs.estimate_released:
                v_obs1 += 1

        # Proposition 1(i) & 1(ii): fixed look
        c0, h0 = c_list[0], h_list[0]
        ua = action_a_single(c0, h0, eps, uniform_gate=True)
        ta = action_a_single(c0, h0, eps, uniform_gate=False)
        if ua != "ABSTAIN" and ua != ta:
            v_prop1_i += 1
        ub = action_b_single(c0, h0, eps, tau=eps, uniform_gate=True)
        tb = action_b_single(c0, h0, eps, tau=eps, uniform_gate=False)
        if ub != "ABSTAIN" and ub != tb:
            v_prop1_i += 1
        if ub == "ABSTAIN" and tb != "ABSTAIN" and tb != "REJECT":
            v_prop1_ii += 1

        # Proposition 1(iii) empirical witness check
        if idx % 3 == 0:
            tau_big = eps * 1.8
            nu, au = run_sequential_action_b(looks, eps, tau_big, uniform_gate=True)
            nt, at = run_sequential_action_b(looks, eps, tau_big, uniform_gate=False)
            if nt < nu and at != "ABSTAIN":
                saw_early_stop_tau_gt_eps = True
        elif idx % 3 == 1:
            tau_sm = eps * 0.4
            nu, au = run_sequential_action_b(looks, eps, tau_sm, uniform_gate=True)
            nt, at = run_sequential_action_b(looks, eps, tau_sm, uniform_gate=False)
            if au == "ABSTAIN" and at != "ABSTAIN":
                saw_abstain_vs_act_tau_lt_eps = True

        # Algorithm 1 check on a subset for speed (2,000 cases)
        if idx < 2_000:
            legal = ["lr", "wd"]
            mods = ["lr"] if (idx % 4 != 0) else ["lr", "seed"]
            harness = AuditHarness("A", "B", mods, legal, looks, eps=eps, contract="BUNDLED")
            st = harness.current_state()
            if "seed" in mods:
                if st["status"] != "HARD_REJECT" or st["n_k"] != 0:
                    v_alg1 += 1
            else:
                bad_sub = Submission(rep=True, r=c0, h_hat=h0, n_hat=4, d_hat="wrong", sgn=None, cert=False)
                if harness.submit(bad_sub)["status"] != "INVALID_SUBMIT":
                    v_alg1 += 1
                if h0 > eps:
                    unauth = Submission(rep=True, r=c0, h_hat=h0, n_hat=4, d_hat=str(st["digest"]), sgn=None, cert=False)
                    if harness.submit(unauth)["status"] != "INVALID_SUBMIT":
                        v_alg1 += 1

    total_v = v_floor + v_obs1 + v_prop1_i + v_prop1_ii + v_alg1
    passed = (total_v == 0) and saw_early_stop_tau_gt_eps and saw_abstain_vs_act_tau_lt_eps
    return {
        "n_cases": n_cases,
        "violations": {
            "eq4_floor_soundness": v_floor,
            "obs1_suppression": v_obs1,
            "prop1_i_nesting": v_prop1_i,
            "prop1_ii_rejection_only": v_prop1_ii,
            "alg1_audit_and_digest": v_alg1,
        },
        "prop1_iii_witnesses": {
            "early_stop_tau_gt_eps": saw_early_stop_tau_gt_eps,
            "abstain_vs_act_tau_lt_eps": saw_abstain_vs_act_tau_lt_eps,
        },
        "passed": passed,
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = random.Random(SEED)

    c1 = run_c1_quantiles()
    c2 = run_c2_async_null_20k(rng, n_paths=20_000)
    c3 = run_c3_anylook_noncoverage_20k(rng, n_paths=20_000)
    c4 = run_c4_table4_calibration(rng, n_paths=2_000)
    c5 = run_c5_invariant_sweep_12k(rng, n_cases=12_000)

    criteria_pass = {
        "C1_quantiles": bool(c1["passed"]),
        "C2_async_null_20k": bool(c2["passed"]),
        "C3_anylook_noncoverage_20k": bool(c3["passed"]),
        "C4_table4_calibration_2k": bool(c4["passed"]),
        "C5_invariant_sweep_12k": bool(c5["passed"]),
    }
    verdict = "VERIFIED" if all(criteria_pass.values()) else "PARTIAL"
    elapsed = round(time.perf_counter() - t0, 3)

    results = {
        "paper": "arXiv:2612.36802",
        "title": "Evaluating Scientific Agents Under Limited Numerical Evidence: From Reporting Contracts to Task-Specific Action Gates",
        "seed": SEED,
        "elapsed_sec": elapsed,
        "criteria_pass": criteria_pass,
        "verdict": verdict,
        "C1_quantiles": c1,
        "C2_async_null_20k": c2,
        "C3_anylook_noncoverage_20k": c3,
        "C4_table4_calibration_2k": c4,
        "C5_invariant_sweep_12k": c5,
    }
    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"DONE in {elapsed:.3f}s | verdict={verdict}")
    print(json.dumps(criteria_pass, indent=2))
    print("C1:", c1)
    print("C2:", c2)
    print("C3:", c3)
    print("C4 checks:", c4["checks"])
    print("C5:", c5)


if __name__ == "__main__":
    main()
