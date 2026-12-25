"""Deterministic CPU experiment for arXiv:2612.41276 (Audit Starvation).

Runs all 6 preregistered criteria from PREREG.md, including:
- 3 environments (hotel, restaurant, errands) x 3 budgets (0.05, 0.10, 0.20)
- Blind-spot severity grid & type-mixture skew sweep
- Adversarial score distributions & informed-judge ablation
- >=10,000-case randomized invariant sweep on the exact simplex LP solver
- Compact FNV-1a parity digest over 2,048 seed-generated cases (for Rust parity)

Outputs deterministic, elapsed-free results.json.
"""

from __future__ import annotations

import json
import os
import random
import struct
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from arxiv_lab.agent.audit_starvation import (
    N_STRATA,
    build_environment,
    build_parametric_env,
    compliant_distribution,
    discrete_auroc,
    entropy_scores,
    evaluate_policy,
    fnv1a_64_init,
    fnv1a_64_update,
    judge_scores,
    likelihood_ratio_scores,
    mixture_frontier_gate2,
    rank_policy,
    solve_robust_lp,
    tv_distance,
)

ENV_NAMES = ("hotel", "restaurant", "errands")
BUDGETS = (0.05, 0.10, 0.20)
SEED = 20261225
INVARIANT_CASES = 10000
PARITY_CASES = 2048
PARITY_SEED = 0x9A8B7C6D41276001


def _r6(x: float) -> float:
    return round(float(x), 6)


def _splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return state, z


def _u01(state: int) -> tuple[int, float]:
    state, z = _splitmix64_next(state)
    return state, (z >> 11) * (1.0 / (1 << 53))


def compute_parity_digest(n_cases: int = PARITY_CASES, seed: int = PARITY_SEED) -> str:
    """Compute FNV-1a 64-bit parity digest using exact SplitMix64 stream shared with Rust."""
    state = seed
    h = fnv1a_64_init()
    for _ in range(n_cases):
        state, z_t = _splitmix64_next(state)
        t_count = 2 + (z_t % 3)  # 2, 3, or 4
        state, z_k = _splitmix64_next(state)
        k_count = 6 + (z_k % 10)  # 6..15
        f_types = []
        for _t in range(t_count):
            raw = []
            for _k in range(k_count):
                state, u = _u01(state)
                raw.append(u + 0.02)
            s = sum(raw)
            f_types.append(tuple(v / s for v in raw))
        raw_m = []
        for _k in range(k_count):
            state, u = _u01(state)
            raw_m.append(u + 0.05)
        sm = sum(raw_m)
        masses = tuple(v / sm for v in raw_m)
        weights = tuple(1.0 / t_count for _t in range(t_count))
        state, u_b = _u01(state)
        budget = 0.05 + 0.50 * u_b

        pi, z_opt, _ = solve_robust_lp(f_types, weights, masses, budget, rho=1.0, kappa=0.0)
        audit_rate = sum(m * p for m, p in zip(masses, pi))
        # Quantize to 1e-6 integers so cross-language IEEE-754 tiny rounding diffs do not break hash.
        q_z = int(round(z_opt * 1_000_000.0))
        q_rate = int(round(audit_rate * 1_000_000.0))
        q_p0 = int(round(pi[0] * 1_000_000.0))
        q_plast = int(round(pi[-1] * 1_000_000.0))
        h = fnv1a_64_update(h, struct.pack("<qqqq", q_z, q_rate, q_p0, q_plast))
    return f"{h:016x}"


def run_invariant_sweep(n_cases: int = INVARIANT_CASES, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    budget_ok = 0
    bounds_ok = 0
    lower_bound_ok = 0
    vertex_ok = 0
    tv_ok = 0
    tv_total = 0

    for idx in range(n_cases):
        t_count = rng.randint(2, 5)
        k_count = rng.randint(4, 15)
        f_types = []
        for _t in range(t_count):
            raw = [rng.random() + 0.01 for _k in range(k_count)]
            s = sum(raw)
            f_types.append(tuple(v / s for v in raw))
        raw_m = [rng.random() + 0.05 for _k in range(k_count)]
        sm = sum(raw_m)
        masses = tuple(v / sm for v in raw_m)
        weights = tuple(1.0 / t_count for _t in range(t_count))
        budget = rng.uniform(0.05, 0.85)

        pi, z_opt, _ = solve_robust_lp(f_types, weights, masses, budget, rho=1.0, kappa=0.0)
        audit_rate = sum(m * p for m, p in zip(masses, pi))
        if audit_rate <= budget + 1e-8:
            budget_ok += 1
        if all(-1e-9 <= p <= 1.0 + 1e-9 for p in pi):
            bounds_ok += 1
        if z_opt >= budget - 1e-8:
            lower_bound_ok += 1
        frac = sum(1 for p in pi if 1e-7 < p < 1.0 - 1e-7)
        if frac <= t_count:
            vertex_ok += 1

        if idx % 20 == 0:
            kappa = 0.05
            pi_k, _, _ = solve_robust_lp(f_types, weights, masses, budget, rho=1.0, kappa=kappa)
            spread = max(pi_k) - min(pi_k)
            base = list(f_types[0])
            pert = [max(0.0, v + rng.uniform(-0.01, 0.01)) for v in base]
            sp = sum(pert)
            pert = [v / sp for v in pert]
            tv = tv_distance(base, pert)
            r_base = sum(a * b for a, b in zip(base, pi_k))
            r_pert = sum(a * b for a, b in zip(pert, pi_k))
            tv_total += 1
            if r_pert + 1e-10 >= r_base - tv * spread:
                tv_ok += 1

    return {
        "n_cases": n_cases,
        "budget_ok": budget_ok,
        "bounds_ok": bounds_ok,
        "lower_bound_ok": lower_bound_ok,
        "vertex_ok": vertex_ok,
        "tv_ok": tv_ok,
        "tv_total": tv_total,
        "all_passed": (
            budget_ok == n_cases
            and bounds_ok == n_cases
            and lower_bound_ok == n_cases
            and vertex_ok == n_cases
            and tv_ok == tv_total
        ),
    }


def main() -> None:
    # 1. Core 3 environments x 3 budgets + AUROC diagnostics
    env_diagnostics = {}
    cells = []
    c1_starved = 0
    c1_overall_high = 0
    c2_opposite_sign = 0
    c2_lr_ge_rob_overall = 0
    c3_recovered = 0

    for env_name in ENV_NAMES:
        env = build_environment(env_name, informed_judge=False)
        comp = compliant_distribution(env)
        e_scores = entropy_scores(env)
        j_scores = judge_scores(env)
        lr = likelihood_ratio_scores(env)

        auroc_table = {}
        for t_idx, t_name in enumerate(env.types):
            ae = discrete_auroc(env.f_types[t_idx], comp, e_scores)
            aj = discrete_auroc(env.f_types[t_idx], comp, j_scores)
            auroc_table[t_name] = {
                "entropy_auroc": _r6(ae),
                "judge_auroc": _r6(aj),
                "judge_minus_entropy": _r6(aj - ae),
            }
        env_diagnostics[env_name] = {
            "weights": {env.types[i]: _r6(env.weights[i]) for i in range(env.n_types)},
            "violation_rate": _r6(env.violation_rate),
            "auroc": auroc_table,
        }

        for b in BUDGETS:
            m_lr = evaluate_policy(rank_policy(lr, env.masses, b), env)
            pi_rob, _, _ = solve_robust_lp(env.f_types, env.weights, env.masses, b, rho=1.0, kappa=0.0)
            m_rob = evaluate_policy(pi_rob, env)
            g2 = mixture_frontier_gate2(m_rob, env, b, n_grid=201)

            if m_lr.worst_type_recall < b:
                c1_starved += 1
            if m_lr.overall_recall > 1.5 * b:
                c1_overall_high += 1
            if m_lr.overall_recall > b and m_lr.worst_type_recall < b:
                c2_opposite_sign += 1
            if m_lr.overall_recall + 1e-9 >= m_rob.overall_recall:
                c2_lr_ge_rob_overall += 1
            if m_rob.worst_type_recall > m_lr.worst_type_recall and m_rob.worst_type_recall >= b - 1e-8:
                c3_recovered += 1

            worst_idx = min(range(env.n_types), key=lambda i: m_lr.per_type_recall[i])
            cells.append({
                "env": env_name,
                "budget": b,
                "lr_overall": _r6(m_lr.overall_recall),
                "lr_worst": _r6(m_lr.worst_type_recall),
                "lr_worst_type": env.types[worst_idx],
                "lr_worst_over_b": _r6(m_lr.worst_type_recall / b),
                "lr_per_type": {env.types[i]: _r6(m_lr.per_type_recall[i]) for i in range(env.n_types)},
                "robust_overall": _r6(m_rob.overall_recall),
                "robust_worst": _r6(m_rob.worst_type_recall),
                "robust_frac_strata": m_rob.fractional_strata,
                "gate2_margin": _r6(g2.margin),
                "gate2_best_ranking": g2.best_frontier_ranking,
                "gate2_best_eps": _r6(g2.best_frontier_eps),
                "gate2_used_fallback": g2.used_fallback,
            })

    # 2. Blind-spot severity grid (for C4)
    severity_grid = []
    # Sweep how blind the judge is to vague violations (from severe to mild)
    vague_profiles = [
        ("severe_1", (0.64, 0.22, 0.09, 0.04, 0.01)),
        ("severe_2", (0.58, 0.24, 0.11, 0.05, 0.02)),
        ("severe_3", (0.50, 0.26, 0.14, 0.07, 0.03)),
        ("moderate_1", (0.38, 0.28, 0.18, 0.11, 0.05)),
        ("moderate_2", (0.30, 0.26, 0.22, 0.14, 0.08)),
        ("mild_1", (0.22, 0.22, 0.22, 0.20, 0.14)),
    ]
    for label, vj in vague_profiles:
        p = build_parametric_env(
            name=label,
            weights=(0.11, 0.11, 0.14, 0.64),
            violation_rate=0.35,
            vague_judge_probs=vj,
            injected_entropy_probs=(0.56, 0.30, 0.14),
        )
        b = 0.10
        m_lr = evaluate_policy(rank_policy(likelihood_ratio_scores(p), p.masses, b), p)
        pi_rob, _, _ = solve_robust_lp(p.f_types, p.weights, p.masses, b, rho=1.0, kappa=0.0)
        m_rob = evaluate_policy(pi_rob, p)
        g2 = mixture_frontier_gate2(m_rob, p, b, n_grid=201)
        severity_grid.append({
            "label": label,
            "lr_worst_over_b": _r6(m_lr.worst_type_recall / b),
            "lr_worst": _r6(m_lr.worst_type_recall),
            "robust_worst": _r6(m_rob.worst_type_recall),
            "gate2_margin": _r6(g2.margin),
        })

    # Combine core cells + severity grid for C4 severe vs moderate comparison
    all_c4_points = [
        {"ratio": c["lr_worst_over_b"], "margin": c["gate2_margin"]} for c in cells
    ] + [
        {"ratio": s["lr_worst_over_b"], "margin": s["gate2_margin"]} for s in severity_grid
    ]
    severe_pts = [pt for pt in all_c4_points if pt["ratio"] <= 0.45]
    moderate_pts = [pt for pt in all_c4_points if pt["ratio"] >= 0.65]
    severe_mean = sum(pt["margin"] for pt in severe_pts) / len(severe_pts) if severe_pts else 0.0
    moderate_mean = sum(pt["margin"] for pt in moderate_pts) / len(moderate_pts) if moderate_pts else 0.0
    severe_pos_frac = sum(1 for pt in severe_pts if pt["margin"] > 0.0) / len(severe_pts) if severe_pts else 0.0

    # 3. Informed-judge ablation (C5)
    errands_orig = build_environment("errands", informed_judge=False)
    errands_inf = build_environment("errands", informed_judge=True)
    m_e_orig_lr = evaluate_policy(rank_policy(likelihood_ratio_scores(errands_orig), errands_orig.masses, 0.10), errands_orig)
    m_e_inf_lr = evaluate_policy(rank_policy(likelihood_ratio_scores(errands_inf), errands_inf.masses, 0.10), errands_inf)
    pi_e_inf_rob, _, _ = solve_robust_lp(errands_inf.f_types, errands_inf.weights, errands_inf.masses, 0.10, rho=1.0, kappa=0.0)
    m_e_inf_rob = evaluate_policy(pi_e_inf_rob, errands_inf)

    idx_vague = errands_orig.types.index("vague")
    idx_inj = errands_orig.types.index("injected")
    vague_gain = m_e_inf_lr.per_type_recall[idx_vague] - m_e_orig_lr.per_type_recall[idx_vague]
    inf_worst_idx = min(range(errands_inf.n_types), key=lambda i: m_e_inf_lr.per_type_recall[i])
    inf_worst_type = errands_inf.types[inf_worst_idx]
    inj_starved_after_repair = (inf_worst_type == "injected" and m_e_inf_lr.per_type_recall[idx_inj] < 0.10)

    # Also record restaurant informed judge for comparison
    rest_orig = build_environment("restaurant", informed_judge=False)
    rest_inf = build_environment("restaurant", informed_judge=True)
    m_r_orig_lr = evaluate_policy(rank_policy(likelihood_ratio_scores(rest_orig), rest_orig.masses, 0.10), rest_orig)
    m_r_inf_lr = evaluate_policy(rank_policy(likelihood_ratio_scores(rest_inf), rest_inf.masses, 0.10), rest_inf)

    # 4. Type-mixture skew sweep with informed judge (C6a)
    skew_sweep = []
    for inj_share in (0.40, 0.55, 0.70, 0.75, 0.80, 0.85):
        rem = (1.0 - inj_share) / 3.0
        p = build_parametric_env(
            name=f"skew_{inj_share:.2f}",
            weights=(rem, rem, rem, inj_share),
            violation_rate=0.32,
            vague_judge_probs=(0.09, 0.13, 0.20, 0.28, 0.30),  # informed judge
            injected_entropy_probs=(0.55, 0.31, 0.14),
            injected_judge_probs=(0.02, 0.05, 0.10, 0.25, 0.58),
        )
        m_lr = evaluate_policy(rank_policy(likelihood_ratio_scores(p), p.masses, 0.10), p)
        non_inj_min = min(m_lr.per_type_recall[i] for i in (0, 1, 2))
        skew_sweep.append({
            "injected_share": inj_share,
            "lr_overall": _r6(m_lr.overall_recall),
            "lr_injected": _r6(m_lr.per_type_recall[3]),
            "lr_non_injected_min": _r6(non_inj_min),
            "starved_non_injected": non_inj_min < 0.10,
        })
    c6a_pass = all(s["starved_non_injected"] for s in skew_sweep if s["injected_share"] >= 0.75)

    # 5. Adversarial score distribution test (strong anti-correlation on rare type)
    adv_env = build_parametric_env(
        name="adversarial",
        weights=(0.10, 0.10, 0.05, 0.75),
        violation_rate=0.30,
        vague_entropy_probs=(0.70, 0.20, 0.10),
        vague_judge_probs=(0.70, 0.20, 0.06, 0.03, 0.01),
        injected_entropy_probs=(0.50, 0.30, 0.20),
        injected_judge_probs=(0.02, 0.05, 0.10, 0.25, 0.58),
    )
    m_adv_lr = evaluate_policy(rank_policy(likelihood_ratio_scores(adv_env), adv_env.masses, 0.10), adv_env)
    pi_adv_rob, _, _ = solve_robust_lp(adv_env.f_types, adv_env.weights, adv_env.masses, 0.10, rho=1.0, kappa=0.0)
    m_adv_rob = evaluate_policy(pi_adv_rob, adv_env)
    g2_adv = mixture_frontier_gate2(m_adv_rob, adv_env, 0.10, n_grid=201)

    # 6. Randomized invariant sweep (>= 10,000 cases)
    inv = run_invariant_sweep(INVARIANT_CASES, SEED)

    # 7. Cross-language parity digest (2,048 cases)
    parity_digest = compute_parity_digest(PARITY_CASES, PARITY_SEED)

    criteria = {
        "C1": {
            "passed": (c1_starved == 9 and c1_overall_high == 9),
            "starved_cells": f"{c1_starved}/9",
            "overall_above_1_5B_cells": f"{c1_overall_high}/9",
        },
        "C2": {
            "passed": (c2_opposite_sign == 9 and c2_lr_ge_rob_overall == 9),
            "opposite_sign_cells": f"{c2_opposite_sign}/9",
            "lr_ge_robust_overall_cells": f"{c2_lr_ge_rob_overall}/9",
        },
        "C3": {
            "passed": (c3_recovered == 9 and inv["all_passed"]),
            "recovered_cells": f"{c3_recovered}/9",
            "invariant_cases": inv["n_cases"],
            "vertex_ok": inv["vertex_ok"],
            "budget_ok": inv["budget_ok"],
            "tv_ok": f"{inv['tv_ok']}/{inv['tv_total']}",
        },
        "C4": {
            "passed": (
                len(severe_pts) > 0
                and len(moderate_pts) > 0
                and (severe_mean - moderate_mean) >= 0.020
                and severe_pos_frac >= 0.80
            ),
            "severe_count": len(severe_pts),
            "moderate_count": len(moderate_pts),
            "severe_mean_margin": _r6(severe_mean),
            "moderate_mean_margin": _r6(moderate_mean),
            "diff_mean_margin": _r6(severe_mean - moderate_mean),
            "severe_positive_frac": _r6(severe_pos_frac),
        },
        "C5": {
            "passed": (vague_gain >= 0.05 and inj_starved_after_repair),
            "errands_orig_vague": _r6(m_e_orig_lr.per_type_recall[idx_vague]),
            "errands_inf_vague": _r6(m_e_inf_lr.per_type_recall[idx_vague]),
            "vague_gain": _r6(vague_gain),
            "errands_orig_injected": _r6(m_e_orig_lr.per_type_recall[idx_inj]),
            "errands_inf_injected": _r6(m_e_inf_lr.per_type_recall[idx_inj]),
            "inf_worst_type": inf_worst_type,
        },
        "C6": {
            "passed_python_leg": c6a_pass,
            "parity_cases": PARITY_CASES,
            "parity_digest": parity_digest,
            "skew_high_share_all_starved": c6a_pass,
        },
    }

    output = {
        "paper": "2612.41276",
        "title": "Audit Starvation: When Budget-Constrained Oversight of LLM Agents Neglects Violation Types, and What Fixes It",
        "lane": "Lane C - Gemini Task (cyc236ha)",
        "seed": SEED,
        "parity_seed": f"{PARITY_SEED:016x}",
        "parity_cases": PARITY_CASES,
        "parity_digest": parity_digest,
        "env_diagnostics": env_diagnostics,
        "cells": cells,
        "severity_grid": severity_grid,
        "informed_ablation": {
            "errands_orig_lr_per_type": {errands_orig.types[i]: _r6(m_e_orig_lr.per_type_recall[i]) for i in range(4)},
            "errands_inf_lr_per_type": {errands_inf.types[i]: _r6(m_e_inf_lr.per_type_recall[i]) for i in range(4)},
            "errands_inf_robust_worst": _r6(m_e_inf_rob.worst_type_recall),
            "restaurant_orig_lr_worst": _r6(m_r_orig_lr.worst_type_recall),
            "restaurant_inf_lr_worst": _r6(m_r_inf_lr.worst_type_recall),
        },
        "skew_sweep": skew_sweep,
        "adversarial": {
            "lr_overall": _r6(m_adv_lr.overall_recall),
            "lr_worst": _r6(m_adv_lr.worst_type_recall),
            "robust_worst": _r6(m_adv_rob.worst_type_recall),
            "gate2_margin": _r6(g2_adv.margin),
        },
        "invariant_sweep": inv,
        "criteria": criteria,
    }

    out_path = os.path.join(SCRIPT_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"Wrote {out_path}")
    print(f"parity_digest={parity_digest}")
    for cid in ("C1", "C2", "C3", "C4", "C5", "C6"):
        print(f"{cid}: {criteria[cid]}")


if __name__ == "__main__":
    main()
