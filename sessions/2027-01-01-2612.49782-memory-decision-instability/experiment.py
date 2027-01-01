"""Deterministic experiment runner for arXiv:2612.49782 (Lane C, 2027-01-01).

Evaluates preregistered criteria C1-C6 from PREREG.md and writes deterministic
results.json (zero timing/elapsed fields).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import memory_instability as mi


def _verify_paper_tables() -> Dict[str, object]:
    """Cross-check exact hypergeometric convolution against published paper tables."""
    # Table 4 (consumer substitution, tau=0.5)
    t4_obs, t4_exp, t4_enr, t4_p = mi.exact_category_convolution_pvalue_from_table(
        mi.PAPER_TABLE4_TAU05
    )
    # Within-category Caught-between (n=60, Sol=12, Astra=14, Shared=9)
    cb_p = mi.exact_hypergeometric_tail(60, 12, 14, 9)
    cb_exp = (12 * 14) / 60.0

    # Table C.3 (retriever substitution, matched 2-repeat)
    c3_obs, c3_exp, c3_enr, c3_p = mi.exact_category_convolution_pvalue_from_table(
        mi.PAPER_TABLE_C3_RETRIEVER
    )

    # McNemar check on paper Hit@3 (27 gained, 27 lost)
    mcnemar_paper = mi.mcnemar_chi2_cc(27, 27)

    # Compare against paper reported values
    checks = {
        "table4_tau05": {
            "obs": t4_obs,
            "paper_obs": 13,
            "expected": round(t4_exp, 6),
            "paper_expected": 3.347,
            "enrichment": round(t4_enr, 4),
            "paper_enrichment": 3.88,
            "exact_p": t4_p,
            "paper_p": 9.35e-9,
            "pass": (
                t4_obs == 13
                and abs(t4_exp - 3.347) <= 0.002
                and abs(t4_enr - 3.88) <= 0.02
                and abs(t4_p - 9.35e-9) / 9.35e-9 <= 0.05
            ),
        },
        "table4_caught_between_within": {
            "obs": 9,
            "expected": round(cb_exp, 6),
            "paper_expected": 2.800,
            "exact_p": cb_p,
            "paper_p": 2.25e-5,
            "pass": (
                abs(cb_exp - 2.800) <= 0.002
                and abs(cb_p - 2.25e-5) / 2.25e-5 <= 0.05
            ),
        },
        "table_c3_retriever": {
            "obs": c3_obs,
            "paper_obs": 11,
            "expected": round(c3_exp, 6),
            "paper_expected": 2.009,
            "enrichment": round(c3_enr, 4),
            "paper_enrichment": 5.48,
            "exact_p": c3_p,
            "paper_p": 1.01e-8,
            "pass": (
                c3_obs == 11
                and abs(c3_exp - 2.009) <= 0.002
                and abs(c3_enr - 5.48) <= 0.02
                and abs(c3_p - 1.01e-8) / 1.01e-8 <= 0.05
            ),
        },
        "mcnemar_hit3_27_27": {
            "computed_chi2": round(mcnemar_paper, 6),
            "paper_chi2": 0.02,
            "pass": abs(mcnemar_paper - 0.02) <= 0.005,
        },
    }
    checks["all_passed"] = all(v["pass"] for v in checks.values() if isinstance(v, dict))
    return checks


def run_experiment() -> Dict[str, object]:
    bench = mi.generate_primary_benchmark(seed=20270101, n_repeats=5, k=3)
    labels: List[int] = bench["labels"]  # type: ignore[assignment]
    ret_p: Dict[str, float] = bench["retrieval_primary"]  # type: ignore[assignment]
    ret_a: Dict[str, float] = bench["retrieval_alt"]  # type: ignore[assignment]
    sol_p: Dict[str, List[List[int]]] = bench["sol_primary"]  # type: ignore[assignment]
    astra_p: Dict[str, List[List[int]]] = bench["astra_primary"]  # type: ignore[assignment]
    sol_p_r2: Dict[str, List[List[int]]] = bench["sol_primary_r2"]  # type: ignore[assignment]
    sol_a_r2: Dict[str, List[List[int]]] = bench["sol_alt_r2"]  # type: ignore[assignment]

    # Primary FF-CC contrasts
    c_sol, s_sol, d_sol, di_sol = mi.dataset_delta(sol_p["FF"], sol_p["CC"])
    c_ast, s_ast, d_ast, di_ast = mi.dataset_delta(astra_p["FF"], astra_p["CC"])
    di_pool = [0.5 * (a + b) for a, b in zip(di_sol, di_ast)]
    d_pool = sum(di_pool) / len(di_pool)
    ci_sol_lo, ci_sol_hi = mi.bootstrap_ci(di_sol, n_resamples=2000, seed=1001)
    ci_pool_lo, ci_pool_hi = mi.bootstrap_ci(di_pool, n_resamples=2000, seed=1002)

    acc_sol_ff = mi.mean_repeat_accuracy(sol_p["FF"], labels)
    acc_sol_cc = mi.mean_repeat_accuracy(sol_p["CC"], labels)
    acc_sol_q = mi.mean_repeat_accuracy(sol_p["Q"], labels)
    acc_ast_ff = mi.mean_repeat_accuracy(astra_p["FF"], labels)
    acc_ast_cc = mi.mean_repeat_accuracy(astra_p["CC"], labels)
    acc_ast_q = mi.mean_repeat_accuracy(astra_p["Q"], labels)
    flips_sol = mi.majority_flip_counts(sol_p["FF"], sol_p["CC"], labels)
    flips_ast = mi.majority_flip_counts(astra_p["FF"], astra_p["CC"], labels)

    # Crossed contrasts (pooled across consumers)
    def _pooled_contrast(k1: str, k2: str) -> float:
        _, _, _, ds = mi.dataset_delta(sol_p[k1], sol_p[k2])
        _, _, _, da = mi.dataset_delta(astra_p[k1], astra_p[k2])
        return 100.0 * sum(0.5 * (x + y) for x, y in zip(ds, da)) / len(labels)

    crossed_pp = {
        "FF_CC": round(_pooled_contrast("FF", "CC"), 4),
        "FF_CF": round(_pooled_contrast("FF", "CF"), 4),
        "FC_CC": round(_pooled_contrast("FC", "CC"), 4),
        "FF_FC": round(_pooled_contrast("FF", "FC"), 4),
        "CF_CC": round(_pooled_contrast("CF", "CC"), 4),
        "FF_Q": round(_pooled_contrast("FF", "Q"), 4),
        "CC_Q": round(_pooled_contrast("CC", "Q"), 4),
    }

    # Consumer substitution vulnerability (R=5, tau=0.5, plus tau=0.3 and 0.7)
    vuln_sens: Dict[str, Dict[str, object]] = {}
    for tau in (0.3, 0.5, 0.7):
        va = mi.vulnerable_set(di_sol, tau)
        vb = mi.vulnerable_set(di_ast, tau)
        obs, exp, enr, pval = mi.exact_category_convolution_pvalue(va, vb, labels)
        vuln_sens[str(tau)] = {
            "sol_count": len(va),
            "astra_count": len(vb),
            "shared": obs,
            "expected": round(exp, 4),
            "enrichment": round(enr, 4) if exp > 0 else None,
            "exact_p": pval,
        }

    # Retriever substitution vulnerability (matched 2-repeat rule)
    mc_p2, ms_p2, md_p2, vuln_p2_bool = mi.matched_repeat_delta(sol_p_r2["FF"], sol_p_r2["CC"])
    mc_a2, ms_a2, md_a2, vuln_a2_bool = mi.matched_repeat_delta(sol_a_r2["FF"], sol_a_r2["CC"])
    vp2 = [i for i, v in enumerate(vuln_p2_bool) if v]
    va2 = [i for i, v in enumerate(vuln_a2_bool) if v]
    r_obs, r_exp, r_enr, r_p = mi.exact_category_convolution_pvalue(vp2, va2, labels)

    # Published paper table verification
    paper_checks = _verify_paper_tables()

    # Second task (binary fall-protection, N=167, R=5)
    t2 = mi.generate_second_task_benchmark(seed=20270202, n_repeats=5, k=3)
    t2_labels: List[int] = t2["labels"]  # type: ignore[assignment]
    t2_yd: List[int] = t2["yes_diffs"]  # type: ignore[assignment]
    t2_sol: Dict[str, List[List[int]]] = t2["sol"]  # type: ignore[assignment]
    t2_ast: Dict[str, List[List[int]]] = t2["astra"]  # type: ignore[assignment]

    _, _, t2_d_sol, t2_di_sol = mi.dataset_delta(t2_sol["FF"], t2_sol["CC"])
    _, _, t2_d_ast, t2_di_ast = mi.dataset_delta(t2_ast["FF"], t2_ast["CC"])
    t2_di_pool = [0.5 * (a + b) for a, b in zip(t2_di_sol, t2_di_ast)]
    t2_d_pool = sum(t2_di_pool) / len(t2_di_pool)
    t2_acc_sol_ff = mi.mean_repeat_accuracy(t2_sol["FF"], t2_labels)
    t2_acc_sol_cc = mi.mean_repeat_accuracy(t2_sol["CC"], t2_labels)
    t2_acc_ast_ff = mi.mean_repeat_accuracy(t2_ast["FF"], t2_labels)
    t2_acc_ast_cc = mi.mean_repeat_accuracy(t2_ast["CC"], t2_labels)
    t2_acc_diff_pool_pp = 100.0 * (
        0.5 * (t2_acc_sol_ff + t2_acc_ast_ff) - 0.5 * (t2_acc_sol_cc + t2_acc_ast_cc)
    )

    strat: Dict[str, Dict[str, float]] = {}
    for diff_val in (0, 1, 2):
        vals = [t2_di_pool[i] for i in range(len(t2_labels)) if t2_yd[i] == diff_val]
        strat[str(diff_val)] = {
            "count": float(len(vals)),
            "mean_delta_pp": round(100.0 * sum(vals) / len(vals), 4) if vals else 0.0,
        }

    # Evaluate preregistered criteria C1 - C6
    c1_pass = (
        abs(ret_p["hit_diff_pp"]) <= 2.0
        and ret_p["jaccard"] < 0.50
        and ret_p["all_replaced_rate"] > 0.20
        and ret_p["purity_cons"] < ret_p["purity_full"]
    )
    c2_pass = (
        (100.0 * d_sol) > 3.0
        and (100.0 * ci_sol_lo) > 0.0
        and abs(100.0 * (acc_sol_ff - acc_sol_cc)) <= 2.5
        and flips_sol["correct_to_incorrect"] > 0
        and flips_sol["incorrect_to_correct"] > 0
    )
    c3_pass = (
        crossed_pp["FF_CF"] > crossed_pp["FF_FC"]
        and crossed_pp["FC_CC"] > crossed_pp["CF_CC"]
        and crossed_pp["FF_CF"] >= 1.5 * max(crossed_pp["FF_FC"], 1e-9)
    )
    c4_pass = (
        (vuln_sens["0.5"]["enrichment"] or 0.0) >= 2.0
        and vuln_sens["0.5"]["exact_p"] < 1e-4
        and r_enr >= 2.0
        and r_p < 1e-4
    )
    c5_pass = bool(paper_checks["all_passed"])
    c6_pass = (
        (100.0 * t2_d_pool) > 5.0
        and abs(t2_acc_diff_pool_pp) <= 4.0
        and strat["0"]["count"] > 0
        and strat["1"]["count"] > 0
        and strat["2"]["count"] > 0
        and strat["0"]["mean_delta_pp"] < strat["1"]["mean_delta_pp"] < strat["2"]["mean_delta_pp"]
    )

    criteria = {
        "C1_retrieval_invariance_identity_churn": bool(c1_pass),
        "C2_excess_disagreement_stable_accuracy": bool(c2_pass),
        "C3_crossed_identity_gt_representation": bool(c3_pass),
        "C4_cross_component_vulnerability_enrichment": bool(c4_pass),
        "C5_paper_table_exact_estimator_match": bool(c5_pass),
        "C6_second_binary_task_recurrence": bool(c6_pass),
    }
    passed_count = sum(1 for v in criteria.values() if v)
    verdict = "SUPPORTED" if passed_count == len(criteria) else "PARTIAL"

    return {
        "paper_id": "2612.49782",
        "lane": "C",
        "session_date": "2027-01-01",
        "verdict": verdict,
        "criteria_passed": f"{passed_count}/{len(criteria)}",
        "criteria": criteria,
        "primary_representation": {
            "n_targets": len(labels),
            "mean_length_reduction": round(sum(bench["len_reductions"]) / len(labels), 4),  # type: ignore[arg-type]
            "mean_fidelity": round(sum(bench["fidelities"]) / len(labels), 4),  # type: ignore[arg-type]
            "spearman_rho_len_vs_fidelity": round(float(bench["rho_len_fid"]), 4),
        },
        "primary_retrieval": {
            "primary_retriever": {k: round(v, 4) for k, v in ret_p.items()},
            "alt_retriever": {k: round(v, 4) for k, v in ret_a.items()},
        },
        "primary_decisions": {
            "sol_cross_pct": round(100.0 * c_sol, 4),
            "sol_same_pct": round(100.0 * s_sol, 4),
            "sol_delta_pp": round(100.0 * d_sol, 4),
            "sol_delta_ci95_pp": [round(100.0 * ci_sol_lo, 4), round(100.0 * ci_sol_hi, 4)],
            "astra_delta_pp": round(100.0 * d_ast, 4),
            "pooled_delta_pp": round(100.0 * d_pool, 4),
            "pooled_delta_ci95_pp": [round(100.0 * ci_pool_lo, 4), round(100.0 * ci_pool_hi, 4)],
            "sol_acc_pct": {
                "FF": round(100.0 * acc_sol_ff, 4),
                "CC": round(100.0 * acc_sol_cc, 4),
                "Q": round(100.0 * acc_sol_q, 4),
            },
            "astra_acc_pct": {
                "FF": round(100.0 * acc_ast_ff, 4),
                "CC": round(100.0 * acc_ast_cc, 4),
                "Q": round(100.0 * acc_ast_q, 4),
            },
            "sol_majority_flips": flips_sol,
            "astra_majority_flips": flips_ast,
        },
        "crossed_controls_pooled_delta_pp": crossed_pp,
        "vulnerability_consumer_substitution": vuln_sens,
        "vulnerability_retriever_substitution_r2": {
            "primary_r2_delta_pp": round(100.0 * md_p2, 4),
            "alt_r2_delta_pp": round(100.0 * md_a2, 4),
            "primary_r2_vuln": len(vp2),
            "alt_r2_vuln": len(va2),
            "shared": r_obs,
            "expected": round(r_exp, 4),
            "enrichment": round(r_enr, 4) if r_exp > 0 else None,
            "exact_p": r_p,
        },
        "paper_table_verification": paper_checks,
        "second_task": {
            "n_targets": len(t2_labels),
            "sol_delta_pp": round(100.0 * t2_d_sol, 4),
            "astra_delta_pp": round(100.0 * t2_d_ast, 4),
            "pooled_delta_pp": round(100.0 * t2_d_pool, 4),
            "pooled_acc_diff_ff_minus_cc_pp": round(t2_acc_diff_pool_pp, 4),
            "stratified_by_abs_yes_diff": strat,
        },
    }


def main() -> None:
    res = run_experiment()
    out_path = os.path.join(HERE, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"VERDICT: {res['verdict']} ({res['criteria_passed']})")
    for k, v in res["criteria"].items():  # type: ignore[union-attr]
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")


if __name__ == "__main__":
    main()
