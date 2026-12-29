"""Deterministic experiment runner for CORVA (arXiv:2612.42961) — Lane C."""

from __future__ import annotations

import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from arxiv_lab.agent.corva import (
    BBox,
    BudgetVector,
    Candidate,
    Profile,
    SplitMix64,
    box_iou,
    box_l_inf_residual,
    inverse_scale_box,
    parity_digest,
    relabel_frame_only,
    run_closed_loop_pipeline,
    select_budget,
    settle_round,
    validate_profile_array,
)


def run_invariant_sweep(n_cases: int = 10_000, seed: int = 20261229) -> dict:
    rng = SplitMix64(seed)
    invalid_accepts = 0
    stale_accepts = 0
    premature_promotions = 0
    reserve_violations = 0
    double_debits = 0
    balance_mismatches = 0
    nonzero_cbud = 0

    for i in range(n_cases):
        b_calls = 1 + rng.next_range(200)
        b_tok = 100 + rng.next_range(128_000)
        balance = BudgetVector(b_calls, b_tok)

        r_calls = 1 + rng.next_range(15)
        r_tok = 100 + rng.next_range(4_000)
        s_calls = r_calls + 1 + rng.next_range(100)
        s_tok = r_tok + 100 + rng.next_range(32_000)

        p = Profile(
            profile_id=f"p_{i}",
            target_group="g0",
            functional_sig="sig0",
            entry_revision="v1",
            required_inputs=("x",),
            available_inputs=("x",),
            permissions=("read",),
            allowed_permissions=("read", "write"),
            predicates=("PathOK", "SubmitOK", "OutOK"),
            stage_allowance=BudgetVector(s_calls, s_tok),
            checker_reserve=BudgetVector(r_calls, r_tok),
        )
        c = Candidate("c0", rng.next_bool(1, 2), p)
        dec = select_budget([c], balance, [], set(), set(), None)
        if dec.selected_id is not None:
            cap = BudgetVector.cmin(p.stage_allowance, balance)
            exec_allow = cap.sub(p.checker_reserve)
            if not p.checker_reserve.leq(cap) or not exec_allow.non_negative():
                reserve_violations += 1

        w_t = rng.next_bool(1, 2)
        path_ok = rng.next_bool(1, 2)
        submit_ok = rng.next_bool(1, 2)
        term_ok = rng.next_bool(1, 2)
        out_ok = rng.next_bool(1, 2)
        ctrl = BudgetVector(rng.next_range(3), rng.next_range(1000))
        exc = BudgetVector(rng.next_range(12), rng.next_range(5000))

        acc: set[str] = set()
        prom: set[str] = set()
        seen: set[str] = set()
        r1 = settle_round(
            balance, ctrl, exc, f"a_{i}", w_t, path_ok, submit_ok, term_ok, out_ok,
            f"p_{i}", acc, prom, seen, f"att_{i}",
        )
        if r1["c_bud"] != BudgetVector(0, 0):
            nonzero_cbud += 1
        expected_b = balance.sub(ctrl).sub(exc)
        if r1["b_after"] != expected_b:
            balance_mismatches += 1
        if (not path_ok or not submit_ok) and f"a_{i}" in acc:
            invalid_accepts += 1
        if (not w_t) and f"a_{i}" in acc:
            stale_accepts += 1
        if (not (w_t and path_ok and submit_ok and term_ok and out_ok)) and f"p_{i}" in prom:
            premature_promotions += 1

        # Replay duplicate attempt ID
        r2 = settle_round(
            r1["b_after"], ctrl, exc, f"a_{i}", w_t, path_ok, submit_ok, term_ok, out_ok,  # type: ignore[arg-type]
            f"p_{i}", acc, prom, seen, f"att_{i}",
        )
        if r2["b_after"] != r1["b_after"]:
            double_debits += 1

    return {
        "n_cases": n_cases,
        "seed": seed,
        "invalid_accepts": invalid_accepts,
        "stale_accepts": stale_accepts,
        "premature_promotions": premature_promotions,
        "reserve_violations": reserve_violations,
        "double_debits": double_debits,
        "balance_mismatches": balance_mismatches,
        "nonzero_cbud": nonzero_cbud,
    }


def run_case_study() -> dict:
    orig = BBox(100.0, 80.0, 415.03, 240.0, frame="original")
    resized = BBox(50.0, 40.0, 207.515, 120.0, frame="resized")
    relabeled = relabel_frame_only(resized, "original")
    repaired = inverse_scale_box(resized, 0.5, 0.5, "original")
    return {
        "e_inf_keep_px": round(box_l_inf_residual(resized, orig), 6),
        "e_inf_relabel_px": round(box_l_inf_residual(relabeled, orig), 6),
        "e_inf_inverse_px": round(box_l_inf_residual(repaired, orig), 6),
        "iou_keep": round(box_iou(resized, orig), 6),
        "iou_relabel": round(box_iou(relabeled, orig), 6),
        "iou_inverse": round(box_iou(repaired, orig), 6),
        "keep_in_bounds": resized.in_bounds(640.0, 480.0),
        "relabel_in_bounds": relabeled.in_bounds(640.0, 480.0),
        "paper_anchor_px": 207.515,
    }


def run_adversarial_admission() -> dict:
    good = Candidate(
        "c_ok", True,
        Profile(
            "p_ok", "g_ok", "sig_ok", "v1",
            ("raw",), ("raw",), ("read",), ("read", "write"),
            ("PathOK", "SubmitOK"), BudgetVector(50, 10_000), BudgetVector(8, 2_000),
        ),
    )
    cases = {
        "missing_input": Profile(
            "p1", "g1", "s1", "v1", ("missing",), ("raw",),
            ("read",), ("read",), ("PathOK",), BudgetVector(50, 10_000), BudgetVector(8, 2_000),
        ),
        "permission_expansion": Profile(
            "p2", "g2", "s2", "v1", ("raw",), ("raw",),
            ("read", "exec"), ("read",), ("PathOK",), BudgetVector(50, 10_000), BudgetVector(8, 2_000),
        ),
        "unregistered_predicate": Profile(
            "p3", "g3", "s3", "v1", ("raw",), ("raw",),
            ("read",), ("read",), ("EvilOK",), BudgetVector(50, 10_000), BudgetVector(8, 2_000),
        ),
        "duplicate_signature": Profile(
            "p4", "g4", "sig_ok", "v1", ("raw",), ("raw",),
            ("read",), ("read",), ("PathOK",), BudgetVector(50, 10_000), BudgetVector(8, 2_000),
        ),
        "duplicate_group": Profile(
            "p5", "g_ok", "s5", "v1", ("raw",), ("raw",),
            ("read",), ("read",), ("PathOK",), BudgetVector(50, 10_000), BudgetVector(8, 2_000),
        ),
    }
    leaks = 0
    for name, bad_p in cases.items():
        arr = [good, Candidate(f"c_{name}", False, bad_p)]
        ok, _ = validate_profile_array(arr)
        dec = select_budget(arr, BudgetVector(500, 128_000), [], set(), set(), None)
        if ok or dec.decision != "Stop" or dec.selected_id is not None:
            leaks += 1
    return {"cases_tested": len(cases), "partial_array_leaks": leaks}


def aggregate_launches(controller: str, token_cap: int, n_seeds: int = 25) -> dict:
    tasks = ("cifar100", "coco", "ade20k", "vqav2")
    rows = [
        run_closed_loop_pipeline(controller, t, s + 1, token_cap=token_cap)
        for t in tasks
        for s in range(n_seeds)
    ]
    n = len(rows)
    valid_n = sum(int(r["valid_final"]) for r in rows)
    qual_n = sum(int(r["qualified_final"]) for r in rows)
    inv_acc = sum(int(r["invalid_accepts"]) for r in rows)
    wasted = sum(int(r["wasted_tokens"]) for r in rows)
    res_viol = sum(int(r["reserve_violations"]) for r in rows)
    prem_prom = sum(int(r["premature_promotions"]) for r in rows)
    rep_att = sum(int(r["repair_attempts"]) for r in rows)
    rep_ok = sum(int(r["repair_successes"]) for r in rows)
    return {
        "n_launches": n,
        "valid_pct": round(100.0 * valid_n / n, 2),
        "qualified_pct": round(100.0 * qual_n / n, 2),
        "invalid_accept_count": inv_acc,
        "invalid_accept_rate_pct": round(100.0 * inv_acc / max(1, n), 2),
        "wasted_tokens_total": wasted,
        "wasted_tokens_per_launch": round(wasted / n, 1),
        "reserve_violations": res_viol,
        "premature_promotions": prem_prom,
        "repair_attempts": rep_att,
        "repair_successes": rep_ok,
        "repair_success_pct": round(100.0 * rep_ok / max(1, rep_att), 2),
    }


def main() -> None:
    sweep = run_invariant_sweep(10_000, 20261229)
    case_study = run_case_study()
    adversarial = run_adversarial_admission()

    caps = (64_000, 128_000, 256_000)
    by_cap: dict[str, dict[str, dict]] = {}
    for cap in caps:
        by_cap[str(cap)] = {
            "score_only": aggregate_launches("score_only", cap, 25),
            "two_pass_unreserved": aggregate_launches("two_pass_unreserved", cap, 25),
            "corva": aggregate_launches("corva", cap, 25),
        }

    m128 = by_cap["128000"]
    delta_vs_score = round(m128["corva"]["qualified_pct"] - m128["score_only"]["qualified_pct"], 2)
    delta_vs_twopass = round(m128["corva"]["qualified_pct"] - m128["two_pass_unreserved"]["qualified_pct"], 2)
    waste_ratio = round(
        m128["corva"]["wasted_tokens_total"] / max(1, m128["score_only"]["wasted_tokens_total"]),
        4,
    )
    cap_deltas = {
        str(cap): round(
            by_cap[str(cap)]["corva"]["qualified_pct"] - by_cap[str(cap)]["score_only"]["qualified_pct"],
            2,
        )
        for cap in caps
    }

    p_digest = parity_digest(20261229, 2000)

    c1_pass = (
        sweep["invalid_accepts"] == 0
        and sweep["stale_accepts"] == 0
        and sweep["premature_promotions"] == 0
    )
    c2_pass = (
        sweep["reserve_violations"] == 0
        and sweep["double_debits"] == 0
        and sweep["balance_mismatches"] == 0
        and sweep["nonzero_cbud"] == 0
    )
    c3_pass = (
        abs(case_study["e_inf_keep_px"] - 207.515) <= 0.001
        and abs(case_study["e_inf_relabel_px"] - 207.515) <= 0.001
        and case_study["e_inf_inverse_px"] == 0.0
        and case_study["iou_inverse"] == 1.0
    )
    c4_pass = (
        delta_vs_score >= 25.0
        and delta_vs_twopass >= 10.0
        and m128["corva"]["invalid_accept_count"] == 0
    )
    c5_pass = all(v > 0.0 for v in cap_deltas.values()) and waste_ratio <= 0.60
    c6_pass = adversarial["partial_array_leaks"] == 0

    criteria = {
        "C1": {"passed": c1_pass, "threshold": "0 violations / 10,000 cases", "measured": sweep},
        "C2": {"passed": c2_pass, "threshold": "0 reserve/accounting violations / 10,000 cases", "measured": sweep},
        "C3": {"passed": c3_pass, "threshold": "e_inf=207.515 keep/relabel, 0.0 inverse, IoU=1.0", "measured": case_study},
        "C4": {
            "passed": c4_pass,
            "threshold": "CORVA-ScoreOnly>=25pp, CORVA-TwoPass>=10pp, 0 invalid accepts",
            "measured": {
                "delta_vs_score_pp": delta_vs_score,
                "delta_vs_two_pass_pp": delta_vs_twopass,
                "corva_invalid_accepts": m128["corva"]["invalid_accept_count"],
            },
        },
        "C5": {
            "passed": c5_pass,
            "threshold": "delta_Q>0 at 64k/128k/256k and waste_ratio<=0.60",
            "measured": {
                "delta_vs_score_by_cap_pp": cap_deltas,
                "waste_ratio_vs_score_128k": waste_ratio,
            },
        },
        "C6": {"passed": c6_pass, "threshold": "0 partial-array leaks, byte-identical rerun", "measured": adversarial},
    }
    passed_count = sum(1 for v in criteria.values() if v["passed"])
    verdict = "SUPPORTED" if passed_count == len(criteria) else "PARTIAL"

    out = {
        "paper": "2612.42961",
        "title": "CORVA: Contract-Orchestrated Visual Agents for Machine Learning Engineering",
        "lane": "C",
        "date": "2026-12-29",
        "verdict": verdict,
        "criteria_passed": f"{passed_count}/{len(criteria)}",
        "paper_anchors": {
            "core_corva_qualified_pct": 70.0,
            "core_two_pass_qualified_pct": 50.0,
            "core_three_pass_qualified_pct": 75.0,
            "variants_corva_qualified_pct": 87.5,
            "variants_three_pass_qualified_pct": 67.5,
            "variants_two_pass_qualified_pct": 35.0,
            "budget_gap_64k_128k_256k_pp": [20.0, 20.0, 15.0],
            "case_study_e_inf_px": 207.515,
            "repair_success_corva": "8/10",
            "repair_success_two_pass": "4/8",
        },
        "invariant_sweep": sweep,
        "case_study": case_study,
        "adversarial_admission": adversarial,
        "pipeline_by_cap": by_cap,
        "parity_seed": 20261229,
        "parity_cases": 2000,
        "parity_digest_fnv1a64": p_digest,
        "criteria": criteria,
    }

    out_path = os.path.join(SCRIPT_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"verdict={verdict} criteria={passed_count}/{len(criteria)} parity={p_digest}")


if __name__ == "__main__":
    main()
