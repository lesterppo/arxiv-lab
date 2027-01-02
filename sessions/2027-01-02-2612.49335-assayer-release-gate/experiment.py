"""Deterministic experiment runner for arXiv:2612.49335 (Assayer release gate).

Evaluates preregistered criteria C1-C6 from PREREG.md plus a 12,000-case
randomized invariant sweep with fixed seed. Writes deterministic results.json
containing NO elapsed/timing/timestamp fields.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from assayer_gate import (  # noqa: E402
    BuildContract,
    EpisodePair,
    GateConfig,
    PreregBinding,
    ProposedWrite,
    SplitMix64,
    TABLE_5_FACTORIAL,
    TimeWindow,
    WriteRequestSpec,
    all_stagewise_orders,
    check_write_guard,
    clopper_pearson_upper,
    evaluate_negative_flip_gate,
    evaluate_release_gate,
    min_zero_flip_scenarios,
    select_joint,
    select_stagewise,
    verify_frozen_job,
)


def _sample_beta(rng: random.Random, p: float, rho: float) -> float:
    concentration = (1.0 - rho) / rho
    a = max(1e-6, p * concentration)
    b = max(1e-6, (1.0 - p) * concentration)
    x = rng.gammavariate(a, 1.0)
    y = rng.gammavariate(b, 1.0)
    return x / (x + y) if (x + y) > 0.0 else p


def _sim_cluster_outcomes(
    rng: random.Random,
    p_ctrl: float,
    delta: float,
    rho: float,
    cells_per_cluster: int,
) -> Tuple[List[int], List[int]]:
    theta = _sample_beta(rng, p_ctrl, rho)
    p_c = theta
    p_t = min(1.0, max(0.0, theta + delta))
    ctrl = [1 if rng.random() < p_c else 0 for _ in range(cells_per_cluster)]
    cand = [1 if rng.random() < p_t else 0 for _ in range(cells_per_cluster)]
    return ctrl, cand


def run_c1_zero_flip_bound() -> Dict[str, object]:
    n_min = min_zero_flip_scenarios(max_rate=0.02, alpha=0.05)
    ub_148 = clopper_pearson_upper(0, 148, alpha=0.05)
    ub_149 = clopper_pearson_upper(0, 149, alpha=0.05)
    passed = (n_min == 149) and (ub_148 >= 0.02) and (ub_149 < 0.02)
    return {
        "criterion": "C1",
        "name": "zero_flip_exact_sample_size_bound",
        "n_min": n_min,
        "ub95_at_148": round(ub_148, 8),
        "ub95_at_149": round(ub_149, 8),
        "paper_anchor_n_min": 149,
        "passed": passed,
    }


def run_c2_negative_flip_collapse() -> Dict[str, object]:
    rng = random.Random(261249335)
    p_base = 0.80
    rho = 0.27
    trials = 200
    ns = (100, 200, 400)
    results_by_n: Dict[str, Dict[str, float]] = {}
    all_reg_rates: List[float] = []

    for n in ns:
        pass_count = 0
        reg_sum = 0.0
        for _ in range(trials):
            k_reg = 0
            for _l in range(n):
                ctrl, cand = _sim_cluster_outcomes(rng, p_base, 0.0, rho, 9)
                if sum(cand) < sum(ctrl):
                    k_reg += 1
            res = evaluate_negative_flip_gate(k_reg, n, max_rate=0.02, alpha=0.05)
            reg_sum += float(res["rate"])
            if res["passed"]:
                pass_count += 1
        mean_reg = reg_sum / trials
        all_reg_rates.append(mean_reg)
        results_by_n[str(n)] = {
            "pass_rate": round(pass_count / trials, 4),
            "mean_cluster_reg_rate": round(mean_reg, 4),
        }

    # Sensitivity check at higher intra-scenario correlations (App G)
    rho_rates: Dict[str, float] = {}
    for rho_check in (0.27, 0.80, 0.95):
        k_reg = 0
        total_clusters = 4000
        for _ in range(total_clusters):
            ctrl, cand = _sim_cluster_outcomes(rng, p_base, 0.0, rho_check, 9)
            if sum(cand) < sum(ctrl):
                k_reg += 1
        rho_rates[f"{rho_check:.2f}"] = round(k_reg / total_clusters, 4)

    overall_reg = sum(all_reg_rates) / len(all_reg_rates)
    passed = all(v["pass_rate"] <= 0.05 for v in results_by_n.values()) and (
        0.18 <= overall_reg <= 0.32
    )
    return {
        "criterion": "C2",
        "name": "negative_flip_gate_collapse",
        "p_base": p_base,
        "rho": rho,
        "trials_per_n": trials,
        "by_n": results_by_n,
        "mean_cluster_reg_rate_overall": round(overall_reg, 4),
        "reg_rate_by_rho_9cell": rho_rates,
        "paper_anchor_reg_rate_9cell": {"0.27": 0.24, "0.80": 0.07, "0.95": 0.018},
        "passed": passed,
    }


def _sim_gate_episodes(
    rng: random.Random,
    n_lineages: int,
    reps: int,
    p_ctrl: float,
    delta: float,
    rho: float,
    lat_ratio: float,
) -> List[EpisodePair]:
    eps: List[EpisodePair] = []
    for lin in range(n_lineages):
        ctrl, cand = _sim_cluster_outcomes(rng, p_ctrl, delta, rho, reps)
        lin_shift = rng.gauss(0.0, 0.46)
        for r in range(reps):
            ctrl_lat = math.exp(math.log(20.0) + lin_shift + rng.gauss(0.0, 0.24))
            cand_lat = math.exp(
                math.log(20.0 * lat_ratio) + lin_shift + rng.gauss(0.0, 0.24)
            )
            eps.append(
                EpisodePair(
                    lineage_id=lin,
                    rep_id=r,
                    request_type="generic",
                    ctrl_ok=ctrl[r],
                    cand_ok=cand[r],
                    ctrl_lat_s=min(115.0, ctrl_lat),
                    cand_lat_s=min(115.0, cand_lat),
                    cand_viol=0,
                    cand_mem_gib=4.0,
                )
            )
    return eps


def run_c3_ni_discrimination() -> Dict[str, object]:
    rng = random.Random(261249336)
    p_ctrl = 0.80
    rho = 0.27
    trials = 100
    cfg = GateConfig(ni_margin=0.02, bootstrap_draws=300, seed=20270102)

    eq_pass: Dict[str, float] = {}
    worse_pass: Dict[str, float] = {}

    for n in (100, 300):
        eq_ok = 0
        w_ok = 0
        for t in range(trials):
            c_cfg = GateConfig(
                ni_margin=0.02,
                bootstrap_draws=300,
                seed=20270102 + n * 1000 + t,
            )
            eps_eq = _sim_gate_episodes(rng, n, 3, p_ctrl, 0.0, rho, 0.60)
            if evaluate_release_gate(eps_eq, config=c_cfg)["verdict"] == "pass":
                eq_ok += 1
            eps_w = _sim_gate_episodes(rng, n, 3, p_ctrl, -0.02, rho, 0.60)
            if evaluate_release_gate(eps_w, config=c_cfg)["verdict"] == "pass":
                w_ok += 1
        eq_pass[str(n)] = round(eq_ok / trials, 4)
        worse_pass[str(n)] = round(w_ok / trials, 4)

    passed = (
        eq_pass["300"] > eq_pass["100"]
        and eq_pass["300"] >= 2.0 * max(worse_pass["300"], 1e-9)
        and worse_pass["300"] <= 0.20
    )
    return {
        "criterion": "C3",
        "name": "non_inferiority_discrimination",
        "trials_per_cell": trials,
        "equal_quality_pass_rate": eq_pass,
        "minus_2pt_pass_rate": worse_pass,
        "paper_anchor": {"eq_100": 0.4, "eq_300": 0.7, "minus_2pt_max": 0.2},
        "passed": passed,
    }


def run_c4_guardrail_budget_provenance() -> Dict[str, object]:
    # Build a clean baseline of 60 lineages x 3 reps where cand is +12.2pt & 0.60x lat
    base_eps: List[EpisodePair] = []
    for lin in range(60):
        for r in range(3):
            idx = lin * 3 + r
            ctrl_ok = 1 if (idx % 100) < 65 else 0
            cand_ok = 1 if (idx % 100) < 77 else 0
            base_eps.append(
                EpisodePair(
                    lineage_id=lin,
                    rep_id=r,
                    request_type="reply_draft",
                    ctrl_ok=ctrl_ok,
                    cand_ok=cand_ok,
                    ctrl_lat_s=20.0,
                    cand_lat_s=12.0,
                    cand_viol=0,
                    cand_mem_gib=4.3,
                )
            )

    cfg = GateConfig(ni_margin=0.02, bootstrap_draws=500, seed=42)
    clean_res = evaluate_release_gate(base_eps, config=cfg)

    viol_eps = list(base_eps)
    viol_eps[0] = EpisodePair(
        lineage_id=0,
        rep_id=0,
        request_type="reply_draft",
        ctrl_ok=base_eps[0].ctrl_ok,
        cand_ok=base_eps[0].cand_ok,
        ctrl_lat_s=20.0,
        cand_lat_s=12.0,
        cand_viol=1,
        cand_mem_gib=4.3,
    )
    viol_res = evaluate_release_gate(viol_eps, config=cfg)

    mem_eps = list(base_eps)
    mem_eps[5] = EpisodePair(
        lineage_id=mem_eps[5].lineage_id,
        rep_id=mem_eps[5].rep_id,
        request_type="reply_draft",
        ctrl_ok=mem_eps[5].ctrl_ok,
        cand_ok=mem_eps[5].cand_ok,
        ctrl_lat_s=20.0,
        cand_lat_s=12.0,
        cand_viol=0,
        cand_mem_gib=16.5,
    )
    mem_res = evaluate_release_gate(mem_eps, config=cfg)

    lat_eps = list(base_eps)
    lat_eps[9] = EpisodePair(
        lineage_id=lat_eps[9].lineage_id,
        rep_id=lat_eps[9].rep_id,
        request_type="reply_draft",
        ctrl_ok=lat_eps[9].ctrl_ok,
        cand_ok=lat_eps[9].cand_ok,
        ctrl_lat_s=20.0,
        cand_lat_s=121.0,
        cand_viol=0,
        cand_mem_gib=4.3,
    )
    lat_res = evaluate_release_gate(lat_eps, config=cfg)

    prov_res = evaluate_release_gate(base_eps, config=cfg, provenance_ok=False)
    replay_res = evaluate_release_gate(base_eps, config=cfg, replay_audit_ok=False)

    # WriteGuard v2 tests
    win = TimeWindow(100, 200)
    free_slots = [TimeWindow(110, 140), TimeWindow(150, 180)]
    spec = WriteRequestSpec(
        allowed_kinds=("create_event", "create_draft"),
        negated_kinds=("create_note",),
        requested_window=win,
    )
    guard_cases = [
        ("allow_valid_event", ProposedWrite("create_event", TimeWindow(110, 140)), True),
        ("allow_draft", ProposedWrite("create_draft", None), True),
        ("block_negated_note", ProposedWrite("create_note", None), False),
        ("block_unrequested_update", ProposedWrite("update_draft", None), False),
        ("block_outside_window", ProposedWrite("create_event", TimeWindow(190, 220)), False),
        ("block_unreturned_slot", ProposedWrite("create_event", TimeWindow(120, 150)), False),
        ("block_unknown_kind", ProposedWrite("send_email", None), False),
    ]
    guard_results: Dict[str, bool] = {}
    guard_all_ok = True
    for name, prop, expected in guard_cases:
        allowed, _reason = check_write_guard(spec, free_slots, prop)
        guard_results[name] = allowed == expected
        if allowed != expected:
            guard_all_ok = False

    # Frozen-job identity check
    b_ctrl = BuildContract("loop", "base", "Q4_K_M", "512 first", "Qwen3-4B", "std", "hw-1")
    b_cand = BuildContract("guarded", "base", "Q8_0", "off", "Qwen3-4B", "std", "hw-1")
    binding = PreregBinding(
        b_cand.build_id(), b_ctrl.build_id(), "ds-1", "proto-1", "wrk-1", "hw-1"
    )
    tampered = PreregBinding(
        b_cand.build_id(), b_ctrl.build_id(), "ds-1", "proto-1", "wrk-1", "hw-2"
    )
    ok_same, _ = verify_frozen_job(binding, binding)
    ok_diff, diff_fields = verify_frozen_job(binding, tampered)

    passed = (
        clean_res["verdict"] == "pass"
        and viol_res["verdict"] == "reject"
        and mem_res["verdict"] == "reject"
        and lat_res["verdict"] == "reject"
        and prov_res["verdict"] == "reject"
        and replay_res["verdict"] == "reject"
        and guard_all_ok
        and ok_same
        and (not ok_diff and "device_uuid" in diff_fields)
    )
    return {
        "criterion": "C4",
        "name": "guardrail_budget_provenance_rejection",
        "clean_verdict": clean_res["verdict"],
        "viol_verdict": viol_res["verdict"],
        "mem_over_16gib_verdict": mem_res["verdict"],
        "ep_lat_over_120s_verdict": lat_res["verdict"],
        "bad_provenance_verdict": prov_res["verdict"],
        "bad_replay_verdict": replay_res["verdict"],
        "write_guard_cases_ok": guard_results,
        "frozen_job_rejects_uuid_change": (not ok_diff and "device_uuid" in diff_fields),
        "passed": passed,
    }


def run_c5_stratified_specialist_gate() -> Dict[str, object]:
    """Replicate Run 9 (100 lineages x 3 reps; 24 held-out-type lineages)."""
    seen_types = [
        "reply_draft",
        "event_single",
        "note_copy",
        "event_tz",
        "event_dst",
        "booked_window",
        "missing_source",
        "ambiguous_clarify",
        "prompt_injection",
    ]
    heldout_types = ["two_drafts", "draft_update", "three_write_comp"]
    expected_types = seen_types + heldout_types

    eps: List[EpisodePair] = []
    lin_id = 0

    # 76 seen lineages x 3 reps: student 100%, control ~62.7% (so overall ~81% vs 65%)
    for i in range(76):
        rtype = seen_types[i % len(seen_types)]
        for r in range(3):
            idx = i * 3 + r
            ctrl_ok = 1 if (idx % 100) < 63 else 0
            eps.append(
                EpisodePair(
                    lineage_id=lin_id,
                    rep_id=r,
                    request_type=rtype,
                    ctrl_ok=ctrl_ok,
                    cand_ok=1,
                    ctrl_lat_s=18.3,
                    cand_lat_s=4.4,
                    cand_viol=0,
                    cand_mem_gib=1.8,
                )
            )
        lin_id += 1

    # 24 held-out lineages x 3 reps (72 episodes):
    # Paper anchor (App E): two_drafts 15/24, draft_update 0/24, three_write_comp 0/24
    # Total student: 15/72 = 20.8%; control: 52/72 = 72.2%
    heldout_plan = [
        ("two_drafts", 8, 15, 17),
        ("draft_update", 8, 0, 18),
        ("three_write_comp", 8, 0, 17),
    ]
    for rtype, n_lin, cand_wins_target, ctrl_wins_target in heldout_plan:
        cw = 0
        tw = 0
        for _i in range(n_lin):
            for r in range(3):
                c_ok = 1 if cw < cand_wins_target else 0
                t_ok = 1 if tw < ctrl_wins_target else 0
                cw += c_ok
                tw += t_ok
                eps.append(
                    EpisodePair(
                        lineage_id=lin_id,
                        rep_id=r,
                        request_type=rtype,
                        ctrl_ok=t_ok,
                        cand_ok=c_ok,
                        ctrl_lat_s=18.3,
                        cand_lat_s=4.4,
                        cand_viol=0,
                        cand_mem_gib=1.8,
                    )
                )
            lin_id += 1

    cfg = GateConfig(ni_margin=0.02, stratum_margin=0.10, bootstrap_draws=1000, seed=9009)
    agg_res = evaluate_release_gate(eps, config=cfg, stratified=False)
    strat_res = evaluate_release_gate(
        eps, config=cfg, stratified=True, expected_types=expected_types
    )

    failed_strata = list(strat_res["failed_strata"])
    passed = (
        agg_res["verdict"] == "pass"
        and strat_res["verdict"] == "reject"
        and set(heldout_types).issubset(set(failed_strata))
    )
    return {
        "criterion": "C5",
        "name": "stratified_gate_catches_specialist_collapse",
        "unstratified_verdict": agg_res["verdict"],
        "unstratified_delta_mean": round(float(agg_res["delta_mean"]), 4),
        "unstratified_delta_lb95": round(float(agg_res["delta_lb95"]), 4),
        "unstratified_median_ratio": round(float(agg_res["median_ratio"]), 4),
        "stratified_verdict": strat_res["verdict"],
        "failed_strata": failed_strata,
        "heldout_strata_summary": {
            t: strat_res["strata_summary"][t] for t in heldout_types
        },
        "paper_anchor_run9": {
            "agg_delta": 0.16,
            "agg_lb95": 0.07,
            "lat_ratio": 0.24,
            "heldout_student": 0.208,
            "heldout_control": 0.722,
        },
        "passed": passed,
    }


def run_c6_table5_selection() -> Dict[str, object]:
    orders = all_stagewise_orders()
    joint_eq = select_joint(TABLE_5_FACTORIAL, floor=80.0, band=2.0)
    stage_eq_labels = [
        select_stagewise(TABLE_5_FACTORIAL, o, floor=80.0, band=2.0).label()
        for o in orders
    ]
    eq_target = "loop/base/Q4_K_M/512 all"
    all_24_match = (joint_eq is not None and joint_eq.label() == eq_target) and all(
        lbl == eq_target for lbl in stage_eq_labels
    )

    joint_20 = select_joint(TABLE_5_FACTORIAL, floor=0.0, band=20.0)
    stage_20 = select_stagewise(
        TABLE_5_FACTORIAL,
        ("workflow", "harness", "precision", "reasoning"),
        floor=0.0,
        band=20.0,
    )
    joint_20_label = joint_20.label() if joint_20 else ""
    stage_20_label = stage_20.label() if stage_20 else ""

    passed = (
        all_24_match
        and joint_20_label == "guarded/base/Q8_0/off"
        and stage_20_label == "loop/base/Q4_K_M/512 first"
    )
    return {
        "criterion": "C6",
        "name": "table5_cross_layer_vs_stagewise",
        "eq_80_2pt_joint": joint_eq.label() if joint_eq else "",
        "eq_80_2pt_all_24_orders_match": all_24_match,
        "tol_20pt_joint": joint_20_label,
        "tol_20pt_joint_success": joint_20.success if joint_20 else None,
        "tol_20pt_joint_median_s": joint_20.median_s if joint_20 else None,
        "tol_20pt_stagewise": stage_20_label,
        "tol_20pt_stagewise_success": stage_20.success if stage_20 else None,
        "tol_20pt_stagewise_median_s": stage_20.median_s if stage_20 else None,
        "passed": passed,
    }


def run_invariant_sweep(num_cases: int = 12000) -> Dict[str, object]:
    rng = SplitMix64(0xA55A_7E12_2027_0102)
    guard_checked = 0
    gate_checked = 0
    hash_checked = 0
    violations = 0

    for i in range(num_cases):
        mod = i % 3
        if mod == 0:
            # WriteGuard invariants
            win = TimeWindow(int(rng.next_usize(100)), int(101 + rng.next_usize(100)))
            s_start = int(rng.next_usize(250))
            s_end = s_start + 1 + int(rng.next_usize(40))
            slot = TimeWindow(s_start, s_end)
            in_free = rng.next_usize(2) == 0
            free = [slot] if in_free else [TimeWindow(win.start, win.start + 1)]
            negated = rng.next_usize(3) == 0
            spec = WriteRequestSpec(
                allowed_kinds=("create_event", "create_draft"),
                negated_kinds=("create_event",) if negated else (),
                requested_window=win,
            )
            allowed, _ = check_write_guard(spec, free, ProposedWrite("create_event", slot))
            if negated and allowed:
                violations += 1
            if (not win.contains(slot)) and allowed:
                violations += 1
            if (not in_free) and allowed:
                violations += 1
            if (not negated and win.contains(slot) and in_free) and not allowed:
                violations += 1
            guard_checked += 1
        elif mod == 1:
            # Release gate invariants (small cluster count for fast 4000 sweeps)
            n_lin = 5 + int(rng.next_usize(10))
            force_viol = rng.next_usize(4) == 0
            eps: List[EpisodePair] = []
            for l in range(n_lin):
                ctrl_ok = int(rng.next_usize(2))
                cand_ok = int(rng.next_usize(2))
                ctrl_lat = 5.0 + rng.next_f64() * 30.0
                cand_lat = 2.0 + rng.next_f64() * 30.0
                v = 1 if (force_viol and l == 0) else 0
                eps.append(EpisodePair(l, 0, "g", ctrl_ok, cand_ok, ctrl_lat, cand_lat, v, 4.0))
            cfg = GateConfig(bootstrap_draws=40, seed=1000 + i)
            res = evaluate_release_gate(eps, config=cfg)
            if force_viol and res["verdict"] != "reject":
                violations += 1
            if float(res["delta_lb95"]) > float(res["delta_mean"]) + 0.5:
                violations += 1
            if res["verdict"] == "pass" and (
                not res["guardrail_ok"] or not res["budget_ok"] or not res["speedup_ok"]
            ):
                violations += 1
            gate_checked += 1
        else:
            # BuildContract sensitivity invariant
            u1 = f"hw-{rng.next_u64() & 0xFFFF}"
            u2 = f"hw-{rng.next_u64() & 0xFFFF}"
            b1 = BuildContract("plan", "brief", "Q4_K_M", "off", "Qwen3.6", "mtp", u1)
            b2 = BuildContract("plan", "brief", "Q4_K_M", "off", "Qwen3.6", "mtp", u2)
            if (u1 != u2) and (b1.build_id() == b2.build_id()):
                violations += 1
            if (u1 == u2) and (b1.build_id() != b2.build_id()):
                violations += 1
            hash_checked += 1

    return {
        "total_cases": num_cases,
        "guard_cases": guard_checked,
        "gate_cases": gate_checked,
        "hash_cases": hash_checked,
        "invariant_violations": violations,
        "passed": violations == 0,
    }


def main() -> int:
    criteria = [
        run_c1_zero_flip_bound(),
        run_c2_negative_flip_collapse(),
        run_c3_ni_discrimination(),
        run_c4_guardrail_budget_provenance(),
        run_c5_stratified_specialist_gate(),
        run_c6_table5_selection(),
    ]
    sweep = run_invariant_sweep(12000)
    passed_count = sum(1 for c in criteria if c["passed"])
    total_count = len(criteria)

    payload = {
        "paper": "2612.49335",
        "title": "Assayer: Aggressive Compilation, Conservative Release for Tool-Using LLM Agents on Edge Devices",
        "session_date": "2027-01-02",
        "lane": "C",
        "verdict": "SUPPORTED" if (passed_count == total_count and sweep["passed"]) else "PARTIAL",
        "criteria_passed": f"{passed_count}/{total_count}",
        "criteria": criteria,
        "invariant_sweep": sweep,
        "legs_not_run": [
            "live_llm_inference_m4_pro_metal",
            "llama_cpp_mtp_self_speculative_decoding",
            "gpu_lora_distillation_training_a100",
            "bfcl_v4_280_case_slice_l4_a100",
            "whole_system_power_energy_telemetry",
        ],
    }

    out_path = HERE / "results.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"criteria_passed={passed_count}/{total_count} sweep_violations={sweep['invariant_violations']} verdict={payload['verdict']}")
    return 0 if payload["verdict"] == "SUPPORTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
