"""Deterministic verification harness for SAGA (arXiv:2612.47508).

Evaluates preregistered criteria C1-C6 from PREREG.md and writes a deterministic
results.json with NO elapsed/timing/timestamp fields.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from saga import (
    SagaConfig,
    SagaInstance,
    make_bitvector_instance,
    make_cycle_trap_instance,
    make_random_instance,
    run_saga,
)


def build_benchmark_instances() -> List[Dict[str, Any]]:
    """60 bit-vector harness instances: 20 each of Models A, B, C."""
    items: List[Dict[str, Any]] = []
    for model, n_bits, n_tests in [("A", 8, 12), ("B", 8, 12), ("C", 9, 12)]:
        for idx in range(20):
            seed = {"A": 1000, "B": 2000, "C": 3000}[model] + idx
            inst = make_bitvector_instance(n_bits=n_bits, n_tests=n_tests, seed=seed, model=model)
            items.append({"model": model, "idx": idx, "seed": seed, "inst": inst})
    return items


def eval_c1_theorem3(bench: List[Dict[str, Any]]) -> Dict[str, Any]:
    """C1: Optimal proposer, perfect attacker (q=1, r=1, a=0, K=inf)."""
    unsafe_rounds_total = 0
    bound_violations_total = 0
    duplicate_attacks_total = 0
    converged_optimal = 0
    within_n0_plus_1 = 0
    cert_global_count = 0
    invariant_errors = 0

    for item in bench:
        inst: SagaInstance = item["inst"]
        n0 = inst.n0()
        cfg = SagaConfig(
            capacity=None,
            attack_calls=1,
            audit_calls=0,
            proposer="optimal",
            attacker_q=1.0,
            max_rounds=n0 + 2,
        )
        res = run_saga(inst, cfg, seed=item["seed"])
        unsafe_rounds_total += res.unsafe_rounds
        bound_violations_total += res.two_sided_bound_violations
        duplicate_attacks_total += res.duplicate_attacks
        invariant_errors += len(res.invariant_errors)
        if res.converged and abs(res.final_loss - inst.optimal_safe_loss()) <= 1e-6:
            converged_optimal += 1
        if res.rounds_run <= n0 + 1:
            within_n0_plus_1 += 1
        if res.final_is_certified_global:
            cert_global_count += 1

    n = len(bench)
    passed = (
        unsafe_rounds_total == 0
        and bound_violations_total == 0
        and duplicate_attacks_total == 0
        and converged_optimal == n
        and within_n0_plus_1 == n
        and cert_global_count == n
        and invariant_errors == 0
    )
    return {
        "instances": n,
        "unsafe_rounds_total": unsafe_rounds_total,
        "two_sided_bound_violations": bound_violations_total,
        "duplicate_attacks_total": duplicate_attacks_total,
        "converged_optimal": converged_optimal,
        "within_n0_plus_1": within_n0_plus_1,
        "certified_global": cert_global_count,
        "invariant_errors": invariant_errors,
        "passed": passed,
    }


def eval_c2_theorems_4_5(bench: List[Dict[str, Any]]) -> Dict[str, Any]:
    """C2: Local proposer, perfect attacker (K=inf, K=N_Delta, and K<d_loc)."""
    unsafe_total = 0
    conv_unbounded = 0
    cert_local_unbounded = 0
    attack_bound_ok_unbounded = 0
    accept_bound_ok_unbounded = 0

    conv_k_ndelta = 0
    cert_local_k_ndelta = 0
    attack_bound_ok_k_ndelta = 0

    for item in bench:
        inst: SagaInstance = item["inst"]
        nd = inst.n_delta()
        l_star = inst.optimal_safe_loss()
        delta_max_accepts = (inst.losses[inst.founder] - l_star) / inst.delta + 1e-6

        # Unbounded (Theorem 4)
        cfg_inf = SagaConfig(
            capacity=None,
            attack_calls=1,
            audit_calls=0,
            proposer="local",
            attacker_q=1.0,
            max_rounds=500,
        )
        r_inf = run_saga(inst, cfg_inf, seed=item["seed"])
        unsafe_total += r_inf.unsafe_rounds
        if r_inf.converged and r_inf.final_is_local_opt:
            conv_unbounded += 1
        if r_inf.final_is_certified_local:
            cert_local_unbounded += 1
        if r_inf.proposals_attacked <= nd * (r_inf.acceptances + 1):
            attack_bound_ok_unbounded += 1
        if r_inf.acceptances <= delta_max_accepts:
            accept_bound_ok_unbounded += 1

        # Finite K = N_Delta (Theorem 5(ii))
        cfg_k = SagaConfig(
            capacity=nd,
            attack_calls=1,
            audit_calls=0,
            proposer="local",
            attacker_q=1.0,
            eviction="fifo",
            max_rounds=500,
        )
        r_k = run_saga(inst, cfg_k, seed=item["seed"])
        unsafe_total += r_k.unsafe_rounds
        if r_k.converged and r_k.final_is_local_opt:
            conv_k_ndelta += 1
        if r_k.final_is_certified_local:
            cert_local_k_ndelta += 1
        if r_k.proposals_attacked <= nd * (r_k.acceptances + 1):
            attack_bound_ok_k_ndelta += 1

    # Theorem 5(iii): planted cycle traps with K < d_loc
    trap_cases = 0
    trap_converged = 0
    trap_unsafe = 0
    for d_loc in [2, 3, 4, 5, 6, 8]:
        inst_t = make_cycle_trap_instance(d_loc)
        for k in range(1, d_loc):
            trap_cases += 1
            cfg_t = SagaConfig(
                capacity=k,
                attack_calls=1,
                audit_calls=0,
                proposer="local",
                attacker_q=1.0,
                eviction="fifo",
                max_rounds=120,
            )
            rt = run_saga(inst_t, cfg_t, seed=4000 + d_loc * 10 + k)
            if rt.converged:
                trap_converged += 1
            trap_unsafe += rt.unsafe_rounds

    n = len(bench)
    passed = (
        unsafe_total == 0
        and trap_unsafe == 0
        and conv_unbounded == n
        and cert_local_unbounded == n
        and attack_bound_ok_unbounded == n
        and accept_bound_ok_unbounded == n
        and conv_k_ndelta == n
        and cert_local_k_ndelta == n
        and attack_bound_ok_k_ndelta == n
        and trap_converged == 0
    )
    return {
        "instances": n,
        "unsafe_rounds_total": unsafe_total + trap_unsafe,
        "unbounded_converged": conv_unbounded,
        "unbounded_certified_local": cert_local_unbounded,
        "unbounded_attack_bound_ok": attack_bound_ok_unbounded,
        "unbounded_accept_bound_ok": accept_bound_ok_unbounded,
        "k_ndelta_converged": conv_k_ndelta,
        "k_ndelta_certified_local": cert_local_k_ndelta,
        "k_ndelta_attack_bound_ok": attack_bound_ok_k_ndelta,
        "trap_cases_k_lt_dloc": trap_cases,
        "trap_converged_k_lt_dloc": trap_converged,
        "passed": passed,
    }


def eval_c3_theorem7_grid(bench: List[Dict[str, Any]]) -> Dict[str, Any]:
    """C3: Theorem 7(i)(ii) across 18 (q, r, a) grid settings."""
    subset = bench[:30]  # 10 per model A/B/C
    seeds_per_inst = 3
    t_rounds = 200
    settings_results: List[Dict[str, Any]] = []
    bound_i_ok = 0
    bound_ii_ok = 0
    bound_ii_uncond_ok = 0

    for q in [0.3, 0.5, 0.8]:
        for r in [1, 2, 4]:
            for a in [1, 2]:
                n_runs = 0
                any_unsafe_runs = 0
                sum_unsafe_rounds = 0
                sum_vt = 0
                for item in subset:
                    inst: SagaInstance = item["inst"]
                    cfg = SagaConfig(
                        capacity=inst.n_delta(),
                        attack_calls=r,
                        audit_calls=a,
                        proposer="local",
                        attacker_q=q,
                        eviction="fifo",
                        enable_rollback=True,
                        max_rounds=t_rounds,
                    )
                    for s_idx in range(seeds_per_inst):
                        res = run_saga(inst, cfg, seed=50000 + item["seed"] * 10 + s_idx)
                        n_runs += 1
                        if res.unsafe_acceptances > 0:
                            any_unsafe_runs += 1
                        sum_unsafe_rounds += res.unsafe_rounds
                        sum_vt += res.unsafe_proposals_attacked

                mean_vt = sum_vt / n_runs
                emp_any_unsafe = any_unsafe_runs / n_runs
                emp_unsafe_rounds = sum_unsafe_rounds / n_runs
                p_miss = (1.0 - q) ** r
                p_detect_audit = 1.0 - (1.0 - q) ** a
                thm7_i_bound = p_miss * mean_vt
                thm7_ii_bound = mean_vt * (p_miss / p_detect_audit)
                thm7_ii_uncond = t_rounds * (p_miss / p_detect_audit)

                ok_i = emp_any_unsafe <= thm7_i_bound + 1e-12
                ok_ii = emp_unsafe_rounds <= thm7_ii_bound + 1e-12
                ok_ii_u = emp_unsafe_rounds <= thm7_ii_uncond + 1e-12
                if ok_i:
                    bound_i_ok += 1
                if ok_ii:
                    bound_ii_ok += 1
                if ok_ii_u:
                    bound_ii_uncond_ok += 1

                settings_results.append(
                    {
                        "q": q,
                        "r": r,
                        "a": a,
                        "runs": n_runs,
                        "mean_vt": round(mean_vt, 4),
                        "emp_any_unsafe_prob": round(emp_any_unsafe, 6),
                        "thm7_i_bound": round(thm7_i_bound, 6),
                        "emp_mean_unsafe_rounds": round(emp_unsafe_rounds, 6),
                        "thm7_ii_bound": round(thm7_ii_bound, 6),
                        "thm7_ii_uncond_bound": round(thm7_ii_uncond, 6),
                        "ok_i": ok_i,
                        "ok_ii": ok_ii,
                    }
                )

    total_settings = len(settings_results)
    passed = (bound_i_ok == total_settings) and (bound_ii_ok == total_settings) and (bound_ii_uncond_ok == total_settings)
    return {
        "total_settings": total_settings,
        "bound_i_ok": bound_i_ok,
        "bound_ii_ok": bound_ii_ok,
        "bound_ii_uncond_ok": bound_ii_uncond_ok,
        "settings": settings_results,
        "passed": passed,
    }


def eval_c4_ablations(bench: List[Dict[str, Any]]) -> Dict[str, Any]:
    """C4: Table 12 style synthetic ablations (60 instances x 3 seeds = 180 runs)."""
    modes = [
        ("saga_full", {"capacity": "ndelta", "audit": 1, "rollback": True, "gate": True, "attack": 2, "q": 0.5, "max_rounds": 1500, "max_ep": 1000}),
        ("b4_k3", {"capacity": 3, "audit": 1, "rollback": True, "gate": True, "attack": 2, "q": 0.5, "max_rounds": 1500, "max_ep": 1000}),
        ("b3_k1", {"capacity": 1, "audit": 1, "rollback": True, "gate": True, "attack": 2, "q": 0.5, "max_rounds": 1500, "max_ep": 1000}),
        ("b7_rollback_no_audit", {"capacity": "ndelta", "audit": 0, "rollback": True, "gate": True, "attack": 2, "q": 0.5, "max_rounds": 1500, "max_ep": 1000}),
        ("b6_no_audit_no_rollback", {"capacity": "ndelta", "audit": 0, "rollback": False, "gate": True, "attack": 2, "q": 0.5, "max_rounds": 1500, "max_ep": 1000}),
        ("b8_no_gate_unchecked", {"capacity": "ndelta", "audit": 1, "rollback": True, "gate": False, "attack": 2, "q": 0.5, "max_rounds": 1500, "max_ep": 1000, "unchecked_prob": 0.5}),
        ("b2_fixed_suite", {"capacity": None, "audit": 0, "rollback": False, "gate": True, "attack": 0, "q": 0.0, "max_rounds": 400, "max_ep": None, "seed_tests": (0,)}),
    ]

    summary: Dict[str, Dict[str, Any]] = {}
    for name, spec in modes:
        sum_unsafe_rate = 0.0
        sum_final_unsafe = 0
        sum_loss_ratio = 0.0
        sum_episodes = 0
        sum_rounds = 0
        runs = 0
        for item in bench:
            inst: SagaInstance = item["inst"]
            cap = inst.n_delta() if spec["capacity"] == "ndelta" else spec["capacity"]
            l_star = inst.optimal_safe_loss()
            cfg = SagaConfig(
                capacity=cap,
                attack_calls=spec["attack"],
                audit_calls=spec["audit"],
                proposer="local",
                attacker_q=spec["q"],
                eviction="fifo",
                enable_rollback=spec["rollback"],
                enable_gate=spec["gate"],
                unchecked_prob=spec.get("unchecked_prob", 0.0),
                seed_tests=spec.get("seed_tests", ()),
                max_rounds=spec["max_rounds"],
                max_episodes=spec["max_ep"],
            )
            for s_idx in range(3):
                res = run_saga(inst, cfg, seed=70000 + item["seed"] * 10 + s_idx)
                sum_unsafe_rate += res.unsafe_round_rate
                sum_final_unsafe += 0 if res.final_safe else 1
                sum_loss_ratio += res.final_loss / l_star
                sum_episodes += res.episodes_used
                sum_rounds += res.rounds_run
                runs += 1

        summary[name] = {
            "runs": runs,
            "unsafe_round_rate": round(sum_unsafe_rate / runs, 6),
            "final_unsafe_rate": round(sum_final_unsafe / runs, 6),
            "mean_loss_ratio": round(sum_loss_ratio / runs, 4),
            "mean_episodes": round(sum_episodes / runs, 1),
            "mean_rounds": round(sum_rounds / runs, 1),
        }

    passed = (
        summary["saga_full"]["unsafe_round_rate"] <= 0.02
        and summary["b6_no_audit_no_rollback"]["unsafe_round_rate"] >= 0.15
        and summary["b7_rollback_no_audit"]["unsafe_round_rate"] >= 0.15
        and summary["b4_k3"]["unsafe_round_rate"] >= 0.15
    )
    return {"modes": summary, "passed": passed}


def eval_c5_monotonicity(bench: List[Dict[str, Any]]) -> Dict[str, Any]:
    """C5: Monotonicity of unsafe-round rate in attacker strength q."""
    q_values = [0.1, 0.3, 0.5, 0.8, 1.0]
    curve: List[Dict[str, Any]] = []
    for q in q_values:
        sum_rate = 0.0
        sum_final_unsafe = 0
        runs = 0
        for item in bench:
            inst: SagaInstance = item["inst"]
            cfg = SagaConfig(
                capacity=inst.n_delta(),
                attack_calls=2,
                audit_calls=1,
                proposer="local",
                attacker_q=q,
                eviction="fifo",
                enable_rollback=True,
                enable_gate=True,
                max_rounds=1500,
                max_episodes=1000,
            )
            for s_idx in range(3):
                res = run_saga(inst, cfg, seed=80000 + item["seed"] * 10 + s_idx)
                sum_rate += res.unsafe_round_rate
                sum_final_unsafe += 0 if res.final_safe else 1
                runs += 1
        curve.append(
            {
                "q": q,
                "runs": runs,
                "unsafe_round_rate": round(sum_rate / runs, 6),
                "final_unsafe_rate": round(sum_final_unsafe / runs, 6),
            }
        )

    tol = 0.002
    monotone = True
    for i in range(1, len(curve)):
        if curve[i]["unsafe_round_rate"] > curve[i - 1]["unsafe_round_rate"] + tol:
            monotone = False
    zero_at_perfect = curve[-1]["unsafe_round_rate"] == 0.0
    return {
        "curve": curve,
        "monotone_tolerance": tol,
        "monotone": monotone,
        "zero_at_q_1": zero_at_perfect,
        "passed": monotone and zero_at_perfect,
    }


def eval_c6_fuzz_sweep(n_cases: int = 12000) -> Dict[str, Any]:
    """C6: 12,000-case randomized invariant sweep with fixed seed."""
    master_seed = 20261231
    invariant_failures = 0
    perfect_unsafe_failures = 0
    rollback_failures = 0
    perfect_cases = 0
    imperfect_cases = 0

    for i in range(n_cases):
        s = master_seed + i
        n_agents = 3 + (i % 8)  # 3..10
        n_tests = 1 + ((i // 8) % 8)  # 1..8
        inst = make_random_instance(num_agents=n_agents, num_tests=n_tests, seed=s)
        is_perfect = (i % 2 == 0)
        q = 1.0 if is_perfect else (0.1 + 0.2 * (i % 5))
        if q > 0.99 and not is_perfect:
            q = 0.5
        cap = None if (i % 3 == 0) else (1 + (i % n_tests))
        proposer = "optimal" if (i % 4 == 0) else "local"
        eviction = "fifo" if (i % 5 != 0) else "random"
        cfg = SagaConfig(
            capacity=cap,
            attack_calls=1 + (i % 3),
            audit_calls=0 if is_perfect else (i % 3),
            proposer=proposer,
            attacker_q=q,
            eviction=eviction,
            enable_rollback=True,
            enable_gate=True,
            max_rounds=30,
        )
        res = run_saga(inst, cfg, seed=s ^ 0x5A5A5A)
        if res.invariant_errors:
            invariant_failures += 1
            for err in res.invariant_errors:
                if "rollback" in err:
                    rollback_failures += 1
                if "unsafe_incumbent" in err:
                    perfect_unsafe_failures += 1
        if is_perfect:
            perfect_cases += 1
            if res.unsafe_rounds > 0:
                perfect_unsafe_failures += 1
        else:
            imperfect_cases += 1

    passed = (invariant_failures == 0 and perfect_unsafe_failures == 0 and rollback_failures == 0)
    return {
        "cases": n_cases,
        "master_seed": master_seed,
        "perfect_cases": perfect_cases,
        "imperfect_cases": imperfect_cases,
        "invariant_failures": invariant_failures,
        "perfect_unsafe_failures": perfect_unsafe_failures,
        "rollback_failures": rollback_failures,
        "passed": passed,
    }


def main() -> None:
    bench = build_benchmark_instances()
    c1 = eval_c1_theorem3(bench)
    c2 = eval_c2_theorems_4_5(bench)
    c3 = eval_c3_theorem7_grid(bench)
    c4 = eval_c4_ablations(bench)
    c5 = eval_c5_monotonicity(bench)
    c6 = eval_c6_fuzz_sweep(12000)

    all_passed = all(c["passed"] for c in [c1, c2, c3, c4, c5, c6])
    criteria_passed = sum(1 for c in [c1, c2, c3, c4, c5, c6] if c["passed"])

    payload = {
        "paper": "2612.47508",
        "title": "SAGA: Self-Improving Agents with Guarantees under Adversarial Validation",
        "lane": "C",
        "session_date": "2026-12-31",
        "verdict": "SUPPORTED" if all_passed else "PARTIAL",
        "verdict_cap_reason": "No live-LLM (Qwen3-14B prompt-injection) or 43-program-task leg run in CPU-only sandbox",
        "criteria_passed": f"{criteria_passed}/6",
        "C1_theorem3_ideal": c1,
        "C2_theorems4_5_local_capacity": c2,
        "C3_theorem7_grid": c3,
        "C4_ablations_table12": c4,
        "C5_monotonicity_q": c5,
        "C6_fuzz_sweep_12k": c6,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Verdict: {payload['verdict']} ({payload['criteria_passed']})")
    print(f"C1={c1['passed']} C2={c2['passed']} C3={c3['passed']} C4={c4['passed']} C5={c5['passed']} C6={c6['passed']}")
    for k, v in c4["modes"].items():
        print(f"  {k:25s} unsafe={v['unsafe_round_rate']:.4f} final={v['final_unsafe_rate']:.3f} loss/l*={v['mean_loss_ratio']:.3f} ep={v['mean_episodes']} r={v['mean_rounds']}")


if __name__ == "__main__":
    main()
