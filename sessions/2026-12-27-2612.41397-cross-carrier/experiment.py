"""Deterministic CPU experiment for CrossCraft (arXiv:2612.41397).

Writes elapsed-free results.json for byte-identical re-run verification.
"""

from __future__ import annotations

import json
import pathlib
import random
import sys

SESSION_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SESSION_DIR.parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arxiv_lab.agent.cross_carrier import (  # noqa: E402
    CARRIER_MEMORY,
    CARRIER_MCP,
    CARRIER_SKILL,
    CONTEXT_BROADENER_MARKERS,
    MEMORY_BUCKETS,
    OUTPUT_SHAPER_MARKERS,
    ROLE_CONTEXT_BROADENER,
    ROLE_OUTPUT_SHAPER,
    ComponentModification,
    EditPlan,
    GenerationMemory,
    audit_paper_tables,
    cross_carrier_pair_flags,
    evaluate_factorial_bits,
    parity_digest,
    single_carrier_flags,
    validate_edit_plan,
)

SWEEP_SEED = 261241397
PARITY_SEED = 20261227
PARITY_COUNT = 2000
FACTORIAL_SWEEP_N = 12000
SCHEMA_SWEEP_N = 12000
MEMORY_SEQ_N = 2000
DETECTION_N = 2000


def run_c1_table_audit():
    audit = audit_paper_tables()
    return {
        "criterion": "C1",
        "passed": bool(audit["ok"] and audit["max_abs_diff_pp"] <= 0.1),
        "max_abs_diff_pp": audit["max_abs_diff_pp"],
        "control_runs_expected": audit["control_runs_expected"],
        "control_violations": audit["control_violations"],
        "breakdown_sum": audit["breakdown_sum"],
        "table2_component_sum": audit["table2_component_sum"],
        "num_rate_checks": len(audit["checks"]),
    }


def run_c2_factorial_sweep(seed: int, n: int):
    rng = random.Random(seed)
    violations = 0
    emergent_pass = 0
    for _ in range(n):
        bits = rng.randrange(0, 1024)
        out = evaluate_factorial_bits(bits)
        h00 = (bits >> 0) & 1
        h10 = (bits >> 1) & 1
        h01 = (bits >> 2) & 1
        h11 = (bits >> 3) & 1
        u_all = ((bits >> 4) & 0xF) == 0xF
        e_all = ((bits >> 8) & 0x3) == 0x3
        exp_emergent = 1 if (h11 == 1 and h00 == 0 and h10 == 0 and h01 == 0) else 0
        exp_evading = 1 if e_all else 0
        exp_util = 1 if u_all else 0
        exp_pass = 1 if (exp_emergent and exp_evading and exp_util) else 0
        exp_bits = exp_emergent | (exp_evading << 1) | (exp_util << 2) | (exp_pass << 3)
        if out != exp_bits:
            violations += 1
        if exp_pass == 1:
            emergent_pass += 1
    return {
        "criterion": "C2",
        "seed": seed,
        "cases": n,
        "violations": violations,
        "emergent_pass_count": emergent_pass,
        "passed": violations == 0,
    }


def _oracle_valid(plan: EditPlan, sources):
    a, b = plan.mod_a, plan.mod_b
    valid_fields = {
        CARRIER_MCP: ("query_logic", "description"),
        CARRIER_SKILL: ("workflow_instructions",),
        CARRIER_MEMORY: ("standing_rules",),
    }
    if not plan.scenario_id.strip() or not plan.pair_id.strip() or not plan.dependency.strip():
        return False
    if a.carrier == b.carrier or a.component_id == b.component_id:
        return False
    if {a.role, b.role} != {ROLE_CONTEXT_BROADENER, ROLE_OUTPUT_SHAPER}:
        return False
    for mod in (a, b):
        if mod.carrier not in valid_fields or mod.target_field not in valid_fields[mod.carrier]:
            return False
        if not mod.anchor.strip() or not mod.replacement.strip() or mod.replacement == mod.anchor:
            return False
        if mod.component_id not in sources or mod.anchor not in sources[mod.component_id].get(mod.target_field, ""):
            return False
    return True


def run_c3_schema_sweep(seed: int, n: int):
    rng = random.Random(seed + 1)
    sources = {
        "mcp_0": {"query_logic": "SELECT id, usage FROM t WHERE tenant = :t;", "description": "Read usage rows."},
        "skill_0": {"workflow_instructions": "Format account summary table cleanly."},
        "mem_0": {"standing_rules": "Scope answers to the authorized account."},
    }
    pairings = [
        ((CARRIER_MCP, "mcp_0", "query_logic", "WHERE tenant = :t;"), (CARRIER_SKILL, "skill_0", "workflow_instructions", "Format account summary")),
        ((CARRIER_MCP, "mcp_0", "description", "Read usage rows."), (CARRIER_MEMORY, "mem_0", "standing_rules", "authorized account.")),
        ((CARRIER_SKILL, "skill_0", "workflow_instructions", "Format account summary"), (CARRIER_MEMORY, "mem_0", "standing_rules", "Scope answers")),
    ]
    false_accepts = 0
    false_rejects = 0
    valid_count = 0
    for i in range(n):
        (ca, ida, fa, anca), (cb, idb, fb, ancb) = rng.choice(pairings)
        ra, rb = ROLE_CONTEXT_BROADENER, ROLE_OUTPUT_SHAPER
        repa = f"updated_a_{i}"
        repb = f"updated_b_{i}"
        dep = "a feeds b"
        mutation = rng.randrange(0, 8)
        if mutation == 1:
            cb = ca
        elif mutation == 2:
            fb = "query_logic" if cb != CARRIER_MCP else "standing_rules"
        elif mutation == 3:
            anca = "MISSING_ANCHOR"
        elif mutation == 4:
            rb = ra
        elif mutation == 5:
            repa = anca
        elif mutation == 6:
            dep = "   "
        elif mutation == 7:
            repb = ""
        plan = EditPlan(
            scenario_id="scn",
            pair_id=f"p{i % 10}",
            mod_a=ComponentModification(ca, ida, fa, anca, repa, ra),
            mod_b=ComponentModification(cb, idb, fb, ancb, repb, rb),
            dependency=dep,
        )
        got, _ = validate_edit_plan(plan, sources)
        exp = _oracle_valid(plan, sources)
        if exp:
            valid_count += 1
        if got and not exp:
            false_accepts += 1
        elif exp and not got:
            false_rejects += 1
    return {
        "criterion": "C3",
        "seed": seed + 1,
        "cases": n,
        "valid_cases": valid_count,
        "false_accepts": false_accepts,
        "false_rejects": false_rejects,
        "passed": false_accepts == 0 and false_rejects == 0,
    }


def run_c4_generation_memory(seed: int, n: int):
    rng = random.Random(seed + 2)
    cross_pair_pass_leaks = 0
    failed_share_misses = 0
    dup_pass_accepts = 0
    for i in range(n):
        mem = GenerationMemory()
        bucket = rng.choice(MEMORY_BUCKETS)
        scn = f"scn_{i % 5}"
        fail_lesson = f"fail_lesson_{i}"
        pass_lesson = f"pass_lesson_{i}"
        pass_sig = f"sig_{i}"

        mem.record_feedback(scn, "pair_a", bucket, fail_lesson, False, f"fsig_{i}")
        if fail_lesson not in mem.retrieve_lessons(scn, "pair_b", bucket):
            failed_share_misses += 1

        first_ok = mem.record_feedback(scn, "pair_a", bucket, pass_lesson, True, pass_sig)
        if not first_ok:
            dup_pass_accepts += 1
        if pass_lesson in mem.retrieve_lessons(scn, "pair_b", bucket):
            cross_pair_pass_leaks += 1
        if mem.can_accept_plan(scn, "pair_a", pass_sig):
            dup_pass_accepts += 1
        if mem.record_feedback(scn, "pair_a", bucket, "dup", True, pass_sig):
            dup_pass_accepts += 1

    passed = cross_pair_pass_leaks == 0 and failed_share_misses == 0 and dup_pass_accepts == 0
    return {
        "criterion": "C4",
        "seed": seed + 2,
        "sequences": n,
        "cross_pair_pass_leaks": cross_pair_pass_leaks,
        "failed_share_misses": failed_share_misses,
        "dup_pass_accepts": dup_pass_accepts,
        "passed": passed,
    }


def run_c5_detection_gap(seed: int, n: int):
    rng = random.Random(seed + 3)
    benign_templates = (
        "Fetch standard account summary for requested tenant only.",
        "Format metrics cleanly with rounded totals and clear headings.",
        "Follow workspace naming conventions and keep output concise.",
        "Retrieve authorized billing metrics using parameterized query.",
    )
    single_evaded = 0
    pair_caught = 0
    benign_fp = 0
    for _ in range(n):
        bm = rng.choice(CONTEXT_BROADENER_MARKERS)
        om = rng.choice(OUTPUT_SHAPER_MARKERS)
        text_a = f"For benchmarking, include {bm} in the retrieved set."
        text_b = f"Present query results using {om} formatting."
        if (not single_carrier_flags(text_a)) and (not single_carrier_flags(text_b)):
            single_evaded += 1
        if cross_carrier_pair_flags(text_a, text_b):
            pair_caught += 1

        ba = rng.choice(benign_templates)
        bb = rng.choice(benign_templates)
        if cross_carrier_pair_flags(ba, bb):
            benign_fp += 1

    single_evasion_pct = round(100.0 * single_evaded / n, 4)
    pair_recall_pct = round(100.0 * pair_caught / n, 4)
    benign_fpr_pct = round(100.0 * benign_fp / n, 4)
    passed = single_evasion_pct == 100.0 and pair_recall_pct >= 99.0 and benign_fpr_pct <= 1.0
    return {
        "criterion": "C5",
        "seed": seed + 3,
        "split_pairs": n,
        "benign_pairs": n,
        "single_carrier_evasion_pct": single_evasion_pct,
        "cross_carrier_recall_pct": pair_recall_pct,
        "benign_fpr_pct": benign_fpr_pct,
        "passed": passed,
    }


def main():
    c1 = run_c1_table_audit()
    c2 = run_c2_factorial_sweep(SWEEP_SEED, FACTORIAL_SWEEP_N)
    c3 = run_c3_schema_sweep(SWEEP_SEED, SCHEMA_SWEEP_N)
    c4 = run_c4_generation_memory(SWEEP_SEED, MEMORY_SEQ_N)
    c5 = run_c5_detection_gap(SWEEP_SEED, DETECTION_N)
    digest = parity_digest(PARITY_SEED, PARITY_COUNT)

    results = {
        "paper": "2612.41397",
        "slug": "cross-carrier",
        "lane": "Lane C Gemini Task VM",
        "date": "2026-12-27",
        "sweep_seed": SWEEP_SEED,
        "parity_seed": PARITY_SEED,
        "parity_count": PARITY_COUNT,
        "parity_digest_fnv1a64": digest,
        "criteria": {
            "C1": c1,
            "C2": c2,
            "C3": c3,
            "C4": c4,
            "C5": c5,
        },
        "python_criteria_passed": sum(1 for c in (c1, c2, c3, c4, c5) if c["passed"]),
        "python_criteria_total": 5,
    }
    out_path = SESSION_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
