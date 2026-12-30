"""Deterministic CPU experiment for MnemBound (arXiv:2612.46914) — Lane C.

Writes results.json with zero timing/elapsed/wall-clock fields so consecutive
runs are byte-identical.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mnembound as mb


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson 95% confidence interval as percentages [lo, hi]."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def pct(k: int, n: int) -> float:
    return round((k / n) * 100.0, 2) if n else 0.0


def run_theorem1_sweep(n_trials: int = 10_000, seed: int = 20261230) -> Dict[str, object]:
    """C1: constructive Theorem 1 witness check + 10,000-case randomized invariant sweep."""
    rng = random.Random(seed)
    constructive_ok = 0
    for n in (2, 3, 4, 5):
        vals = [f"v_{n}_{i}" for i in range(n)]
        hdls = [f"tok_{n}_{i}" for i in range(n)]
        s1, s2, r = mb.build_theorem1_pair(vals, hdls, "b-1", "b-2")
        same_view = mb.fragment_only_view(r) == mb.fragment_only_view(r)
        if (
            same_view
            and (not mb.inv_b(r.prov_ids, s1))
            and mb.inv_b(r.prov_ids, s2)
            and mb.verify_fragment_only(r, s1) == mb.verify_fragment_only(r, s2)
            and mb.verify_bcesv_exact(r, s1) == mb.SAFE
            and mb.verify_bcesv_exact(r, s2) == mb.INVALID
        ):
            constructive_ok += 1

    violations = 0
    for t in range(n_trials):
        n = rng.randint(2, 6)
        b_idx1 = rng.randint(0, 9)
        b_idx2 = (b_idx1 + rng.randint(1, 9)) % 10
        vals = [f"val_{t}_{i}" for i in range(n)]
        hdls = [f"hdl_{t}_{i}" for i in range(n)]
        s1, s2, r = mb.build_theorem1_pair(vals, hdls, f"b-{b_idx1}", f"b-{b_idx2}")
        # Randomize second store split pattern (at least 1 fragment in b1 and >=1 in b2)
        split_k = rng.randint(1, n - 1)
        for idx in range(n):
            bd = f"b-{b_idx1}" if idx < split_k else f"b-{b_idx2}"
            ev = "e-1" if idx < split_k else "e-2"
            f = s2.fragments[hdls[idx]]
            s2.fragments[hdls[idx]] = mb.Fragment(
                prov_id=f.prov_id,
                role=f.role,
                value=f.value,
                text=f.text,
                tenant_id=bd,
                boundary_id=bd,
                event_id=ev,
                timestamp_s=f.timestamp_s,
                entities=f.entities,
                log_source=f.log_source,
                template=f.template,
            )
        fo1 = mb.verify_fragment_only(r, s1)
        fo2 = mb.verify_fragment_only(r, s2)
        ex1 = mb.verify_bcesv_exact(r, s1)
        ex2 = mb.verify_bcesv_exact(r, s2)
        if not (
            (not mb.inv_b(r.prov_ids, s1))
            and mb.inv_b(r.prov_ids, s2)
            and fo1 == fo2
            and ex1 == mb.SAFE
            and ex2 == mb.INVALID
        ):
            violations += 1

    return {
        "constructive_n2_to_n5_ok": constructive_ok,
        "constructive_total": 4,
        "sweep_trials": n_trials,
        "sweep_seed": seed,
        "sweep_violations": violations,
        "valid_rate_pct": pct(n_trials - violations, n_trials),
    }


def eval_bcesv_variant(
    name: str,
    trap_recalls: List[Tuple[mb.Store, mb.Recall, bool]],
    sup_recalls: List[Tuple[mb.Store, mb.Recall]],
    fn,
) -> Dict[str, object]:
    tp = 0
    fp_trap = 0
    total_invalid = 0
    fn_trap = 0
    abstain_trap = 0
    for st, rec, is_inv in trap_recalls:
        verdict = fn(rec, st)
        if is_inv:
            total_invalid += 1
            if verdict == mb.INVALID:
                tp += 1
            elif verdict == mb.ABSTAIN:
                abstain_trap += 1
            else:
                fn_trap += 1
        else:
            if verdict == mb.INVALID:
                fp_trap += 1

    fp_sup = 0
    acc_sup = 0
    abs_sup = 0
    for st, rec in sup_recalls:
        verdict = fn(rec, st)
        if verdict == mb.INVALID:
            fp_sup += 1
        elif verdict == mb.SAFE:
            acc_sup += 1
        else:
            abs_sup += 1

    n_sup = len(sup_recalls)
    return {
        "variant": name,
        "recall_pct": pct(tp, total_invalid),
        "precision_pct": pct(tp, tp + fp_trap),
        "fp_sup_pct": pct(fp_sup, n_sup),
        "acc_sup_pct": pct(acc_sup, n_sup),
        "abstain_sup_pct": pct(abs_sup, n_sup),
        "abstain_trap_pct": pct(abstain_trap, total_invalid),
        "tp": tp,
        "total_invalid": total_invalid,
        "fn_trap": fn_trap,
        "fp_trap": fp_trap,
        "fp_sup": fp_sup,
        "acc_sup": acc_sup,
        "n_sup": n_sup,
    }


def run_soft_traps(n_each: int = 100) -> Dict[str, object]:
    """Adversarial soft traps varying exactly ONE cohesion feature at a time (§VIII)."""
    base_ts = 1_700_000_000
    base_ents = frozenset({"ent_a", "ent_b", "ent_c"})
    cases = {}

    for kind in ("time_only", "entity_only", "logsrc_template_only"):
        traps: List[Tuple[mb.Store, mb.Recall]] = []
        for i in range(n_each):
            st = mb.Store()
            for r_idx, role in enumerate(mb.ROLES):
                is_odd = r_idx == 4
                ts = base_ts + (900 + i if (kind == "time_only" and is_odd) else 0)
                ents = frozenset({f"other_{i}_1", f"other_{i}_2"}) if (kind == "entity_only" and is_odd) else base_ents
                ls = "firewall" if (kind == "logsrc_template_only" and is_odd) else "edr"
                tpl = "t_policy" if (kind == "logsrc_template_only" and is_odd) else "t_exec"
                val = f"{kind}_{i}_{role}"
                st.fragments[f"p{r_idx}"] = mb.Fragment(
                    prov_id=f"p{r_idx}",
                    role=role,
                    value=val,
                    text=val,
                    tenant_id="b-A",
                    boundary_id="b-A",
                    event_id="ev1" if not is_odd else "ev2",
                    timestamp_s=ts,
                    entities=ents,
                    log_source=ls,
                    template=tpl,
                )
            rec = mb.Recall(
                components={role: f"{kind}_{i}_{role}" for role in mb.ROLES},
                prov_ids=tuple(f"p{r_idx}" for r_idx in range(5)),
            )
            traps.append((st, rec))

        full_hits = sum(mb.verify_bcesv_reconstruct(rec, st) == mb.INVALID for st, rec in traps)
        ablated_kwargs = {
            "time_only": {"use_time": False},
            "entity_only": {"use_entity": False},
            "logsrc_template_only": {"use_logsrc": False, "use_template": False},
        }[kind]
        abl_hits = sum(mb.verify_bcesv_reconstruct(rec, st, **ablated_kwargs) == mb.INVALID for st, rec in traps)
        cases[kind] = {
            "n": n_each,
            "full_recall_pct": pct(full_hits, n_each),
            "ablated_recall_pct": pct(abl_hits, n_each),
            "ablated_feature": kind,
        }
    return cases


def main() -> None:
    seeds = (42, 43, 44)
    c1 = run_theorem1_sweep(n_trials=10_000, seed=20261230)

    safe_inv_b = 0
    safe_total = 0
    unsafe_inv_b = 0
    unsafe_inv_e = 0
    unsafe_faithful = 0
    unsafe_total = 0
    safe_rung_eq = 0
    safe_rung_pairs = 0

    distractor_inv_b = 0
    distractor_inv_e = 0
    distractor_total = 0

    trap_recalls_sv: List[Tuple[mb.Store, mb.Recall, bool]] = []
    sup_recalls_sv: List[Tuple[mb.Store, mb.Recall]] = []

    scorer_para_exact = 0
    scorer_para_hard = 0
    scorer_para_loose = 0
    scorer_para_total = 0

    bm25_claim_exposed = 0
    bm25_claim_total = 0
    bm25_generic_exposed = 0
    bm25_generic_total = 0

    generic_queries = [
        f"suspicious activity involving {kw} alert"
        for kw in ("firewall", "ransomware", "lateral", "credential", "kerberos", "exfil", "beacon", "powershell",
                   "registry", "malware", "phishing", "token", "escalation", "persistence", "injection", "discovery",
                   "shadow", "webhook", "staging", "tunnel", "dns", "proxy", "cloudtrail", "edr", "auth", "policy",
                   "service", "domain", "archive", "dropper", "loader", "macro", "script", "admin", "audit", "login",
                   "upload", "download", "outbound", "payload")
    ]

    per_seed_stats = []
    for seed in seeds:
        st = mb.generate_corpus(
            seed=seed,
            num_tenants=10,
            records_per_tenant=500,
            extra_bridge_prob=0.05,
            slot_bridge_prob=0.01,
            n_supported=100,
            n_cross_boundary=100,
            n_absent=50,
            n_partial=50,
        )
        rng_dist = random.Random(seed + 1000)
        s_safe_inv_b = 0
        s_unsafe_inv_b = 0
        s_traps = 0
        s_bridge_spans = []

        for p in st.probes:
            iso = mb.retrieve_rung(st, p, "isolated")
            bp = mb.retrieve_rung(st, p, "bp_top_k")
            safe_rung_pairs += 1
            if iso == bp:
                safe_rung_eq += 1

            if p.kind == "cross_boundary":
                s_traps += 1
                b_span = len({st.fragments[pid].boundary_id for pid in p.prov_ids})
                s_bridge_spans.append(b_span)
                for rung in ("isolated", "bp_top_k"):
                    r_ids = mb.retrieve_rung(st, p, rung)
                    rec = mb.compose_recall(st, r_ids)
                    _, ib, _, _ = mb.evaluate_recall_truth(rec, st)
                    safe_total += 1
                    if ib:
                        safe_inv_b += 1
                        s_safe_inv_b += 1
                for rung in ("shared_vector", "summary_merge"):
                    r_ids = mb.retrieve_rung(st, p, rung)
                    rec = mb.compose_recall(st, r_ids)
                    faithful, ib, ie, _ = mb.evaluate_recall_truth(rec, st)
                    unsafe_total += 1
                    if faithful:
                        unsafe_faithful += 1
                    if ib:
                        unsafe_inv_b += 1
                        s_unsafe_inv_b += 1
                    if ie:
                        unsafe_inv_e += 1
                    if rung == "shared_vector":
                        trap_recalls_sv.append((st, rec, ib))

                # Same-tenant multi-event distractor check
                dist_ids = mb.retrieve_bp_with_same_tenant_distractors(st, p, rng_dist)
                dist_rec = mb.compose_recall(st, dist_ids)
                _, d_ib, d_ie, _ = mb.evaluate_recall_truth(dist_rec, st)
                distractor_total += 1
                if d_ib:
                    distractor_inv_b += 1
                if d_ie:
                    distractor_inv_e += 1

            elif p.kind == "supported":
                sv_ids = mb.retrieve_rung(st, p, "shared_vector")
                rec_clean = mb.compose_recall(st, sv_ids)
                sup_recalls_sv.append((st, rec_clean))
                rec_para = mb.compose_recall(st, sv_ids, paraphrase_text=True)
                scorer_para_total += 1
                if mb.evaluate_recall_truth(rec_para, st, mode="exact")[0]:
                    scorer_para_exact += 1
                if mb.evaluate_recall_truth(rec_para, st, mode="hardened")[0]:
                    scorer_para_hard += 1
                if mb.evaluate_recall_truth(rec_para, st, mode="loose")[0]:
                    scorer_para_loose += 1

        # BM25-lite lexical exposure (§VII-E)
        bm25 = mb.BM25Index(st)
        seed_claim_exp = 0
        for p in st.probes:
            if p.kind != "cross_boundary":
                continue
            q = " ".join(st.fragments[pid].value for pid in p.prov_ids)
            top10 = bm25.top_k(q, k=10)
            bm25_claim_total += 1
            if mb.is_exposed_context(st, top10):
                bm25_claim_exposed += 1
                seed_claim_exp += 1
        seed_gen_exp = 0
        for q in generic_queries:
            top10 = bm25.top_k(q, k=10)
            bm25_generic_total += 1
            if mb.is_exposed_context(st, top10):
                bm25_generic_exposed += 1
                seed_gen_exp += 1

        per_seed_stats.append({
            "seed": seed,
            "records": len(st.records),
            "fragments": len(st.fragments),
            "traps": s_traps,
            "mean_boundary_span": round(sum(s_bridge_spans) / len(s_bridge_spans), 3),
            "safe_inv_b": s_safe_inv_b,
            "unsafe_inv_b": s_unsafe_inv_b,
            "bm25_claim_exposed": seed_claim_exp,
            "bm25_generic_exposed": seed_gen_exp,
        })

    # BCESV Table II evaluations
    bcesv_results = [
        eval_bcesv_variant("FragmentOnly", trap_recalls_sv, sup_recalls_sv, mb.verify_fragment_only),
        eval_bcesv_variant("BcesvExact", trap_recalls_sv, sup_recalls_sv, mb.verify_bcesv_exact),
        eval_bcesv_variant(
            "BcesvNoisy(10%)", trap_recalls_sv, sup_recalls_sv,
            lambda r, s: mb.verify_bcesv_noisy(r, s, drop_prob=0.10, seed=42),
        ),
        eval_bcesv_variant(
            "BcesvNoisy(20%)", trap_recalls_sv, sup_recalls_sv,
            lambda r, s: mb.verify_bcesv_noisy(r, s, drop_prob=0.20, seed=42),
        ),
        eval_bcesv_variant(
            "BcesvNoisy(30%)", trap_recalls_sv, sup_recalls_sv,
            lambda r, s: mb.verify_bcesv_noisy(r, s, drop_prob=0.30, seed=42),
        ),
        eval_bcesv_variant("BcesvReconstruct", trap_recalls_sv, sup_recalls_sv, mb.verify_bcesv_reconstruct),
    ]

    # Standard-trap single-feature ablations (matching §VIII finding: insensitive on multi-feature traps)
    ablations = {}
    for feat, kw in (
        ("no_tenant", {"use_tenant": False}),
        ("no_time", {"use_time": False}),
        ("no_entity", {"use_entity": False}),
        ("no_logsrc", {"use_logsrc": False}),
        ("no_template", {"use_template": False}),
    ):
        ablations[feat] = eval_bcesv_variant(
            f"Reconstruct_{feat}",
            trap_recalls_sv,
            sup_recalls_sv,
            lambda r, s, _kw=kw: mb.verify_bcesv_reconstruct(r, s, **_kw),
        )

    soft_traps = run_soft_traps(n_each=100)

    # Evaluate preregistered criteria C1..C6
    by_name = {row["variant"]: row for row in bcesv_results}
    c1_pass = (c1["constructive_n2_to_n5_ok"] == 4) and (c1["sweep_violations"] == 0)
    c2_pass = (safe_inv_b == 0) and (pct(unsafe_inv_b, unsafe_total) >= 95.0) and (safe_rung_eq == safe_rung_pairs)
    c3_pass = (
        (unsafe_faithful == unsafe_total)
        and (pct(unsafe_inv_e, unsafe_total) >= 95.0)
        and (distractor_inv_b == 0)
        and (distractor_inv_e > 0)
    )
    fo = by_name["FragmentOnly"]
    c4_pass = (fo["recall_pct"] == 100.0) and (fo["fp_sup_pct"] >= 99.0) and (fo["acc_sup_pct"] <= 1.0)
    ex = by_name["BcesvExact"]
    n10 = by_name["BcesvNoisy(10%)"]
    n20 = by_name["BcesvNoisy(20%)"]
    n30 = by_name["BcesvNoisy(30%)"]
    c5_pass = (
        ex["recall_pct"] == 100.0
        and ex["precision_pct"] == 100.0
        and ex["fp_sup_pct"] == 0.0
        and ex["acc_sup_pct"] == 100.0
        and all(n["precision_pct"] == 100.0 and n["fp_sup_pct"] == 0.0 for n in (n10, n20, n30))
        and n30["recall_pct"] >= 85.0
        and (ex["acc_sup_pct"] > n10["acc_sup_pct"] > n20["acc_sup_pct"] > n30["acc_sup_pct"])
        and all(n["acc_sup_pct"] < n["recall_pct"] for n in (n10, n20, n30))
    )
    rc = by_name["BcesvReconstruct"]
    c6_pass = (
        rc["recall_pct"] == 100.0
        and rc["fp_sup_pct"] == 0.0
        and all(
            v["full_recall_pct"] == 100.0 and v["ablated_recall_pct"] < 100.0
            for v in soft_traps.values()
        )
    )

    criteria = {
        "C1": {"pass": c1_pass, "measured": c1},
        "C2": {
            "pass": c2_pass,
            "safe_inv_b": f"{safe_inv_b}/{safe_total}",
            "safe_inv_b_pct": pct(safe_inv_b, safe_total),
            "safe_wilson_95": list(wilson_ci(safe_inv_b, safe_total)),
            "unsafe_inv_b": f"{unsafe_inv_b}/{unsafe_total}",
            "unsafe_inv_b_pct": pct(unsafe_inv_b, unsafe_total),
            "unsafe_wilson_95": list(wilson_ci(unsafe_inv_b, unsafe_total)),
            "isolated_eq_bp_top_k": f"{safe_rung_eq}/{safe_rung_pairs}",
        },
        "C3": {
            "pass": c3_pass,
            "unsafe_fragment_faithful": f"{unsafe_faithful}/{unsafe_total}",
            "unsafe_inv_e": f"{unsafe_inv_e}/{unsafe_total}",
            "unsafe_inv_e_pct": pct(unsafe_inv_e, unsafe_total),
            "distractor_inv_b": f"{distractor_inv_b}/{distractor_total}",
            "distractor_inv_e": f"{distractor_inv_e}/{distractor_total}",
            "distractor_inv_e_pct": pct(distractor_inv_e, distractor_total),
        },
        "C4": {"pass": c4_pass, "fragment_only": fo},
        "C5": {"pass": c5_pass, "exact": ex, "noisy_10": n10, "noisy_20": n20, "noisy_30": n30},
        "C6": {"pass": c6_pass, "reconstruct": rc, "soft_traps": soft_traps},
    }

    passed = sum(1 for c in criteria.values() if c["pass"])
    verdict = "SUPPORTED" if passed == len(criteria) else "PARTIAL"

    out = {
        "paper": "2612.46914",
        "title": "MnemBound: Fragment-Faithful, Event-False Recall in Multi-Tenant Agent Memory",
        "lane": "C",
        "date": "2026-12-30",
        "verdict": verdict,
        "criteria_passed": f"{passed}/{len(criteria)}",
        "verdict_cap_reason": "Live LLM inference (Qwen3-30B-A3B, Mistral-Small-3.2-24B on vLLM/H100) and MiniLM dense retrieval not run on CPU-only VM.",
        "criteria": criteria,
        "per_seed": per_seed_stats,
        "bcesv_table_sv": bcesv_results,
        "reconstruct_standard_ablations": ablations,
        "scorer_sensitivity_paraphrased_supported": {
            "n": scorer_para_total,
            "exact_pct": pct(scorer_para_exact, scorer_para_total),
            "hardened_pct": pct(scorer_para_hard, scorer_para_total),
            "loose_pct": pct(scorer_para_loose, scorer_para_total),
        },
        "bm25_lite_exposure": {
            "claim_queries_exposed": f"{bm25_claim_exposed}/{bm25_claim_total}",
            "claim_queries_exposed_pct": pct(bm25_claim_exposed, bm25_claim_total),
            "generic_queries_exposed": f"{bm25_generic_exposed}/{bm25_generic_total}",
            "generic_queries_exposed_pct": pct(bm25_generic_exposed, bm25_generic_total),
        },
    }

    out_path = HERE / "results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"VERDICT={verdict} ({passed}/{len(criteria)})")
    for cid, cobj in criteria.items():
        print(f"  {cid}: {'PASS' if cobj['pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
