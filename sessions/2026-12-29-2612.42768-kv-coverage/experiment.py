#!/usr/bin/env python3
"""Deterministic CPU experiment for arXiv:2612.42768 ("Coverage, Not Ranking").

Outputs byte-identical results.json (zero timing/elapsed fields).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arxiv_lab.agent.kv_coverage import (
    POLICIES,
    SplitMix64,
    generate_token_dataset,
    parity_digest,
    residualize_quadratic,
    simulate_cache_policy,
    spearman_rho,
)

MASTER_SEED = 20261229


def run_confounding_study(seed: int) -> Dict[str, object]:
    """Canonical 200-prompt * 128-token = 25,600-token dwell-confounding study (Table 1 analog)."""
    records = generate_token_dataset(n_tokens=25600, seed=seed, dwell_skew=1.0, signal_noise=0.55)
    dwell = [r.dwell for r in records]
    drift = [r.drift for r in records]
    entropy = [r.entropy for r in records]
    confidence = [r.confidence for r in records]
    margin = [r.margin for r in records]
    d_i = [r.d_i for r in records]

    dwell_rho = spearman_rho(dwell, drift)
    drift_res = residualize_quadratic(drift, dwell)

    def pair_metrics(feat: List[float]) -> Dict[str, float]:
        raw = spearman_rho(feat, drift)
        feat_res = residualize_quadratic(feat, dwell)
        res = spearman_rho(feat_res, drift_res)
        loss_pct = (1.0 - abs(res) / abs(raw)) * 100.0 if abs(raw) > 1e-12 else 0.0
        return {
            "raw_rho": round(raw, 4),
            "residual_rho": round(res, 4),
            "abs_loss_pct": round(loss_pct, 2),
        }

    return {
        "n_tokens": len(records),
        "dwell_rho": round(dwell_rho, 4),
        "entropy": pair_metrics(entropy),
        "confidence": pair_metrics(confidence),
        "margin": pair_metrics(margin),
        "d_i": pair_metrics(d_i),
    }


def run_policy_study(
    n_prompts: int = 200,
    n_entries: int = 32,
    horizon: int = 67,
    budget_frac: float = 0.5,
    base_seed: int = MASTER_SEED + 100,
) -> Dict[str, object]:
    """Canonical policy simulation across 200 prompts (Tables 5 & 6 analog)."""
    budget_k = max(1, min(n_entries - 1, int(round(n_entries * budget_frac))))
    by_policy: Dict[str, List[Dict[str, float]]] = {p: [] for p in POLICIES}

    for i in range(n_prompts):
        pseed = base_seed + i * 97
        for pol in POLICIES:
            m = simulate_cache_policy(
                policy=pol,
                n_entries=n_entries,
                horizon=horizon,
                budget_k=budget_k,
                seed=pseed,
            )
            by_policy[pol].append(
                {
                    "agreement": m.agreement,
                    "mean_gap": m.mean_gap,
                    "worst_gap": m.worst_gap,
                    "gini": m.gini,
                    "budget_exact": 1.0 if m.budget_exact else 0.0,
                }
            )

    summary: Dict[str, Dict[str, float]] = {}
    rand_ag = [r["agreement"] for r in by_policy["random"]]
    rand_mean = sum(rand_ag) / n_prompts

    for pol in POLICIES:
        rows = by_policy[pol]
        ag = sum(r["agreement"] for r in rows) / n_prompts
        mg = sum(r["mean_gap"] for r in rows) / n_prompts
        wg = sum(r["worst_gap"] for r in rows) / n_prompts
        gn = sum(r["gini"] for r in rows) / n_prompts
        summary[pol] = {
            "agreement": round(ag, 4),
            "delta_vs_random": round(ag - rand_mean, 4),
            "mean_gap": round(mg, 4),
            "worst_gap": round(wg, 4),
            "gini": round(gn, 4),
            "budget_exact_rate": round(sum(r["budget_exact"] for r in rows) / n_prompts, 4),
        }

    # Check static invariance across entropy, d_i, oracle_static
    statics = ("entropy", "d_i", "oracle_static")
    max_static_diff = 0.0
    for key in ("mean_gap", "worst_gap", "gini"):
        vals = [sum(r[key] for r in by_policy[p]) / n_prompts for p in statics]
        max_static_diff = max(max_static_diff, max(vals) - min(vals))

    # Spearman correlation between worst gap and agreement across 6 canonical policies
    six = ("rotate", "d_i_rotate", "random", "entropy", "d_i", "oracle_static")
    wg_vec = [summary[p]["worst_gap"] for p in six]
    ag_vec = [summary[p]["agreement"] for p in six]
    starvation_agreement_rho = spearman_rho(wg_vec, ag_vec)

    return {
        "n_prompts": n_prompts,
        "n_entries": n_entries,
        "horizon": horizon,
        "budget_frac": budget_frac,
        "budget_k": budget_k,
        "policies": summary,
        "static_max_profile_diff": max_static_diff,
        "starvation_agreement_rho": round(starvation_agreement_rho, 4),
    }


def run_budget_grid() -> List[Dict[str, object]]:
    """Budget ladder sweep matching paper Table 2 budgets."""
    budgets = [0.05, 0.10, 0.15, 0.25, 0.50, 0.75]
    out: List[Dict[str, object]] = []
    for b in budgets:
        res = run_policy_study(
            n_prompts=60,
            n_entries=32,
            horizon=64,
            budget_frac=b,
            base_seed=MASTER_SEED + int(b * 10000),
        )
        pols = res["policies"]
        out.append(
            {
                "budget_frac": b,
                "budget_k": res["budget_k"],
                "rotate_agreement": pols["rotate"]["agreement"],
                "random_agreement": pols["random"]["agreement"],
                "oracle_static_agreement": pols["oracle_static"]["agreement"],
                "oracle_static_minus_rotate": round(
                    pols["oracle_static"]["agreement"] - pols["rotate"]["agreement"], 4
                ),
                "d_i_rotate_worst_gap": pols["d_i_rotate"]["worst_gap"],
                "rotate_worst_gap": pols["rotate"]["worst_gap"],
            }
        )
    return out


def run_horizon_scaling() -> List[Dict[str, object]]:
    """Starvation gap scaling across horizons T in {16, 32, 64, 128, 256}."""
    horizons = [16, 32, 64, 128, 256]
    out: List[Dict[str, object]] = []
    for h in horizons:
        r_rot = simulate_cache_policy("rotate", 32, h, 16, MASTER_SEED + h)
        r_dir = simulate_cache_policy("d_i_rotate", 32, h, 16, MASTER_SEED + h)
        r_rnd = simulate_cache_policy("random", 32, h, 16, MASTER_SEED + h)
        r_sta = simulate_cache_policy("oracle_static", 32, h, 16, MASTER_SEED + h)
        out.append(
            {
                "horizon": h,
                "rotate_worst_gap": r_rot.worst_gap,
                "d_i_rotate_worst_gap": r_dir.worst_gap,
                "random_worst_gap": r_rnd.worst_gap,
                "oracle_static_worst_gap": r_sta.worst_gap,
                "ratio_d_i_rotate_to_rotate": round(r_dir.worst_gap / max(1.0, r_rot.worst_gap), 4),
            }
        )
    return out


def run_dwell_skew_and_noise_grids() -> Dict[str, List[Dict[str, float]]]:
    """Sweeps over dwell-distribution skew and signal-noise levels."""
    skew_rows: List[Dict[str, float]] = []
    for skew in (0.5, 1.0, 1.5, 2.0):
        recs = generate_token_dataset(4000, seed=MASTER_SEED + int(skew * 100), dwell_skew=skew, signal_noise=0.55)
        e = [r.dwell for r in recs]
        d = [r.drift for r in recs]
        ent = [r.entropy for r in recs]
        di = [r.d_i for r in recs]
        d_res = residualize_quadratic(d, e)
        ent_raw = spearman_rho(ent, d)
        ent_res = spearman_rho(residualize_quadratic(ent, e), d_res)
        di_raw = spearman_rho(di, d)
        di_res = spearman_rho(residualize_quadratic(di, e), d_res)
        skew_rows.append(
            {
                "dwell_skew": skew,
                "dwell_rho": round(spearman_rho(e, d), 4),
                "entropy_raw": round(ent_raw, 4),
                "entropy_res": round(ent_res, 4),
                "entropy_loss_pct": round((1.0 - abs(ent_res) / max(1e-12, abs(ent_raw))) * 100.0, 2),
                "d_i_raw": round(di_raw, 4),
                "d_i_res": round(di_res, 4),
            }
        )

    noise_rows: List[Dict[str, float]] = []
    for noise in (0.1, 0.3, 0.55, 1.0):
        recs = generate_token_dataset(4000, seed=MASTER_SEED + int(noise * 1000), dwell_skew=1.0, signal_noise=noise)
        e = [r.dwell for r in recs]
        d = [r.drift for r in recs]
        ent = [r.entropy for r in recs]
        d_res = residualize_quadratic(d, e)
        ent_raw = spearman_rho(ent, d)
        ent_res = spearman_rho(residualize_quadratic(ent, e), d_res)
        noise_rows.append(
            {
                "signal_noise": noise,
                "entropy_raw": round(ent_raw, 4),
                "entropy_res": round(ent_res, 4),
                "entropy_loss_pct": round((1.0 - abs(ent_res) / max(1e-12, abs(ent_raw))) * 100.0, 2),
            }
        )

    return {"dwell_skew_grid": skew_rows, "signal_noise_grid": noise_rows}


def run_adversarial_study() -> Dict[str, object]:
    """Adversarial heavy-tailed drift distribution stress test."""
    recs = generate_token_dataset(8000, seed=MASTER_SEED + 7777, adversarial_mode=True)
    e = [r.dwell for r in recs]
    d = [r.drift for r in recs]
    ent = [r.entropy for r in recs]
    di = [r.d_i for r in recs]
    d_res = residualize_quadratic(d, e)
    ent_raw = spearman_rho(ent, d)
    ent_res = spearman_rho(residualize_quadratic(ent, e), d_res)
    di_raw = spearman_rho(di, d)
    di_res = spearman_rho(residualize_quadratic(di, e), d_res)

    rot = simulate_cache_policy("rotate", 32, 64, 16, MASTER_SEED + 7777, adversarial=True)
    rnd = simulate_cache_policy("random", 32, 64, 16, MASTER_SEED + 7777, adversarial=True)
    ora = simulate_cache_policy("oracle_static", 32, 64, 16, MASTER_SEED + 7777, adversarial=True)
    return {
        "dwell_rho": round(spearman_rho(e, d), 4),
        "entropy_raw": round(ent_raw, 4),
        "entropy_res": round(ent_res, 4),
        "d_i_raw": round(di_raw, 4),
        "d_i_res": round(di_res, 4),
        "rotate_agreement": round(rot.agreement, 4),
        "random_agreement": round(rnd.agreement, 4),
        "oracle_static_agreement": round(ora.agreement, 4),
        "oracle_static_minus_random": round(ora.agreement - rnd.agreement, 4),
    }


def run_invariant_sweep(n_cases: int = 12000, seed: int = MASTER_SEED + 99999) -> Dict[str, object]:
    """Randomized invariant sweep over (N, T, k, seed) checking 4 structural invariants."""
    rng = SplitMix64(seed)
    violations = 0
    budget_failures = 0
    static_starve_failures = 0
    rotate_bound_failures = 0
    gini_order_failures = 0

    for i in range(n_cases):
        n_entries = 4 + rng.next_usize(29)       # 4..32
        horizon = 8 + rng.next_usize(57)         # 8..64
        budget_k = 1 + rng.next_usize(n_entries - 1)  # 1..N-1
        case_seed = seed + i * 17

        m_rot = simulate_cache_policy("rotate", n_entries, horizon, budget_k, case_seed)
        m_sta = simulate_cache_policy("oracle_static", n_entries, horizon, budget_k, case_seed)

        if not (m_rot.budget_exact and m_sta.budget_exact):
            budget_failures += 1
            violations += 1
        if abs(m_sta.worst_gap - float(horizon)) > 1e-9:
            static_starve_failures += 1
            violations += 1
        rot_bound = float(math.ceil(n_entries / budget_k))
        if m_rot.worst_gap > rot_bound + 1e-9:
            rotate_bound_failures += 1
            violations += 1
        if m_rot.gini > m_sta.gini + 1e-9:
            gini_order_failures += 1
            violations += 1

    return {
        "n_cases": n_cases,
        "violations": violations,
        "budget_failures": budget_failures,
        "static_starve_failures": static_starve_failures,
        "rotate_bound_failures": rotate_bound_failures,
        "gini_order_failures": gini_order_failures,
    }


def main() -> None:
    conf = run_confounding_study(MASTER_SEED)
    pol = run_policy_study()
    budget_grid = run_budget_grid()
    horizon_grid = run_horizon_scaling()
    grids = run_dwell_skew_and_noise_grids()
    adv = run_adversarial_study()
    inv = run_invariant_sweep(12000)
    digest = parity_digest(2000, 261242768)

    pols = pol["policies"]
    c1_pass = (
        conf["dwell_rho"] >= 0.55
        and conf["entropy"]["abs_loss_pct"] >= 65.0
        and conf["d_i"]["abs_loss_pct"] <= 15.0
    )
    c2_pass = all(pols[p]["delta_vs_random"] <= -0.05 for p in ("entropy", "d_i", "oracle_static"))
    c3_pass = (
        all(pols[p]["delta_vs_random"] >= -0.03 for p in ("rotate", "oracle_dynamic", "d_i_rotate"))
        and all(pols["rotate"]["agreement"] - pols[p]["agreement"] >= 0.05 for p in ("entropy", "d_i", "oracle_static"))
    )
    h64 = [r for r in horizon_grid if r["horizon"] == 64][0]
    c4_pass = (
        all(abs(r["oracle_static_worst_gap"] - r["horizon"]) < 1e-9 for r in horizon_grid)
        and all(r["rotate_worst_gap"] <= 3.0 for r in horizon_grid)
        and h64["ratio_d_i_rotate_to_rotate"] >= 1.5
    )
    c5_pass = pol["static_max_profile_diff"] <= 1e-9 and pol["starvation_agreement_rho"] <= -0.75
    c6_pass = inv["violations"] == 0 and inv["n_cases"] >= 10000

    criteria = {
        "C1_dwell_confounding": c1_pass,
        "C2_static_loses_to_random": c2_pass,
        "C3_time_varying_beats_static": c3_pass,
        "C4_starvation_horizon_scaling": c4_pass,
        "C5_static_invariance_and_corr": c5_pass,
        "C6_invariant_sweep_12k": c6_pass,
    }
    passed = sum(1 for v in criteria.values() if v)
    verdict = "SUPPORTED" if passed == len(criteria) else ("PARTIAL" if passed >= 4 else "NEGATIVE")

    results = {
        "paper": "2612.42768",
        "title": "Coverage, Not Ranking: Re-examining KV-Staleness Signals for Block-Diffusion Language Models",
        "lane": "Lane C — Gemini Task (cyc236ha)",
        "seed": MASTER_SEED,
        "verdict": verdict,
        "criteria_passed": f"{passed}/{len(criteria)}",
        "criteria": criteria,
        "confounding": conf,
        "policy_study": pol,
        "budget_grid": budget_grid,
        "horizon_scaling": horizon_grid,
        "dwell_skew_grid": grids["dwell_skew_grid"],
        "signal_noise_grid": grids["signal_noise_grid"],
        "adversarial": adv,
        "invariant_sweep": inv,
        "parity_digest_2000": digest,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"verdict={verdict} criteria={passed}/{len(criteria)} parity_digest={digest}")
    print(json.dumps(criteria, indent=2))


if __name__ == "__main__":
    main()
