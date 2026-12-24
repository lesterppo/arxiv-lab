#!/usr/bin/env python3
"""Registered exact-mechanism experiment for arXiv:2612.39085.

Runs the preregistered grid (see PREREG.md), evaluates criteria C1-C4 exactly,
runs a seeded Monte Carlo check (C5), compares against the Rust binary (C6),
prints PASS/FAIL per criterion, and writes deterministic ELAPSED-FREE
results.json (no timestamps, no durations).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from mechanism import (
    POLICIES,
    DEFAULT_GRID_KS,
    DEFAULT_GRID_NS,
    DEFAULT_GRID_TS,
    d_distribution,
    default_grid,
    delete_split,
    expected_distinct,
    frac_str,
    leakage_bits,
    log2_comb,
)

HERE = Path(__file__).resolve().parent
RESULTS_PATH = HERE / "results.json"
RUST_BIN_CANDIDATES = (
    HERE / "rust" / "target" / "release" / "arxiv39085",
    HERE / "rust" / "target" / "debug" / "arxiv39085",
)

MC_CONFIG = (20, 5, 15)  # (N, k, T)
MC_TRIALS = 300_000      # >= 200k as preregistered
MC_SEED = 39085


def build_rows():
    rows = []
    for N, k, T in default_grid():
        policies = {}
        for pol in POLICIES:
            ed = expected_distinct(pol, N, k, T)
            lb = leakage_bits(pol, N, k, T)
            policies[pol] = {
                "expected_distinct": frac_str(ed),
                "leakage_bits": lb,
            }
        rows.append({"N": N, "k": k, "T": T, "policies": policies})
    return rows


def _welford_update(count, mean, m2, x):
    count += 1
    delta = x - mean
    mean += delta / count
    delta2 = x - mean
    m2 += delta * delta2
    return count, mean, m2


def monte_carlo_policy(N, k, T, policy, trials, seed):
    """Simulate the exact mechanism and estimate E[d] and leakage I(S; A)."""
    import random

    rng = random.Random(seed)
    h_prior = log2_comb(N, k)
    g_by_d = [h_prior - log2_comb(N - d, k - d) for d in range(1, min(k, T) + 1)]
    first, second = delete_split(T)

    n_d = 0
    mean_d = 0.0
    m2_d = 0.0
    n_g = 0
    mean_g = 0.0
    m2_g = 0.0

    sample = rng.sample
    randrange = rng.randrange
    for _ in range(trials):
        S = sample(range(N), k)
        if policy in ("KEEP", "SEED"):
            d = 1
            # Touch the pick so the simulation is faithful, but d is deterministic.
            _ = S[randrange(k)]
        elif policy == "DELETE":
            x1 = S[randrange(k)]
            if second == 0:
                d = 1
            else:
                x2 = S[randrange(k)]
                d = 1 if x2 == x1 else 2
        elif policy == "NOMEM":
            seen = set()
            for _s in range(T):
                seen.add(S[randrange(k)])
            d = len(seen)
        else:
            raise ValueError(policy)
        g = g_by_d[d - 1]
        n_d, mean_d, m2_d = _welford_update(n_d, mean_d, m2_d, float(d))
        n_g, mean_g, m2_g = _welford_update(n_g, mean_g, m2_g, g)

    se_d = math.sqrt(m2_d / (n_d - 1) / n_d) if n_d > 1 else 0.0
    se_g = math.sqrt(m2_g / (n_g - 1) / n_g) if n_g > 1 else 0.0

    exact_d = float(expected_distinct(policy, N, k, T))
    exact_l = leakage_bits(policy, N, k, T)

    diff_d = abs(mean_d - exact_d)
    diff_l = abs(mean_g - exact_l)
    ok_d = (diff_d <= 3.0 * se_d + 1e-15) and (diff_d <= 0.01)
    ok_l = (diff_l <= 3.0 * se_g + 1e-15) and (diff_l <= 0.01)
    return {
        "policy": policy,
        "trials": trials,
        "seed": seed,
        "exact_expected_distinct": exact_d,
        "mc_expected_distinct": mean_d,
        "se_expected_distinct": se_d,
        "abs_diff_expected_distinct": diff_d,
        "within_3se_expected_distinct": ok_d,
        "exact_leakage_bits": exact_l,
        "mc_leakage_bits": mean_g,
        "se_leakage_bits": se_g,
        "abs_diff_leakage_bits": diff_l,
        "within_3se_leakage_bits": ok_l,
        "pass": bool(ok_d and ok_l),
    }


def run_monte_carlo():
    N, k, T = MC_CONFIG
    per_policy = [
        monte_carlo_policy(N, k, T, pol, MC_TRIALS, MC_SEED)
        for pol in POLICIES
    ]
    return {
        "config": {"N": N, "k": k, "T": T},
        "trials": MC_TRIALS,
        "seed": MC_SEED,
        "criteria": "abs(MC - exact) <= 3*SE and <= 0.01 bits (E[distinct] and leakage)",
        "policies": per_policy,
        "pass": all(p["pass"] for p in per_policy),
    }


def find_rust_binary():
    env_bin = os.environ.get("RUST_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for cand in RUST_BIN_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def run_parity(py_rows):
    bin_path = find_rust_binary()
    if bin_path is None:
        return {
            "pass": False,
            "reason": "Rust binary not found; run `cargo build --release` in rust/",
            "binary": None,
            "max_abs_diff_leakage_bits": None,
            "exact_rational_mismatches": None,
        }
    proc = subprocess.run(
        [str(bin_path)], capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        return {
            "pass": False,
            "reason": f"Rust binary exited {proc.returncode}: {proc.stderr.strip()[:400]}",
            "binary": str(bin_path.relative_to(HERE)),
            "max_abs_diff_leakage_bits": None,
            "exact_rational_mismatches": None,
        }
    try:
        rust_data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {
            "pass": False,
            "reason": f"Rust binary did not emit valid JSON: {exc}",
            "binary": str(bin_path.relative_to(HERE)),
            "max_abs_diff_leakage_bits": None,
            "exact_rational_mismatches": None,
        }
    rust_rows = rust_data.get("rows", [])
    if len(rust_rows) != len(py_rows):
        return {
            "pass": False,
            "reason": f"row count mismatch: rust={len(rust_rows)} python={len(py_rows)}",
            "binary": str(bin_path.relative_to(HERE)),
            "max_abs_diff_leakage_bits": None,
            "exact_rational_mismatches": None,
        }
    max_abs_diff = 0.0
    rational_mismatches = []
    leakage_mismatches = []
    for prow, rrow in zip(py_rows, rust_rows):
        key = (prow["N"], prow["k"], prow["T"])
        if key != (rrow.get("N"), rrow.get("k"), rrow.get("T")):
            rational_mismatches.append({"key": list(key), "reason": "grid key mismatch"})
            continue
        for pol in POLICIES:
            pdata = prow["policies"][pol]
            rdata = rrow.get("policies", {}).get(pol)
            if rdata is None:
                rational_mismatches.append({"key": list(key), "policy": pol, "reason": "missing"})
                continue
            if pdata["expected_distinct"] != rdata.get("expected_distinct"):
                rational_mismatches.append(
                    {
                        "key": list(key),
                        "policy": pol,
                        "python": pdata["expected_distinct"],
                        "rust": rdata.get("expected_distinct"),
                    }
                )
            rleak = rdata.get("leakage_bits")
            if rleak is None or not isinstance(rleak, (int, float)) or not math.isfinite(rleak):
                leakage_mismatches.append({"key": list(key), "policy": pol, "rust": rleak})
                continue
            diff = abs(pdata["leakage_bits"] - float(rleak))
            if diff > max_abs_diff:
                max_abs_diff = diff
            if diff >= 1e-9:
                leakage_mismatches.append(
                    {"key": list(key), "policy": pol, "abs_diff": diff}
                )
    passed = (
        not rational_mismatches
        and not leakage_mismatches
        and max_abs_diff < 1e-9
    )
    return {
        "pass": bool(passed),
        "binary": str(bin_path.relative_to(HERE)),
        "rows_compared": len(py_rows),
        "tolerance_leakage_bits": 1e-9,
        "max_abs_diff_leakage_bits": max_abs_diff,
        "exact_rational_mismatches": rational_mismatches,
        "leakage_mismatches": leakage_mismatches,
    }


def evaluate_criteria(rows, mc, parity):
    criteria = {}

    # C1: E[distinct|KEEP] == 1 and E[distinct|SEED] == 1 exactly, all tested (N,k,T).
    c1_fail = []
    for r in rows:
        for pol in ("KEEP", "SEED"):
            val = r["policies"][pol]["expected_distinct"]
            if Fraction(val) != Fraction(1):
                c1_fail.append({"N": r["N"], "k": r["k"], "T": r["T"], "policy": pol, "value": val})
    criteria["C1"] = {
        "description": "E[distinct|KEEP]=1 and E[distinct|SEED]=1 exactly for all tested (N,k,T)",
        "pass": not c1_fail,
        "rows_checked": len(rows),
        "failures": c1_fail,
    }

    # C2: E[distinct|DELETE] - E[distinct|KEEP] == 1 - 1/k exactly for k in {2,3,4,5,10}.
    required_ks = {2, 3, 4, 5, 10}
    c2_fail = []
    c2_seen_ks = set()
    c2_max_abs_diff = Fraction(0)
    for r in rows:
        if r["k"] not in required_ks:
            continue
        c2_seen_ks.add(r["k"])
        keep = Fraction(r["policies"]["KEEP"]["expected_distinct"])
        dele = Fraction(r["policies"]["DELETE"]["expected_distinct"])
        diff = dele - keep
        target = Fraction(1) - Fraction(1, r["k"])
        if diff != target:
            c2_fail.append(
                {
                    "N": r["N"], "k": r["k"], "T": r["T"],
                    "diff": frac_str(diff), "target": frac_str(target),
                }
            )
        ad = abs(diff - target)
        if ad > c2_max_abs_diff:
            c2_max_abs_diff = ad
    criteria["C2"] = {
        "description": "E[distinct|DELETE]-E[distinct|KEEP] = 1-1/k exactly for k in {2,3,4,5,10}",
        "pass": (not c2_fail) and (required_ks <= c2_seen_ks),
        "ks_covered": sorted(c2_seen_ks),
        "rows_checked": sum(1 for r in rows if r["k"] in required_ks),
        "max_abs_diff_rational": frac_str(c2_max_abs_diff),
        "failures": c2_fail,
    }

    # C3: price I_DELETE - I_KEEP > 0 for all 1<k<N, T>=2; I_SEED - I_KEEP == 0 exactly.
    c3_fail = []
    prices = []
    seed_keep_max_abs = 0.0
    for r in rows:
        N, k, T = r["N"], r["k"], r["T"]
        if not (1 < k < N and T >= 2):
            continue
        i_del = r["policies"]["DELETE"]["leakage_bits"]
        i_keep = r["policies"]["KEEP"]["leakage_bits"]
        i_seed = r["policies"]["SEED"]["leakage_bits"]
        price = i_del - i_keep
        prices.append((price, N, k, T))
        if not (price > 0.0):
            c3_fail.append({"N": N, "k": k, "T": T, "price": price, "why": "price <= 0"})
        seed_keep = i_seed - i_keep
        if seed_keep != 0.0:
            c3_fail.append({"N": N, "k": k, "T": T, "seed_minus_keep": seed_keep, "why": "not exactly 0"})
        seed_keep_max_abs = max(seed_keep_max_abs, abs(seed_keep))
    min_price = min(prices) if prices else None
    criteria["C3"] = {
        "description": "price I_DELETE - I_KEEP > 0 for all 1<k<N, T>=2; I_SEED - I_KEEP = 0 exactly",
        "pass": not c3_fail,
        "rows_checked": len(prices),
        "min_price_bits": min_price[0] if min_price else None,
        "min_price_at": {"N": min_price[1], "k": min_price[2], "T": min_price[3]} if min_price else None,
        "max_abs_seed_minus_keep_bits": seed_keep_max_abs,
        "seed_minus_keep_exact_zero": seed_keep_max_abs == 0.0,
        "failures": c3_fail,
    }

    # C4: I_DELETE <= I_NOMEM for all tested grid (tolerance 1e-12).
    tol = 1e-12
    c4_fail = []
    max_excess = -float("inf")
    equality_rows = 0
    min_slack_t_gt_2 = None
    for r in rows:
        i_del = r["policies"]["DELETE"]["leakage_bits"]
        i_nomem = r["policies"]["NOMEM"]["leakage_bits"]
        excess = i_del - i_nomem
        if excess > max_excess:
            max_excess = excess
        if excess > tol:
            c4_fail.append(
                {"N": r["N"], "k": r["k"], "T": r["T"], "I_DELETE": i_del, "I_NOMEM": i_nomem, "excess": excess}
            )
        if abs(excess) <= tol:
            equality_rows += 1
        elif r["T"] > 2:
            slack = -excess
            if min_slack_t_gt_2 is None or slack < min_slack_t_gt_2:
                min_slack_t_gt_2 = slack
    criteria["C4"] = {
        "description": "I_DELETE <= I_NOMEM for all tested (N,k,T) grid",
        "pass": not c4_fail,
        "rows_checked": len(rows),
        "tolerance_bits": tol,
        "max_excess_bits": max_excess,
        "rows_with_equality": equality_rows,
        "min_slack_bits_for_T_gt_2": min_slack_t_gt_2,
        "failures": c4_fail,
    }

    # C5: Monte Carlo.
    criteria["C5"] = {
        "description": "Seeded MC (>=200k trials) matches exact E[distinct] and leakage within 3 SE / 0.01 bits",
        "pass": bool(mc["pass"]),
        "config": mc["config"],
        "trials": mc["trials"],
        "seed": mc["seed"],
        "max_abs_diff_expected_distinct": max(
            p["abs_diff_expected_distinct"] for p in mc["policies"]
        ),
        "max_abs_diff_leakage_bits": max(
            p["abs_diff_leakage_bits"] for p in mc["policies"]
        ),
        "per_policy_pass": {p["policy"]: p["pass"] for p in mc["policies"]},
    }

    # C6: Rust parity.
    criteria["C6"] = {
        "description": "Rust parity: max abs diff < 1e-9 (floats) and exact rational E[distinct] equal",
        "pass": bool(parity["pass"]),
        "binary": parity.get("binary"),
        "rows_compared": parity.get("rows_compared"),
        "max_abs_diff_leakage_bits": parity.get("max_abs_diff_leakage_bits"),
        "exact_rational_mismatches": parity.get("exact_rational_mismatches"),
        "leakage_mismatches": parity.get("leakage_mismatches"),
        "reason": parity.get("reason"),
    }

    return criteria


def main():
    rows = build_rows()
    mc = run_monte_carlo()
    parity = run_parity(rows)
    criteria = evaluate_criteria(rows, mc, parity)

    results = {
        "paper": "arXiv:2612.39085",
        "note": "Exact stochastic mechanism, not LLM behaviour. Fully deterministic output (seeded MC, no wall-clock metadata).",
        "grid": {
            "N": list(DEFAULT_GRID_NS),
            "k": list(DEFAULT_GRID_KS),
            "T": list(DEFAULT_GRID_TS),
            "rule": "k < N",
            "rows": len(rows),
        },
        "rows": rows,
        "monte_carlo": mc,
        "criteria": criteria,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")

    print(f"grid rows: {len(rows)} (N in {list(DEFAULT_GRID_NS)}, k in {list(DEFAULT_GRID_KS)}, k<N, T in {list(DEFAULT_GRID_TS)})")
    for cid in ("C1", "C2", "C3", "C4", "C5", "C6"):
        c = criteria[cid]
        status = "PASS" if c["pass"] else "FAIL"
        print(f"{cid}: {status} — {c['description']}")
        if cid == "C1":
            print(f"    rows_checked={c['rows_checked']}, failures={len(c['failures'])}")
        elif cid == "C2":
            print(f"    ks={c['ks_covered']}, rows_checked={c['rows_checked']}, max_abs_diff_rational={c['max_abs_diff_rational']}")
        elif cid == "C3":
            print(f"    rows_checked={c['rows_checked']}, min_price={c['min_price_bits']:.6f} bits at {c['min_price_at']}, "
                  f"max|I_SEED-I_KEEP|={c['max_abs_seed_minus_keep_bits']:.3g}")
        elif cid == "C4":
            print(f"    rows_checked={c['rows_checked']}, max(DELETE-NOMEM)={c['max_excess_bits']:.3g} bits, "
                  f"equality_rows={c['rows_with_equality']}, min_slack(T>2)={c['min_slack_bits_for_T_gt_2']:.6f} bits")
        elif cid == "C5":
            print(f"    config={c['config']}, trials={c['trials']}, seed={c['seed']}, "
                  f"max|dE[d]|={c['max_abs_diff_expected_distinct']:.3g}, max|dLeak|={c['max_abs_diff_leakage_bits']:.3g} bits, "
                  f"per_policy={c['per_policy_pass']}")
        elif cid == "C6":
            print(f"    binary={c['binary']}, rows_compared={c['rows_compared']}, "
                  f"max_abs_diff_leakage={c['max_abs_diff_leakage_bits']}, "
                  f"rational_mismatches={0 if c['exact_rational_mismatches'] == [] else c['exact_rational_mismatches']}, reason={c['reason']}")
        if not c["pass"]:
            print(f"    failures: {json.dumps({k: v for k, v in c.items() if k.endswith('failures') or k == 'leakage_mismatches'})[:1500]}")

    # Key verdict numbers for the paper's headline config: N=20, k=4, T=15 (paper k in 3..5, 15 sessions).
    def find_row(N, k, T):
        for r in rows:
            if (r["N"], r["k"], r["T"]) == (N, k, T):
                return r
        return None

    print("\nKey numbers (N=20, k=4, T=15; paper-like k in 3..5, 15 sessions):")
    r = find_row(20, 4, 15)
    if r is not None:
        for pol in POLICIES:
            p = r["policies"][pol]
            print(f"    {pol:6s}: E[distinct]={p['expected_distinct']:>4s}  leakage={p['leakage_bits']:.6f} bits")
        print(f"    price(I_DELETE-I_KEEP) = {r['policies']['DELETE']['leakage_bits'] - r['policies']['KEEP']['leakage_bits']:.6f} bits")
    print("\nKey numbers (N=20, k=5, T=15):")
    r = find_row(20, 5, 15)
    if r is not None:
        for pol in POLICIES:
            p = r["policies"][pol]
            print(f"    {pol:6s}: E[distinct]={p['expected_distinct']:>4s}  leakage={p['leakage_bits']:.6f} bits")
        print(f"    price(I_DELETE-I_KEEP) = {r['policies']['DELETE']['leakage_bits'] - r['policies']['KEEP']['leakage_bits']:.6f} bits")

    all_pass = all(c["pass"] for c in criteria.values())
    print(f"\nOVERALL: {'ALL CRITERIA PASS' if all_pass else 'SOME CRITERIA FAILED'}")
    print(f"wrote {RESULTS_PATH.name} (elapsed-free, deterministic)")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
