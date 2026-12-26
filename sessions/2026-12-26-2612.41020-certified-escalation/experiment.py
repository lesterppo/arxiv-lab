"""Deep/extensive exact-oracle test of Certified Escalation (arXiv:2612.41020).

Deterministic, elapsed-free results.json. Rust parity leg uses
rust/target/release/ce-parity if built (RUST_BIN overrides);
parity_cases.json is regenerated deterministically.
"""
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mechanism import (COPY, INDEP, PARTIAL, brute_optimum,
                       certified_escalation, compress_decomposition,
                       gf2_rank, pairwise_select, singletons, surface_select,
                       value)


def oracle(items, weights, k):
    """Brute-force optimum via combinations (cross-checked vs mechanism)."""
    best = 0
    idx = range(len(items))
    for r in range(min(k, len(items)) + 1):
        for subset in itertools.combinations(idx, r):
            v = value(items, weights, subset)
            if v > best:
                best = v
    return best


# ---- instance generators -------------------------------------------------

def gen_copy_blocks(rng):
    b = rng.randint(2, 5)
    weights = tuple(rng.randint(1, 3) for _ in range(b))
    items = []
    for blk in range(b):
        for _ in range(rng.randint(1, 2)):
            items.append((1 << blk, 0))
    rng.shuffle(items)
    return items, weights, rng.randint(1, b + 1)


def gen_general(rng, with_rank):
    f = rng.randint(4, 7)
    weights = tuple(rng.randint(1, 3) for _ in range(f))
    n = rng.randint(6, 10)
    items = []
    for _ in range(n):
        cover = 0
        for bit in range(f):
            if rng.random() < 0.35:
                cover |= 1 << bit
        gf2 = rng.randint(0, 15) if with_rank else 0
        items.append((cover, gf2))
    return items, weights, rng.randint(2, 5)


def gen_recap(rng, r=None, k=None):
    r = r or rng.randint(2, 4)
    kmax = min((1 << r) - 1, r + 4)
    k = k or rng.randint(r + 1, kmax)
    while True:
        masks = rng.sample(range(1, 1 << r), k)
        if gf2_rank(masks) == r:
            break
    npriv = k - r
    weights = tuple(1 for _ in range(npriv))
    items = [(0, m) for m in masks] + [(1 << i, 0) for i in range(npriv)]
    return items, weights, k


def gen_disjoint(rng):
    r = rng.randint(2, 3)
    m = rng.randint(r, min((1 << r) - 1, r + 3))
    while True:
        masks = rng.sample(range(1, 1 << r), m)
        if gf2_rank(masks) == r:
            break
    b = rng.randint(1, 3)
    p = rng.randint(0, 3)
    # facts: b copy-block facts then p private facts, all unit weight
    weights = tuple(1 for _ in range(b + p))
    items = [(0, mask) for mask in masks]
    for blk in range(b):
        for _ in range(rng.randint(1, 3)):
            items.append((1 << blk, 0))
    for i in range(p):
        items.append((1 << (b + i), 0))
    cap = r + b + p
    k = rng.randint(1, cap)
    return items, weights, k


# ---- criteria ------------------------------------------------------------

def c1_c6(rng):
    gens = ([gen_copy_blocks] * 4000
            + [lambda r: gen_general(r, False)] * 3000
            + [lambda r: gen_general(r, True)] * 3000
            + [gen_recap] * 2000)
    stats = dict(cases=0, accepts=0, rejects_or_invalid=0,
                 accept_not_optimal=0, ce_optimal=0,
                 joint_iff_valid_violations=0, audit_on_accept=0,
                 audit_over_R=0, partial_merged=0, zero_selected=0,
                 query_formula_violations=0, partial_pairs=0, copy_pairs=0,
                 indep_pairs=0)
    for gen in gens:
        items, weights, k = gen(rng)
        res = certified_escalation(items, weights, k)
        opt = oracle(items, weights, k)
        stats["cases"] += 1
        if res["accepted"]:
            stats["accepts"] += 1
            if res["value"] != opt:
                stats["accept_not_optimal"] += 1
            if res["queries"]["audit"] != 0 or res["queries"]["joint"] != 1:
                stats["audit_on_accept"] += 1
        else:
            stats["rejects_or_invalid"] += 1
        if res["value"] == opt:
            stats["ce_optimal"] += 1
        if (res["queries"]["joint"] == 1) != res["valid_partition"]:
            stats["joint_iff_valid_violations"] += 1
        if res["queries"]["audit"] > len(res["representatives"]):
            stats["audit_over_R"] += 1
        sing = res["singletons"]
        if any(sing[i] == 0 for i in res["selected"]):
            stats["zero_selected"] += 1
        block_of = {}
        for bi, block in enumerate(res["blocks"]):
            for i in block:
                block_of[i] = bi
        for (i, j), lab in res["labels"].items():
            stats[lab.lower() + "_pairs"] += 1
            if lab == PARTIAL and res["valid_partition"]:
                stats["partial_merged"] += 1
        m = sum(1 for s in sing if s > 0)
        if res["queries"]["pair"] != m * (m - 1) // 2:
            stats["query_formula_violations"] += 1
        if res["queries"]["singleton"] != len(items):
            stats["query_formula_violations"] += 1
    stats["pass"] = (stats["cases"] >= 10000 and stats["accepts"] >= 1000
                     and stats["rejects_or_invalid"] >= 1000
                     and stats["accept_not_optimal"] == 0
                     and stats["audit_on_accept"] == 0)
    stats["c6_pass"] = (stats["joint_iff_valid_violations"] == 0
                        and stats["audit_over_R"] == 0
                        and stats["partial_merged"] == 0
                        and stats["zero_selected"] == 0
                        and stats["query_formula_violations"] == 0)
    return stats


def c2_surface(rng):
    rows = []
    ok = True
    for k in range(2, 13):
        # K copies of bit0 (fact0), then K private facts
        weights = tuple(1 for _ in range(k + 1))
        items = [(1, 0)] * k + [(1 << (i + 1), 0) for i in range(k)]
        _sel, surf = surface_select(items, weights, k)
        ce = certified_escalation(items, weights, k)
        opt = oracle(items, weights, k) if k <= 8 else k
        ok &= (surf == 1 and ce["value"] == k and opt == k
               and Fraction(surf, opt) == Fraction(1, k))
        rows.append({"K": k, "surface": surf, "ce": ce["value"],
                     "optimum": opt})
    rand_rows = []
    for k in range(2, 9):
        # Prop 3: K copies of bit0 + 1 more copy + K-1 private, total 2K
        weights = tuple(1 for _ in range(k))
        items = [(1, 0)] * (k + 1) + [(1 << (i + 1), 0)
                                      for i in range(k - 1)]
        total = Fraction(0)
        count = 0
        for subset in itertools.combinations(range(2 * k), k):
            total += Fraction(value(items, weights, subset), k)
            count += 1
        expect = total / count
        formula = Fraction(1, k) + Fraction(k - 1, 2 * k)
        ok &= expect == formula
        rand_rows.append({"K": k, "subsets": count,
                          "expected_ratio": str(expect)})
    return {"pass": bool(ok), "copy_rows": rows, "random_rows": rand_rows}


def recap_instance(r, k, rng):
    while True:
        masks = rng.sample(range(1, 1 << r), k)
        if gf2_rank(masks) == r:
            break
    npriv = k - r
    weights = tuple(1 for _ in range(npriv))
    items = [(0, m) for m in masks] + [(1 << i, 0) for i in range(npriv)]
    return items, weights, masks


def c3_pairwise(rng):
    rows = []
    ok = True
    for r, k in [(2, 3), (3, 6), (3, 7), (4, 10), (5, 20), (6, 63)]:
        items, weights, masks = recap_instance(r, k, rng)
        ce = certified_escalation(items, weights, k)
        _sel, pair_v = pairwise_select(items, weights, k)
        # all-private instance with same labels: n distinct private facts
        n = len(items)
        priv_w = tuple(1 for _ in range(n))
        priv_items = [(1 << i, 0) for i in range(n)]
        sing = singletons(items, weights)
        psing = singletons(priv_items, priv_w)
        table_same = sing == psing and all(
            value(items, weights, (i, j)) == value(priv_items, priv_w, (i, j))
            for i in range(n) for j in range(i + 1, n)) if n <= 25 else None
        all_indep = all(lab == INDEP for lab in ce["labels"].values())
        ok &= (all_indep and pair_v == r and ce["value"] == k
               and not ce["accepted"] and ce["valid_partition"]
               and Fraction(pair_v, k) == Fraction(r, k)
               and table_same is not False)
        rows.append({"r": r, "K": k, "pairwise": pair_v, "ce": ce["value"],
                     "accepted": ce["accepted"],
                     "pair_table_matches_private": table_same,
                     "audit_queries": ce["queries"]["audit"]})
    return {"pass": bool(ok), "rows": rows}


def c4_audit(rng):
    stats = dict(recap_cases=0, disjoint_cases=0, not_optimal=0,
                 audit_over_n=0, query_formula_violations=0)
    for _ in range(1200):
        items, weights, k = gen_recap(rng)
        res = certified_escalation(items, weights, k)
        stats["recap_cases"] += 1
        if res["value"] != oracle(items, weights, k):
            stats["not_optimal"] += 1
        if res["queries"]["audit"] > len(items):
            stats["audit_over_n"] += 1
    for _ in range(1200):
        items, weights, k = gen_disjoint(rng)
        res = certified_escalation(items, weights, k)
        stats["disjoint_cases"] += 1
        if res["value"] != oracle(items, weights, k):
            stats["not_optimal"] += 1
        if res["queries"]["audit"] > len(items):
            stats["audit_over_n"] += 1
        q = res["queries"]
        m = sum(1 for s in res["singletons"] if s > 0)
        if q["pair"] != m * (m - 1) // 2 or q["singleton"] != len(items):
            stats["query_formula_violations"] += 1
    stats["pass"] = (stats["recap_cases"] + stats["disjoint_cases"] >= 2000
                     and stats["not_optimal"] == 0
                     and stats["audit_over_n"] == 0
                     and stats["query_formula_violations"] == 0)
    return stats


def c5_compression(rng):
    stats = dict(cases=0, identity_violations=0, negative_terms=0,
                 omission_not_invariant=0, compressor_exceeds_selected=0)
    for _ in range(2400):
        items, weights, k = gen_general(rng, rng.random() < 0.5)
        f_star = oracle(items, weights, k)
        sel = rng.sample(range(len(items)), rng.randint(0, k))
        f_sel = value(items, weights, sel)
        budget = rng.randint(0, k + 2)
        omissions = []
        for _c in range(3):
            cap = min(budget, f_sel)
            f_comp = rng.randint(0, cap) if cap else 0
            d = compress_decomposition(f_star, f_sel, f_comp)
            omissions.append(d["omission"])
            if d["omission"] + d["compression"] != d["total"]:
                stats["identity_violations"] += 1
            if d["omission"] < 0 or d["compression"] < 0:
                stats["negative_terms"] += 1
            if f_comp > f_sel:
                stats["compressor_exceeds_selected"] += 1
        if len(set(omissions)) != 1:
            stats["omission_not_invariant"] += 1
        stats["cases"] += 1
    # Paper example K=B=4: four restatements of one bit vs four distinct.
    w = (1, 1, 1, 1)
    copies = [(1, 0)] * 4
    distinct = [(1 << i, 0) for i in range(4)]
    d1 = compress_decomposition(4, value(copies, w, range(4)), 1)
    d2 = compress_decomposition(4, value(distinct, w, range(4)), 2)
    example = {"copies_omission": d1["omission"],
               "copies_compression": d1["compression"],
               "distinct_omission": d2["omission"],
               "distinct_keep2_compression": d2["compression"]}
    stats["paper_example"] = example
    stats["pass"] = (stats["cases"] >= 2000
                     and stats["identity_violations"] == 0
                     and stats["negative_terms"] == 0
                     and stats["omission_not_invariant"] == 0
                     and stats["compressor_exceeds_selected"] == 0
                     and example == {"copies_omission": 3,
                                     "copies_compression": 0,
                                     "distinct_omission": 0,
                                     "distinct_keep2_compression": 2})
    return stats


def parity_cases(rng, count=2400):
    cases = []
    gens = [gen_copy_blocks, lambda r: gen_general(r, False),
            lambda r: gen_general(r, True), gen_recap, gen_disjoint]
    for i in range(count):
        items, weights, k = gens[i % len(gens)](rng)
        cases.append({"weights": list(weights),
                      "items": [list(it) for it in items], "k": k})
    return cases


def py_parity_row(case):
    items = [tuple(it) for it in case["items"]]
    weights = tuple(case["weights"])
    k = case["k"]
    res = certified_escalation(items, weights, k)
    _s, surf = surface_select(items, weights, k)
    _p, pair_v = pairwise_select(items, weights, k)
    q = res["queries"]
    return {"selected": res["selected"], "value": res["value"],
            "accepted": res["accepted"], "valid": res["valid_partition"],
            "queries": [q["singleton"], q["pair"], q["joint"], q["audit"]],
            "optimum": oracle(items, weights, k),
            "surface_value": surf, "pairwise_value": pair_v}


def c7_rust_parity(cases):
    path = os.path.join(HERE, "parity_cases.json")
    with open(path, "w") as fh:
        json.dump(cases, fh, sort_keys=True)
        fh.write("\n")
    binary = os.environ.get(
        "RUST_BIN", os.path.join(HERE, "rust", "target", "release",
                                 "ce-parity"))
    if not os.path.exists(binary):
        return {"pass": False, "cases": len(cases), "mismatches": None,
                "status": "rust binary not built"}
    out = subprocess.run([binary, path], capture_output=True, text=True,
                         timeout=600)
    if out.returncode != 0:
        return {"pass": False, "cases": len(cases), "mismatches": None,
                "status": "rust binary failed: " + out.stderr[:200]}
    rust_rows = json.loads(out.stdout)
    mismatches = 0
    for case, rust_row in zip(cases, rust_rows):
        if py_parity_row(case) != rust_row:
            mismatches += 1
    return {"pass": mismatches == 0 and len(cases) >= 2000,
            "cases": len(cases), "mismatches": mismatches,
            "status": "compared"}


def run_all():
    rng = random.Random(20261226)
    c1 = c1_c6(rng)
    results = {
        "paper": "2612.41020",
        "lane": "B",
        "c1_certificate_soundness": c1,
        "c2_surface_limit": c2_surface(rng),
        "c3_pairwise_limit": c3_pairwise(rng),
        "c4_audit_families": c4_audit(rng),
        "c5_compression_separation": c5_compression(rng),
    }
    results["c6_query_hierarchy"] = {"pass": c1["c6_pass"]}
    cases = parity_cases(rng)
    results["c7_rust_parity"] = c7_rust_parity(cases)
    core = {k: v for k, v in results.items() if k != "c7_rust_parity"}
    digest = hashlib.sha256(
        json.dumps(core, sort_keys=True).encode()).hexdigest()
    results["core_hash"] = digest
    results["all_pass"] = all(
        results[k]["pass"] for k in results
        if k.startswith("c") and isinstance(results[k], dict)
        and "pass" in results[k])
    return results


def main():
    first = run_all()
    second = run_all()
    first["c8_determinism"] = {
        "pass": first["core_hash"] == second["core_hash"]
        and first["c7_rust_parity"] == second["c7_rust_parity"],
        "core_hash": first["core_hash"],
    }
    first["all_pass"] = bool(first["all_pass"]
                             and first["c8_determinism"]["pass"])
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(first, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict) else v)
                      for k, v in first.items()}, sort_keys=True))


if __name__ == "__main__":
    main()
