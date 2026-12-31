"""Experiment for arXiv:2612.47799 (Lane B). Deterministic, elapsed-free.

Runs criteria C1-C6 from PREREG.md and writes results.json next to this
file. Also computes the Python/Rust parity digest over LCG-generated
cases (spec mirrored in rust/src/main.rs).
"""
import itertools
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from certified_recovery import (  # noqa: E402
    all_actions, all_plans, belief_lh, plan_valid_bruteforce,
    plan_valid_criterion, projection, solve_bruteforce, solve_lh,
    valid_worlds_mask,
)


def crit_from_projs(projs, lo, hi, n):
    for e in range(n):
        p = projs[e]
        in_l = bool((lo >> e) & 1)
        in_h = bool((hi >> e) & 1)
        if p == "":
            ok = in_l
        elif set(p) == {"G"}:
            ok = True
        elif p[0] == "U" and set(p[1:]) <= {"G"}:
            ok = not in_h
        else:
            ok = False
        if not ok:
            return False
    return True


def lh_table(n):
    """For every nonempty B (bitmask over 2^n worlds): (L, H)."""
    worlds = list(range(1 << n))
    table = {}
    for b in range(1, 1 << (1 << n)):
        members = [w for w in worlds if (b >> w) & 1]
        table[b] = belief_lh(members, n)
    return table


def c1():
    total_pairs = 0
    mismatches = 0
    per_n = {}
    for n in (1, 2, 3):
        table = lh_table(n)
        plans = all_plans(all_actions(n), 3)
        pairs = 0
        for plan in plans:
            s = valid_worlds_mask(plan, n)
            projs = [projection(plan, e) for e in range(n)]
            for b, (lo, hi) in table.items():
                brute = (b & ~s) == 0
                crit = crit_from_projs(projs, lo, hi, n)
                pairs += 1
                if brute != crit:
                    mismatches += 1
        per_n[str(n)] = {"belief_sets": len(table), "plans": len(plans),
                         "pairs": pairs}
        total_pairs += pairs
    return {"per_n": per_n, "pairs": total_pairs, "mismatches": mismatches}


def c2():
    n = 4
    table = lh_table(n)
    class_mask = {}
    for b, lh in table.items():
        class_mask[lh] = class_mask.get(lh, 0) | (1 << b)
    classes = sorted(class_mask)
    plans = all_plans(all_actions(n), 2)
    mismatches = 0
    for plan in plans:
        s = valid_worlds_mask(plan, n)
        brute_mask = 0
        sub = s
        while sub:
            brute_mask |= 1 << sub
            sub = (sub - 1) & s
        projs = [projection(plan, e) for e in range(n)]
        crit_mask = 0
        for lh in classes:
            if crit_from_projs(projs, lh[0], lh[1], n):
                crit_mask |= class_mask[lh]
        mismatches += bin(brute_mask ^ crit_mask).count("1")
    return {"belief_sets": len(table), "plans": len(plans),
            "pairs": len(table) * len(plans), "mismatches": mismatches,
            "lh_classes": len(classes)}


def c3():
    interval_counts = {}
    for n in range(1, 6):
        count = 0
        for hi in range(1 << n):
            count += 1 << bin(hi).count("1")  # L any subset of H
        interval_counts[str(n)] = count
    table4 = lh_table(4)
    distinct4 = len(set(table4.values()))
    # n=3: same-(L,H) belief sets admit identical valid-plan sets.
    n = 3
    table = lh_table(n)
    groups = {}
    for b, lh in table.items():
        groups.setdefault(lh, []).append(b)
    plans = all_plans(all_actions(n), 2)
    disagreements = 0
    for plan in plans:
        s = valid_worlds_mask(plan, n)
        for members in groups.values():
            vals = {(b & ~s) == 0 for b in members}
            if len(vals) > 1:
                disagreements += 1
    return {"interval_pair_counts": interval_counts,
            "expected_3_pow_n": {str(n): 3 ** n for n in range(1, 6)},
            "n4_belief_sets": len(table4), "n4_distinct_lh": distinct4,
            "n3_groups": len(groups),
            "n3_multi_member_groups":
                sum(1 for m in groups.values() if len(m) > 1),
            "n3_plans_checked": len(plans),
            "plan_set_disagreements": disagreements}


def c4():
    # (a) projection-string classification, n=1.
    beliefs = {"in_L": [0b1], "in_H_minus_L": [0b1, 0b0], "outside_H": [0b0]}
    strings = [""]
    for length in range(1, 5):
        strings += ["".join(t) for t in itertools.product("UG", repeat=length)]
    table = {}
    mismatches = 0
    for proj in strings:
        plan = tuple((0b1, 0) if ch == "U" else (0, 0b1) for ch in proj)
        row = {}
        for status, belief in beliefs.items():
            lo, hi = belief_lh(belief, 1)
            brute = plan_valid_bruteforce(plan, belief, 1)
            crit = plan_valid_criterion(plan, lo, hi, 1)
            if brute != crit:
                mismatches += 1
            row[status] = brute
        table[proj if proj else "eps"] = row
    ever_valid = sorted(p for p, r in table.items() if any(r.values()))
    # (b) L-only and H-only witnesses, n=2.
    b_l1, b_l2 = [0b11], [0b11, 0b10]           # L differs, H same
    b_h1, b_h2 = [0b00], [0b00, 0b01]           # H differs, L same
    empty = ()
    u_plan = ((0b01, 0b10),)                    # U on e0, G on e1
    witnesses = {
        "L_only": {"lh1": belief_lh(b_l1, 2), "lh2": belief_lh(b_l2, 2),
                   "empty_plan_valid": [plan_valid_bruteforce(empty, b_l1, 2),
                                        plan_valid_bruteforce(empty, b_l2, 2)]},
        "H_only": {"lh1": belief_lh(b_h1, 2), "lh2": belief_lh(b_h2, 2),
                   "u_plan_valid": [plan_valid_bruteforce(u_plan, b_h1, 2),
                                    plan_valid_bruteforce(u_plan, b_h2, 2)]},
    }
    return {"projection_strings": len(strings), "mismatches": mismatches,
            "ever_valid_shapes": ever_valid,
            "GU_valid_anywhere": any(table["GU"].values()),
            "UU_valid_anywhere": any(table["UU"].values()),
            "UGU_valid_anywhere": any(table["UGU"].values()),
            "witnesses": witnesses}


def random_action(rng, n):
    u = g = 0
    for e in range(n):
        r = rng.randrange(3)
        if r == 1:
            u |= 1 << e
        elif r == 2:
            g |= 1 << e
    return (u, g)


def c5():
    rng = random.Random(47799)
    instances = 0
    disagreements = 0
    solvable = 0
    for trial in range(2200):
        if trial < 2000:
            n = rng.randint(1, 4)
            cat_size = rng.randint(1, 4)
        else:
            n = 5
            cat_size = rng.randint(1, 5)
        catalog = [random_action(rng, n) for _ in range(cat_size)]
        belief = [rng.randrange(1 << n) for _ in range(rng.randint(1, 6))]
        lo, hi = belief_lh(belief, n)
        sol_lh = solve_lh(catalog, lo, hi, n)
        sol_bf = solve_bruteforce(catalog, belief, n, max_depth=n)
        instances += 1
        if (sol_lh is None) != (sol_bf is None):
            disagreements += 1
        elif sol_lh is not None:
            solvable += 1
            if len(sol_lh) != len(sol_bf):
                disagreements += 1
            plan = tuple(catalog[i] for i in sol_lh)
            if not plan_valid_bruteforce(plan, belief, n):
                disagreements += 1
    # Proposition 1 (T04).
    n = 3
    catalog = []
    for i in range(3):
        catalog.append((1 << i, 0b111 ^ (1 << i)))  # U(t_i)={i}, G=E\{i}
    belief = [0b001, 0b010, 0b100]
    pairs = {}
    for drop in range(3):
        sub = [w for j, w in enumerate(belief) if j != drop]
        lo, hi = belief_lh(sub, n)
        pairs[f"drop_{drop}"] = {
            "lh_plan": solve_lh(catalog, lo, hi, n),
            "brute_plan": solve_bruteforce(catalog, sub, n, max_depth=4),
        }
    lo, hi = belief_lh(belief, n)
    prop1 = {
        "pairs": {k: {"lh_plan": list(v["lh_plan"]) if v["lh_plan"] is not None else None,
                      "brute_plan": list(v["brute_plan"]) if v["brute_plan"] is not None else None}
                  for k, v in pairs.items()},
        "full_lh_plan": solve_lh(catalog, lo, hi, n),
        "full_brute_plan_depth4": solve_bruteforce(catalog, belief, n, max_depth=4),
        "has_a_true_branch": solve_lh(catalog, *belief_lh([0b001], n), n),
        "has_a_false_branch": solve_lh(catalog, *belief_lh([0b010, 0b100], n), n),
    }
    prop1["has_a_true_branch"] = list(prop1["has_a_true_branch"])
    prop1["has_a_false_branch"] = list(prop1["has_a_false_branch"])
    return {"instances": instances, "solvable": solvable,
            "disagreements": disagreements, "prop1": prop1}


def c6():
    rng = random.Random(261247799)
    cases = 20000
    mismatches = 0
    valid = 0
    for _ in range(cases):
        n = rng.randint(5, 10)
        belief = [rng.randrange(1 << n) for _ in range(rng.randint(1, 12))]
        plan = tuple(random_action(rng, n)
                     for _ in range(rng.randint(0, 6)))
        lo, hi = belief_lh(belief, n)
        brute = plan_valid_bruteforce(plan, belief, n)
        crit = plan_valid_criterion(plan, lo, hi, n)
        valid += brute
        if brute != crit:
            mismatches += 1
    return {"cases": cases, "valid_plans": valid, "mismatches": mismatches}


# --- Python/Rust parity: shared LCG case spec (mirror in rust/src/main.rs)
class Lcg:
    def __init__(self, seed):
        self.state = seed & ((1 << 64) - 1)

    def next(self):
        self.state = (self.state * 6364136223846793005
                      + 1442695040888963407) & ((1 << 64) - 1)
        return self.state >> 33


def parity_cases(count=2500):
    rng = Lcg(261247799)
    digest = 0xCBF29CE484222325
    mismatches = 0

    def feed(byte):
        nonlocal digest
        digest ^= byte & 0xFF
        digest = (digest * 0x100000001B3) & ((1 << 64) - 1)

    for _ in range(count):
        n = 1 + rng.next() % 8
        full = (1 << n) - 1
        belief = [rng.next() & full for _ in range(1 + rng.next() % 6)]
        plan = []
        for _ in range(rng.next() % 5):
            u = g = 0
            for e in range(n):
                r = rng.next() % 3
                if r == 1:
                    u |= 1 << e
                elif r == 2:
                    g |= 1 << e
            plan.append((u, g))
        plan = tuple(plan)
        lo, hi = belief_lh(belief, n)
        brute = plan_valid_bruteforce(plan, belief, n)
        crit = plan_valid_criterion(plan, lo, hi, n)
        if brute != crit:
            mismatches += 1
        feed(n)
        feed(len(belief))
        for w in belief:
            feed(w)
        feed(len(plan))
        for u, g in plan:
            feed(u)
            feed(g)
        feed(1 if brute else 0)
        feed(1 if crit else 0)
        feed(lo)
        feed(hi)
    return {"cases": count, "mismatches": mismatches,
            "fnv1a64_digest": f"{digest:016x}"}


def main():
    results = {
        "arxiv": "2612.47799",
        "lane": "B",
        "c1_exhaustive_n_le_3": c1(),
        "c2_exhaustive_n4": c2(),
        "c3_lh_collapse": c3(),
        "c4_necessity": c4(),
        "c5_solver_and_prop1": c5(),
        "c6_randomized": c6(),
        "parity": parity_cases(),
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
