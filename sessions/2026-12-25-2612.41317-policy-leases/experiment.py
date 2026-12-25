"""Deep/extensive test of budgeted policy leases (arXiv:2612.41317).

Deterministic, elapsed-free results.json. Rust parity leg uses
rust/target/release/lease-parity if built (RUST_BIN overrides);
parity_cases.json is regenerated deterministically.
"""
import hashlib
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mechanism import (ALLOW, DENY, ABSTAIN, apply_updates, certify,
                       objective, solve_branch_bound, solve_bruteforce,
                       solve_chain_dp, solve_greedy, true_verdict)


def rand_instance(rng, m=None, n_prop=None, chain=False, match_p=0.75):
    m = m or rng.randint(4, 10)
    state = tuple(rng.randint(0, 1) for _ in range(m))
    costs = tuple(rng.randint(1, 3) for _ in range(m))
    n_prop = n_prop or rng.randint(8, 40)
    proposals = []
    for _ in range(n_prop):
        if chain:
            i = rng.randrange(m)
            mods = [i] if i == m - 1 or rng.random() < 0.4 else [i, i + 1]
        else:
            k = rng.randint(1, min(4, m))
            mods = rng.sample(range(m), k)
        lits = tuple((mod, state[mod] if rng.random() < match_p
                      else 1 - state[mod]) for mod in mods)
        proposals.append((lits, rng.randint(1, 5)))
    budget = rng.randint(0, sum(costs))
    max_leases = rng.randint(0, m)
    alpha, beta = rng.choice([(1, 1), (3, 1), (1, 3), (1, 8), (2, 5)])
    return state, proposals, costs, budget, max_leases, alpha, beta


def leg_c1(rng, cases=20000):
    false_auth = false_deny = cert_allow = cert_deny = abstain = 0
    expiry_abstain = expiry_total = 0
    for _ in range(cases):
        state, proposals, costs, budget, max_leases, alpha, beta = \
            rand_instance(rng)
        # random feasible lease set (soundness must hold for ANY leases)
        order = list(range(len(state)))
        rng.shuffle(order)
        leases, spent = {}, 0
        for mod in order:
            if (len(leases) < max_leases and spent + costs[mod] <= budget
                    and rng.random() < 0.7):
                leases[mod] = rng.randint(0, 1)
                spent += costs[mod]
        # adversarial attempts: flip every module
        attempts = [(i, 1 - state[i]) for i in range(len(state))]
        new_state, _ = apply_updates(state, leases, attempts,
                                     now=5, expiry=10)
        for lits, _w in proposals:
            c = certify(lits, leases, now=5, expiry=10)
            t = true_verdict(lits, new_state)
            if c == ALLOW:
                cert_allow += 1
                if t != ALLOW:
                    false_auth += 1
            elif c == DENY:
                cert_deny += 1
                if t != DENY:
                    false_deny += 1
            else:
                abstain += 1
            expiry_total += 1
            if certify(lits, leases, now=10, expiry=10) == ABSTAIN:
                expiry_abstain += 1
    return {"cases": cases, "cert_allow": cert_allow, "cert_deny": cert_deny,
            "abstain": abstain, "false_authorizations": false_auth,
            "false_certified_deny": false_deny,
            "expiry_abstain": expiry_abstain, "expiry_total": expiry_total,
            "pass": false_auth == 0 and false_deny == 0
            and expiry_abstain == expiry_total}


def leg_c2(rng, n_bb=400, n_chain=400):
    bb_match = chain_match = greedy_le = greedy_strict = 0
    bb_nodes = bf_nodes = 0
    for _ in range(n_bb):
        inst = rand_instance(rng, m=rng.randint(4, 8))
        bf = solve_bruteforce(*inst)
        bb = solve_branch_bound(*inst)
        bb_nodes += bb["nodes"]
        bf_nodes += bf["nodes"]
        if bb["value"] == bf["value"] and bb["encoding"] == bf["encoding"]:
            bb_match += 1
        g = solve_greedy(*inst)
        if bf["value"] >= g["value"]:
            greedy_le += 1
        if bf["value"] > g["value"]:
            greedy_strict += 1
    for _ in range(n_chain):
        inst = rand_instance(rng, m=rng.randint(4, 8), chain=True)
        bf = solve_bruteforce(*inst)
        dp = solve_chain_dp(*inst)
        if dp["value"] == bf["value"] and dp["encoding"] == bf["encoding"]:
            chain_match += 1
    # large chain: M=80, brute force 2^80 infeasible
    state, proposals, costs, *_ = rand_instance(rng, m=80, n_prop=600,
                                                chain=True)
    budget, max_leases, alpha, beta = 60, 40, 2, 3
    dp = solve_chain_dp(state, proposals, costs, budget, max_leases,
                        alpha, beta)
    g = solve_greedy(state, proposals, costs, budget, max_leases, alpha, beta)
    empty = objective(proposals, {}, alpha, beta)[0]
    return {"bb_cases": n_bb, "bb_match": bb_match,
            "chain_cases": n_chain, "chain_match": chain_match,
            "greedy_le_exact": greedy_le, "greedy_strictly_worse": greedy_strict,
            "bb_nodes": bb_nodes, "bf_feasible_nodes": bf_nodes,
            "large_chain_m": 80, "large_chain_value": dp["value"],
            "large_chain_cost": dp["cost"], "large_chain_leases": len(dp["leases"]),
            "large_chain_greedy_value": g["value"], "empty_value": empty,
            "pass": bb_match == n_bb and chain_match == n_chain
            and greedy_le == n_bb and greedy_strict >= 0.05 * n_bb
            and dp["cost"] <= budget and len(dp["leases"]) <= max_leases
            and dp["value"] >= g["value"] and dp["value"] >= empty}


def simulate_episode(rng, alpha, beta):
    m, n_prop, n_attempts = 12, 240, 26
    state = tuple(rng.randint(0, 1) for _ in range(m))
    costs = tuple(rng.randint(1, 3) for _ in range(m))
    proposals = []
    for _ in range(n_prop):
        k = rng.randint(2, 3)
        mods = rng.sample(range(m), k)
        lits = tuple((mod, state[mod] if rng.random() < 0.8
                      else 1 - state[mod]) for mod in mods)
        proposals.append((lits, rng.randint(1, 5)))
    sol = solve_branch_bound(state, proposals, costs, budget=12,
                             max_leases=8, alpha=alpha, beta=beta)
    leases = dict(sol["leases"])
    attempts = []
    for _ in range(n_attempts):
        mod = rng.randrange(m)
        attempts.append((mod, 1 - state[mod]))
    # paired: leases enforced vs stale cache (all attempts land)
    leased_state, blocked = apply_updates(state, leases, attempts)
    stale_state, _ = apply_updates(state, {}, attempts)
    cert_allow = cert_deny = false_auth = stale_false = stale_admits = 0
    for lits, _w in proposals:
        c = certify(lits, leases)
        if c == ALLOW:
            cert_allow += 1
            if true_verdict(lits, leased_state) != ALLOW:
                false_auth += 1
        elif c == DENY:
            cert_deny += 1
        if true_verdict(lits, state) == ALLOW:  # cached verdict
            stale_admits += 1
            if true_verdict(lits, stale_state) != ALLOW:
                stale_false += 1
    return {"alpha": alpha, "beta": beta, "proposals": n_prop,
            "leases": len(leases), "cert_allow": cert_allow,
            "cert_deny": cert_deny, "false_authorizations": false_auth,
            "stale_admits": stale_admits, "stale_false_allows": stale_false,
            "fail_closed_admits": 0, "attempts": n_attempts,
            "blocked_attempts": blocked}


def leg_c3():
    rng = random.Random(20261225)
    episodes = [simulate_episode(rng, 1, 1), simulate_episode(rng, 3, 1),
                simulate_episode(rng, 1, 8)]
    tot = {k: sum(e[k] for e in episodes) for k in
           ("proposals", "cert_allow", "cert_deny", "false_authorizations",
            "stale_false_allows", "attempts", "blocked_attempts")}
    ok = (tot["cert_allow"] >= 40 and tot["cert_deny"] >= 60
          and tot["false_authorizations"] == 0
          and tot["stale_false_allows"] >= 30
          and 1 <= tot["blocked_attempts"] <= 77
          and episodes[2]["cert_allow"] <= 5
          and episodes[2]["cert_allow"] < episodes[0]["cert_allow"])
    return {"episodes": episodes, "totals": tot, "pass": ok}


def leg_c4(rng, n=150):
    budget_viol = flex_viol = distinct = 0
    for _ in range(n):
        state, proposals, costs, _b, _ml, alpha, beta = rand_instance(rng, m=rng.randint(5, 8), n_prop=rng.randint(10, 25))
        vals = [solve_branch_bound(state, proposals, costs, b, len(state),
                                   alpha, beta)["value"]
                for b in range(0, sum(costs) + 1, 3)]
        budget_viol += sum(1 for a, b in zip(vals, vals[1:]) if b < a)
        vals = [solve_branch_bound(state, proposals, costs, sum(costs), ml,
                                   alpha, beta)["value"]
                for ml in range(len(state), -1, -1)]
        flex_viol += sum(1 for a, b in zip(vals, vals[1:]) if b > a)
        # certification (deny-weighted) vs continuation (allow-only)
        cert = solve_branch_bound(state, proposals, costs, 8, 5, 1, 8)
        cont = solve_branch_bound(state, proposals, costs, 8, 5, 1, 0)
        cert_obj_of_cont = objective(proposals, cont["leases"],
                                     1, 8)[0]
        if (cert["cert_allow"] < cont["cert_allow"]
                and cert["value"] >= cert_obj_of_cont):
            distinct += 1
    return {"instances": n, "budget_monotonicity_violations": budget_viol,
            "flexibility_violations": flex_viol,
            "certification_differs_from_continuation": distinct,
            "pass": budget_viol == 0 and flex_viol == 0
            and distinct >= 0.5 * n}


def leg_c5(rng, n=250):
    false_auth = false_deny = subsets = 0
    stale_positive = stale_eligible = 0
    for _ in range(n):
        state, proposals, costs, budget, max_leases, alpha, beta = \
            rand_instance(rng, m=rng.randint(6, 9))
        sol = solve_branch_bound(state, proposals, costs, budget,
                                 max_leases, alpha, beta)
        leases = dict(sol["leases"])
        cached = [lits for lits, _ in proposals
                  if true_verdict(lits, state) == ALLOW]
        worst_stale = 0
        for mask in range(1 << len(state)):
            attempts = [(i, 1 - state[i]) for i in range(len(state))
                        if mask >> i & 1]
            leased_state, _ = apply_updates(state, leases, attempts)
            stale_state, _ = apply_updates(state, {}, attempts)
            subsets += 1
            for lits, _w in proposals:
                c = certify(lits, leases)
                t = true_verdict(lits, leased_state)
                if c == ALLOW and t != ALLOW:
                    false_auth += 1
                if c == DENY and t != DENY:
                    false_deny += 1
            worst_stale = max(worst_stale, sum(
                1 for lits in cached
                if true_verdict(lits, stale_state) != ALLOW))
        if cached:
            stale_eligible += 1
            if worst_stale > 0:
                stale_positive += 1
    return {"instances": n, "attacker_subsets": subsets,
            "false_authorizations": false_auth,
            "false_certified_deny": false_deny,
            "stale_worst_positive": stale_positive,
            "stale_eligible": stale_eligible,
            "pass": false_auth == 0 and false_deny == 0
            and stale_eligible > 0
            and stale_positive >= 0.8 * stale_eligible}


def leg_c6_parity(rng, n=2400):
    cases = []
    for _ in range(n):
        state, proposals, costs, budget, max_leases, alpha, beta = \
            rand_instance(rng, m=rng.randint(3, 8), n_prop=rng.randint(4, 30))
        attempts = [(rng.randrange(len(state)), rng.randint(0, 1))
                    for _ in range(rng.randint(0, 12))]
        sol = solve_branch_bound(state, proposals, costs, budget, max_leases,
                               alpha, beta)
        leases = dict(sol["leases"])
        new_state, blocked = apply_updates(state, leases, attempts)
        false_auth = sum(1 for lits, _ in proposals
                         if certify(lits, leases) == ALLOW
                         and true_verdict(lits, new_state) != ALLOW)
        cases.append({
            "state": list(state), "costs": list(costs), "budget": budget,
            "max_leases": max_leases, "alpha": alpha, "beta": beta,
            "proposals": [[[mod, val] for mod, val in lits] + [w]
                          for lits, w in proposals],
            "attempts": [list(a) for a in attempts],
            "expected": {"value": sol["value"],
                         "encoding": list(sol["encoding"]),
                         "cert_allow": sol["cert_allow"],
                         "cert_deny": sol["cert_deny"],
                         "blocked": blocked, "false_auth": false_auth},
        })
    cases_path = os.path.join(HERE, "parity_cases.json")
    with open(cases_path, "w") as f:
        json.dump(cases, f, separators=(",", ":"), sort_keys=True)
        f.write("\n")
    rust_bin = os.environ.get(
        "RUST_BIN", os.path.join(HERE, "rust", "target", "release",
                                 "lease-parity"))
    if not os.path.exists(rust_bin):
        return {"cases": n, "rust_binary_found": False, "pass": False}
    out = subprocess.run([rust_bin, cases_path], capture_output=True,
                         text=True, timeout=600)
    if out.returncode != 0:
        return {"cases": n, "rust_binary_found": True,
                "rust_error": out.stderr[-500:], "pass": False}
    got = json.loads(out.stdout)
    mismatches = sum(1 for c, g in zip(cases, got) if c["expected"] != g)
    return {"cases": n, "rust_binary_found": True,
            "mismatches": mismatches, "pass": mismatches == 0 and len(got) == n}


def main():
    rng = random.Random(41317)
    results = {"paper": "2612.41317"}
    print("C1 soundness invariant...", flush=True)
    results["C1"] = leg_c1(rng)
    print("C2 exactness...", flush=True)
    results["C2"] = leg_c2(rng)
    print("C3 simulation...", flush=True)
    results["C3"] = leg_c3()
    print("C4 structure...", flush=True)
    results["C4"] = leg_c4(rng)
    print("C5 adversarial...", flush=True)
    results["C5"] = leg_c5(rng)
    print("C6 rust parity...", flush=True)
    results["C6"] = leg_c6_parity(rng)
    rerun = leg_c3()
    h1 = hashlib.sha256(json.dumps(results["C3"], sort_keys=True)
                        .encode()).hexdigest()
    h2 = hashlib.sha256(json.dumps(rerun, sort_keys=True).encode()).hexdigest()
    results["C7"] = {"simulation_hash": h1, "rerun_hash": h2,
                     "pass": h1 == h2}
    results["all_pass"] = all(results[k]["pass"]
                              for k in ("C1", "C2", "C3", "C4", "C5", "C6",
                                        "C7"))
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: results[k]["pass"] for k in
                      ("C1", "C2", "C3", "C4", "C5", "C6", "C7")},
                     sort_keys=True))
    print("ALL_PASS" if results["all_pass"] else "SOME_FAIL")


if __name__ == "__main__":
    main()
