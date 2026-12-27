"""Seeded experiment for PACT criteria C1-C6. Writes results.json
(elapsed-free, deterministic) and instances.txt (shared with Rust)."""
import hashlib
import json
import random
from fractions import Fraction

from pact import PACT, ipsc_violations, seq_phragmen


def committee_oracle(k):
    return lambda W: len(W) <= k


def category_oracle(k, cats, lo, hi, m):
    def extendable(W):
        if len(W) > k:
            return False
        # brute force completions
        rest = [c for c in range(m) if c not in W]
        need = k - len(W)
        from itertools import combinations
        for add in combinations(rest, need):
            full = set(W) | set(add)
            if all(lo[j] <= sum(1 for c in full if cats[c] == j) <= hi[j]
                   for j in range(len(lo))):
                return True
        return False
    return extendable


def rand_approval(rng, n, m):
    return [{c: 0 for c in range(m) if rng.random() < 0.45}
            for _ in range(n)]


def rand_ranked(rng, n, m):
    ballots = []
    for _ in range(n):
        order = list(range(m))
        rng.shuffle(order)
        ballots.append({c: rng.randint(0, 2) + pos // 3
                        for pos, c in enumerate(order)
                        if rng.random() < 0.85})
    return ballots


def fnv_digest(text):
    h = 1469598103934665603
    for b in text.encode():
        h ^= b
        h = (h * 1099511628211) % (1 << 64)
    return format(h, "016x")


def main():
    results = {}

    # C1 Example 1
    ballots = [{"a": 0, "b": 1}, {"a": 0, "b": 1}, {"b": 0, "a": 1}]
    p = PACT(["a", "b"], ballots, lambda W: len(W) <= 2)
    order = p.run()
    chains = [[[list(P), str(h)] for P, h in chain] for _, chain in p.chains]
    results["c1_example1"] = {
        "order": order, "chains": chains,
        "pass": order == ["a", "b"]
        and chains == [[ [["a", "b"], "1"], [["a"], "3/2"] ],
                       [ [["a", "b"], "2"], [["b"], "3"] ]],
    }

    # C2 approval = seq-Phragmen (300 instances) + shared Rust instances
    rng = random.Random(20261228)
    mismatches = 0
    digest_lines = []
    instance_lines = []
    for t in range(300):
        n, m = rng.randint(3, 12), rng.randint(3, 9)
        k = rng.randint(1, m)
        ballots = rand_approval(rng, n, m)
        # ensure every candidate approved by someone (else completion
        # order vs Phragmen infinite-load order may differ by design)
        for c in range(m):
            if not any(c in b for b in ballots):
                ballots[rng.randrange(n)][c] = 0
        pact = PACT(list(range(m)), ballots, committee_oracle(k))
        got = pact.run()
        want = seq_phragmen(list(range(m)), ballots, k)
        if got != want:
            mismatches += 1
        digest_lines.append(",".join(map(str, got)))
        masks = []
        for b in ballots:
            mask = 0
            for c in b:
                mask |= 1 << c
            masks.append(mask)
        instance_lines.append(f"A {n} {m} {k} " + " ".join(map(str, masks)))
    results["c2_approval_phragmen"] = {
        "instances": 300, "mismatches": mismatches,
        "digest": fnv_digest("\n".join(digest_lines)),
        "pass": mismatches == 0,
    }

    # C3 IPSC brute force: ranked ties committee (200) + category caps (100)
    rng = random.Random(41297)
    viol = 0
    ipsc_lines = []
    for t in range(200):
        n, m = rng.randint(3, 8), rng.randint(3, 7)
        k = rng.randint(1, m)
        ballots = rand_ranked(rng, n, m)
        pact = PACT(list(range(m)), ballots, committee_oracle(k))
        W = pact.run()
        v = ipsc_violations(list(range(m)), ballots, W, committee_oracle(k))
        viol += len(v)
        if t < 60:  # share first 60 with Rust
            ranks = []
            for b in ballots:
                ranks.append(",".join(str(b.get(c, 99)) for c in range(m)))
            ipsc_lines.append(
                f"I {n} {m} {k} " + " ".join(map(str, sorted(W)))
                + " ; " + " ".join(ranks))
            digest_lines.append(f"ipsc{t}:{len(v)}")
    viol_cat = 0
    for t in range(100):
        n, m = rng.randint(3, 8), 6
        cats = [0, 0, 0, 1, 1, 1]
        k, lo, hi = 4, [1, 1], [3, 3]
        ballots = rand_ranked(rng, n, m)
        oracle = category_oracle(k, cats, lo, hi, m)
        pact = PACT(list(range(m)), ballots, oracle)
        W = pact.run()
        assert len(W) == k and oracle(frozenset(W))
        viol_cat += len(ipsc_violations(list(range(m)), ballots, W, oracle))
    results["c3_ipsc"] = {
        "committee_instances": 200, "committee_violations": viol,
        "category_instances": 100, "category_violations": viol_cat,
        "pass": viol == 0 and viol_cat == 0,
    }

    # C4 committee monotonicity + C5 feasibility/determinism/oracle bound
    rng = random.Random(777)
    mono_fail = feas_fail = det_fail = oracle_fail = 0
    max_oracle_ratio = Fraction(0)
    for t in range(200):
        n, m = rng.randint(3, 10), rng.randint(3, 8)
        ballots = rand_ranked(rng, n, m)
        full = PACT(list(range(m)), ballots, committee_oracle(m)).run()
        for k in range(1, m):
            got = PACT(list(range(m)), ballots, committee_oracle(k)).run()
            if got != full[:k]:
                mono_fail += 1
                break
        pact = PACT(list(range(m)), ballots, committee_oracle(m))
        again = pact.run()
        if again != full:
            det_fail += 1
        if len(full) != m:
            feas_fail += 1
        bound = m * (m + 1) // 2
        if pact.oracle_calls > bound:
            oracle_fail += 1
        max_oracle_ratio = max(max_oracle_ratio,
                               Fraction(pact.oracle_calls, bound))
    results["c4_monotonicity"] = {"instances": 200, "failures": mono_fail,
                                  "pass": mono_fail == 0}
    results["c5_feasibility_determinism_oracle"] = {
        "feasibility_failures": feas_fail, "determinism_failures": det_fail,
        "oracle_bound_failures": oracle_fail,
        "max_oracle_ratio": str(max_oracle_ratio),
        "pass": feas_fail == det_fail == oracle_fail == 0,
    }

    with open("instances.txt", "w") as f:
        f.write("\n".join(instance_lines + ipsc_lines) + "\n")
    results["c6_rust_parity"] = {
        "approval_digest": results["c2_approval_phragmen"]["digest"],
        "shared_ipsc_instances": 60,
        "note": "Rust binary recomputes both; test_pact.py compares",
    }
    results["verdict"] = ("VERIFIED" if all(
        results[c]["pass"] for c in
        ["c1_example1", "c2_approval_phragmen", "c3_ipsc",
         "c4_monotonicity", "c5_feasibility_determinism_oracle"])
        else "PARTIAL")
    with open("results.json", "w") as f:
        json.dump(results, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(results, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
