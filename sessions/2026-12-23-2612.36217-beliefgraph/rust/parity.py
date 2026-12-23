#!/usr/bin/env python3
"""Python-vs-Rust parity sweep: random write sequences, compare
decisions + final serving. 0 mismatches required."""
import random, subprocess, sys
sys.path.insert(0, "../../../src")
from arxiv_lab.memory.beliefgraph import BeliefGraph

rng = random.Random(20261223)
ENT = [f"e{i}" for i in range(12)]
TOPICS = ["finance", "ops", "procurement"]
ATTRS = {"budget_cap": ["$1.2M", "$800k", 1500000, "$900k"],
         "vendor_cost": [500000, 900000, 1300000],
         "status": ["green", "red", "amber"],
         "deadline": ["2026-Q3", "Q3", "2026-Q4"]}
AUTHORS = ["alice", "bob", "carol"]

def fmt(v):
    return f"n:{float(v)}" if isinstance(v, (int, float)) else f"s:{v}"

def main(n_seq=300):
    mismatches = 0
    for seq in range(n_seq):
        ops = []
        for ts in range(rng.randint(5, 40)):
            attr = rng.choice(list(ATTRS))
            ops.append((rng.choice(ENT), rng.choice(TOPICS), attr,
                        rng.choice(ATTRS[attr]), rng.choice(AUTHORS), ts))
        bg = BeliefGraph(owners={"finance": "alice"},
                         implications=[("budget_cap", "vendor_cost",
                                        lambda cap, cost: cost > cap)])
        for e, t, a, v, au, ts in ops:
            bg.write(e, t, a, v, au, ts)
        py_lines = [f"decision {d.new_id} {d.old_id} {d.kind} {d.outcome}"
                    for d in bg.decisions]
        queries = [(e, a) for e in ENT for a in ATTRS]
        for e, a in queries:
            for v, au, st in bg.serve(e, a):
                py_lines.append(f"{e} {a} {fmt(v)} {au} {st}")
        inp = [f"W {e} {t} {a} {fmt(v)} {au} {ts}" for e, t, a, v, au, ts in ops]
        inp.append("D")
        inp += [f"S {e} {a}" for e, a in queries]
        out = subprocess.run(["./target/release/beliefgraph", "parity"],
                             input="\n".join(inp), capture_output=True,
                             text=True, check=True).stdout.strip().splitlines()
        # rust prints n:1200000 vs python n:1200000.0 -- normalize floats
        def norm(line):
            parts = line.split()
            return " ".join(f"n:{float(p[2:])}" if p.startswith("n:") else p
                            for p in parts)
        if [norm(x) for x in py_lines] != [norm(x) for x in out]:
            mismatches += 1
            if mismatches == 1:
                print("MISMATCH seq", seq)
                for a, b in zip(py_lines, out):
                    if norm(a) != norm(b):
                        print(" py:", a, "\n rs:", b)
    print(f"parity sequences={n_seq} mismatches={mismatches}")
    assert mismatches == 0

if __name__ == "__main__":
    main()
