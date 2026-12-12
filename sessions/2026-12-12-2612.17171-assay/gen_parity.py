#!/usr/bin/env python3
"""Generate parity cases and Python-expected signatures for the Rust port."""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.agent.assay import (PairedSPRT, PrefixTree, naive_keep,
                                   selection_metrics, sign_test_p)
rng = random.Random(20261212)
cases, expected = [], []
for _ in range(300):
    n_traj = rng.randint(5, 80)
    length = rng.randint(3, 10)
    depth = rng.randint(0, length)
    min_count = rng.randint(1, 4)
    trajs = []
    tree = PrefixTree()
    for _ in range(n_traj):
        p = rng.choice([0.3, 0.5, 0.7])
        traj = [1 if rng.random() < p else 0 for _ in range(length)]
        success = sum(traj) >= (length + 1) // 2 if rng.random() < 0.8 \
            else rng.random() < 0.5
        trajs.append((traj, int(success)))
        tree.add(traj, bool(success))
    div = tree.divergence_nodes(depth, min_count=min_count)
    # SPRT pair sequence: 1=edit wins, -1=edit loses, 0=tie
    m = rng.randint(0, 120)
    pw = rng.choice([0.05, 0.15, 0.3])
    pl = rng.choice([0.02, 0.1, 0.25])
    codes = []
    for _ in range(m):
        r = rng.random()
        codes.append(1 if r < pw else (-1 if r < pw + pl else 0))
    sprt = PairedSPRT(alpha=0.10, beta=0.15, theta1=0.75)
    pairs = [(c == 1, c == -1) for c in codes]
    keep, used = sprt.run(pairs)
    wins, losses = rng.randint(0, 30), rng.randint(0, 30)
    r0, r1 = round(rng.random(), 6), round(rng.random(), 6)
    n0, n1 = rng.randint(10, 200), rng.randint(10, 200)
    nkeep, z = naive_keep(r0, n0, r1, n1)
    kept = [rng.random() < 0.4 for _ in range(40)]
    ben = [rng.random() < 0.35 for _ in range(40)]
    met = selection_metrics(kept, ben)
    cases.append((n_traj, depth, min_count, trajs, codes, wins, losses,
                  r0, n0, r1, n1, kept, ben))
    div_sig = ";".join("%s:%d:%d" % ("".join(map(str, pfx)), n, s)
                       for pfx, n, s in div) or "-"
    expected.append(
        "SIG %s %d %d %.12e %d %d %d %.12e %d %.12e %.12e %.12e %.12e" % (
            div_sig, int(keep), used, sprt.llr, sprt.wins, sprt.losses,
            sprt.ties, sign_test_p(wins, losses), int(nkeep), z,
            met["precision"], met["f1"], met["false_keep_rate"]))
os.makedirs(os.path.join(os.path.dirname(__file__), "rust"), exist_ok=True)
with open(os.path.join(os.path.dirname(__file__), "rust", "parity_cases.txt"), "w") as fh:
    for (n_traj, depth, min_count, trajs, codes, wins, losses,
         r0, n0, r1, n1, kept, ben) in cases:
        fh.write(f"CASE {n_traj} {depth} {min_count}\n")
        for traj, success in trajs:
            fh.write("T " + "".join(map(str, traj)) + f" {success}\n")
        fh.write("PAIRS " + " ".join(map(str, codes)) + "\n")
        fh.write(f"SIGN {wins} {losses}\nNAIVE {r0} {n0} {r1} {n1}\n")
        fh.write("MET " + "".join("1" if k else "0" for k in kept) + " " +
                 "".join("1" if b else "0" for b in ben) + "\n")
with open(os.path.join(os.path.dirname(__file__), "parity_expected.txt"), "w") as fh:
    fh.write("\n".join(expected) + "\n")
print("cases", len(cases))
