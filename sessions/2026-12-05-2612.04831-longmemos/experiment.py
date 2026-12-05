#!/usr/bin/env python3
"""LongMemOS session experiment (arXiv:2612.04831).

Runs the graduated mechanism (src/arxiv_lab/memory/longmemos.py) on the
seeded synthetic multi-session world: base benchmark (200 users x 240
turns) + summary generosity sweep + unseen-phrasing sensitivity.
Writes results.json next to this file.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.memory.longmemos import run_benchmark  # noqa: E402


def main():
    out = {
        "base_200u": run_benchmark(users=200, turns=240, seed=20261205),
        "summary_cap96_eps0_100u": run_benchmark(
            users=100, summary_capacity=96, summary_eps=0.0),
        "summary_cap96_eps010_100u": run_benchmark(
            users=100, summary_capacity=96, summary_eps=0.10),
        "unseen010_100u": run_benchmark(users=100, unseen_prob=0.10),
        "unseen030_100u": run_benchmark(users=100, unseen_prob=0.30),
    }
    path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    for label, r in out.items():
        lm = r["longmemos"]
        print(f"{label}: longmemos cur={lm['current_acc']:.4f} "
              f"upd={lm['updated_acc']:.4f} prev={lm['previous_acc']:.4f} | "
              f"rag_top1 cur={r['rag_top1']['current_acc']:.4f} "
              f"upd={r['rag_top1']['updated_acc']:.4f} | "
              f"summary cur={r['rolling_summary']['current_acc']:.4f}")
    print("wrote", path)


if __name__ == "__main__":
    main()
