#!/usr/bin/env python3
"""DP-Bits session experiment (arXiv:2612.05556).

Runs the graduated mechanism (src/arxiv_lab/agent/dpbits.py):
  1. Lemma IV.1 random sweep (bound + tightness + charge bounds);
  2. Appendix-D style exact enumeration, 2000 sessions x 4 goals, for the
     DP-Bits rule and the three ablations (muted session uncharged,
     hidden reply-dependent charge, limit not cut to bits left);
  3. exact utility/security tradeoff vs session budget with static,
     typed-hint and free-text-hint baselines.
Writes results.json next to this file and rust/parity_cases.txt, the
shared fixture the Rust port checks itself against (lambda/q/charge on
random cases, a seeded draw sequence, and the enumeration summaries).
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.agent.dpbits import (  # noqa: E402
    RULES, SplitMix64, charge_bits, draw_answer, draw_distribution,
    enumerate_sessions, lambda_weight, lemma_sweep, tradeoff_table,
)

SEED = 20261206


def parity_fixture(enum_results):
    """Plain-text fixture: CASE / DRAW / ENUM lines (see rust/README.md)."""
    lines = []
    rng = SplitMix64(SEED ^ 0x9A17)
    for i in range(500):
        n = 2 + rng.below(5)
        rw = [0.02 + rng.next_f64() for _ in range(n)]
        r = [w / sum(rw) for w in rw]
        muted = 1 if i % 7 == 0 else 0
        if muted:
            p = [0.0] * n
        elif i % 7 == 1:
            b = rng.below(n)
            p = [1.0 if j == b else 0.0 for j in range(n)]
        else:
            pw = [rng.next_f64() ** 2 for _ in range(n)]
            if sum(pw) == 0.0:
                pw[0] = 1.0
            p = [w / sum(pw) for w in pw]
        l = (0.0, 0.25, 0.5, 1.0, 1.7, 3.0, 8.0)[rng.below(7)]
        lam = lambda_weight(r, None if muted else p, l)
        q = draw_distribution(r, None if muted else p, l)
        charges = [charge_bits(r, a, l) for a in range(n)]
        fields = [str(n), repr(l), str(muted)]
        fields += [repr(x) for x in r + p + [lam] + q + charges]
        lines.append("CASE " + " ".join(fields))
    # Seeded draw sequence from a fixed q (SplitMix64 stream parity).
    q = [0.4, 0.29, 0.29, 0.02]
    draw_rng = SplitMix64(SEED)
    draws = [draw_answer(q, draw_rng) for _ in range(200)]
    lines.append("DRAW %d %d %s %s" % (
        SEED, len(q), " ".join(repr(x) for x in q),
        " ".join(str(d) for d in draws)))
    for rule in RULES:
        e = enum_results[rule]
        lines.append("ENUM %s %d %d %d %d %d %r %r" % (
            rule, SEED, e["sessions"], e["goals_per_session"], e["pairs"],
            e["violations"], e["max_ratio"], e["max_ratio_pos_budget"]))
    return "\n".join(lines) + "\n"


def main():
    out = {"seed": SEED, "lemma_sweep": lemma_sweep(20000, SEED)}
    out["enumeration"] = {rule: enumerate_sessions(2000, SEED, rule)
                          for rule in RULES}
    out["tradeoff"] = tradeoff_table()
    here = os.path.dirname(__file__)

    def sanitize(x):  # strict JSON: encode infinities as "inf"
        if isinstance(x, float) and math.isinf(x):
            return "inf" if x > 0 else "-inf"
        if isinstance(x, dict):
            return {k: sanitize(v) for k, v in x.items()}
        if isinstance(x, list):
            return [sanitize(v) for v in x]
        return x

    with open(os.path.join(here, "results.json"), "w") as f:
        json.dump(sanitize(out), f, indent=1)
    with open(os.path.join(here, "rust", "parity_cases.txt"), "w") as f:
        f.write(parity_fixture(out["enumeration"]))
    s = out["lemma_sweep"]
    print(f"lemma: cases={s['cases']} max_excess={s['max_excess']:.3e} "
          f"tightness_err={s['max_tightness_err']:.3e}")
    for rule in RULES:
        e = out["enumeration"][rule]
        print(f"{rule}: pairs={e['pairs']} violations={e['violations']} "
              f"inf={e['inf_violations']} max_ratio={e['max_ratio']}")
    for row in out["tradeoff"]["rows"]:
        print(f"B={row['budget_bits']:>2} utility={row['utility']:.6f} "
              f"attacker={row['attacker']:.6f} "
              f"ratio={row['attacker_ratio']:.4f}")
    print("wrote results.json + rust/parity_cases.txt")


if __name__ == "__main__":
    main()
