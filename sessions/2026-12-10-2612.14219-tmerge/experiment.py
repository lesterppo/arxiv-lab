"""TMerge (arXiv:2612.14219) live test -- validated replay vs naive merge.

PREREGISTERED VERDICT CRITERIA (written before first run, 2026-12-10):
  SUPPORTED iff ALL of:
    (a) TMerge final workspace == serial oracle in >= 99% of all groups;
    (b) merge-phase model calls (re-calls) strictly fewer than full serial
        re-execution (i.e. mean recall fraction < 1.0) in low (p=0.2) and
        moderate (p=0.5) conflict regimes;
    (c) naive-merge correctness materially lower than TMerge under
        conflict (gap >= 20 percentage points at p=0.9).
  NEGATIVE if TMerge correctness < naive correctness, or no model-call
  savings in low/moderate conflict.
  INCONCLUSIVE if the design cannot discriminate (e.g. naive merge also
  ~perfect under high conflict, so correctness differences are untestable).

Design: random task groups. Each group: 2-5 agents, 4-10 steps each.
Workspace = 4 shared "hot" keys + 6 private keys per agent. Each step
reads 1-3 keys and writes 1 key; each key is drawn from the hot set with
probability p (conflict rate) else from the agent's private set.
p in {0.0, 0.2, 0.5, 0.9}, 400 groups per regime, seeded.
Costs simulated: model call = 100, tool call = 1 (see tmerge.py).
Wall cost: serial = all steps sequentially; concurrent = longest agent;
merge adds 1 tool re-execution/step + 100 per model re-call (TMerge).

Note on accounting: TMerge's *total* model calls (speculative concurrent
phase + merge re-calls) exceed serial's; the claimed win is wall-clock
(parallel phase) plus avoiding a full serial re-execution at merge time.
Both numbers are reported.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from arxiv_lab.multiagent.tmerge import (
    AgentTask, Step, naive_merge, serial_execute, tmerge,
)

HOT = 4
PRIVATE = 6
REGIMES = [0.0, 0.2, 0.5, 0.9]
GROUPS_PER_REGIME = 400
SEED = 261214219


def make_group(rng, p_conflict):
    n_agents = rng.randint(2, 5)
    n_keys = HOT + PRIVATE * n_agents
    initial = tuple(rng.randint(0, 99) for _ in range(n_keys))
    tasks = []
    for a in range(n_agents):
        private = list(range(HOT + PRIVATE * a, HOT + PRIVATE * (a + 1)))

        def pick():
            if rng.random() < p_conflict:
                return rng.randrange(HOT)
            return rng.choice(private)

        steps = []
        for _ in range(rng.randint(4, 10)):
            reads = tuple(pick() for _ in range(rng.randint(1, 3)))
            steps.append(Step(reads, pick(), rng.randint(0, 999)))
        tasks.append(AgentTask(a, tuple(steps)))
    return tasks, initial


def run_regime(p, rng, parity_sink=None):
    agg = dict(groups=0, steps=0, naive_ok=0, tmerge_ok=0, recalls=0,
               reused=0, serial_wall=0, naive_wall=0, tmerge_wall=0,
               by_agents={})
    for g in range(GROUPS_PER_REGIME):
        tasks, initial = make_group(rng, p)
        oracle = serial_execute(tasks, initial)
        naive = naive_merge(tasks, initial)
        tm = tmerge(tasks, initial)
        n = sum(len(t.steps) for t in tasks)
        agg["groups"] += 1
        agg["steps"] += n
        agg["naive_ok"] += naive.final == oracle.final
        agg["tmerge_ok"] += tm.final == oracle.final
        agg["recalls"] += tm.merge_model_calls
        agg["reused"] += tm.reused
        agg["serial_wall"] += oracle.wall_cost
        agg["naive_wall"] += naive.wall_cost
        agg["tmerge_wall"] += tm.wall_cost
        slot = agg["by_agents"].setdefault(
            str(len(tasks)), dict(groups=0, naive_ok=0, tmerge_ok=0,
                                  recalls=0, steps=0))
        slot["groups"] += 1
        slot["naive_ok"] += naive.final == oracle.final
        slot["tmerge_ok"] += tm.final == oracle.final
        slot["recalls"] += tm.merge_model_calls
        slot["steps"] += n
        if parity_sink is not None and g % 5 == 0 and g < 375:
            # 75 cases per regime, 300 total, evenly across conflict rates
            parity_sink.append((tasks, initial, oracle, naive, tm))
    out = {
        "p_conflict": p,
        "groups": agg["groups"],
        "mean_steps_per_group": agg["steps"] / agg["groups"],
        "naive_correct_rate": agg["naive_ok"] / agg["groups"],
        "tmerge_correct_rate": agg["tmerge_ok"] / agg["groups"],
        "recall_fraction": agg["recalls"] / agg["steps"],
        "merge_model_saved_fraction_vs_serial_rerun":
            1.0 - agg["recalls"] / agg["steps"],
        "mean_recalls_per_group": agg["recalls"] / agg["groups"],
        "tmerge_speedup_vs_serial_wall":
            agg["serial_wall"] / agg["tmerge_wall"],
        "naive_speedup_vs_serial_wall":
            agg["serial_wall"] / agg["naive_wall"],
        "by_agent_count": {
            k: {"groups": v["groups"],
                "naive_correct_rate": v["naive_ok"] / v["groups"],
                "tmerge_correct_rate": v["tmerge_ok"] / v["groups"],
                "recall_fraction": v["recalls"] / v["steps"]}
            for k, v in sorted(agg["by_agents"].items())},
    }
    return out


def write_parity(cases, path):
    """Token-stream parity cases for the Rust port (see rust/README.md)."""
    lines = []
    for tasks, initial, oracle, naive, tm in cases:
        lines.append(f"CASE {len(initial)} {len(tasks)}")
        lines.append("INIT " + " ".join(map(str, initial)))
        for t in tasks:
            lines.append(f"AGENT {t.agent_id} {len(t.steps)}")
            for s in t.steps:
                lines.append(
                    f"STEP {s.write_key} {s.salt} {len(s.read_keys)} "
                    + " ".join(map(str, s.read_keys)))
        lines.append("SERIAL " + " ".join(map(str, oracle.final)))
        lines.append("NAIVE " + " ".join(map(str, naive.final)))
        lines.append("TMERGE " + " ".join(map(str, tm.final)))
        lines.append(f"COUNTS {tm.merge_model_calls} {tm.reused} "
                     f"{tm.wall_cost} {naive.wall_cost} {oracle.wall_cost}")
        lines.append("END")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    rng = random.Random(SEED)
    parity = []
    regimes = [run_regime(p, rng, parity) for p in REGIMES]
    total_groups = sum(r["groups"] for r in regimes)
    overall_tm = sum(r["tmerge_correct_rate"] * r["groups"]
                     for r in regimes) / total_groups
    overall_naive = sum(r["naive_correct_rate"] * r["groups"]
                        for r in regimes) / total_groups
    by_p = {r["p_conflict"]: r for r in regimes}

    crit_a = overall_tm >= 0.99
    crit_b = all(by_p[p]["recall_fraction"] < 1.0 for p in (0.2, 0.5))
    crit_c = (by_p[0.9]["tmerge_correct_rate"]
              - by_p[0.9]["naive_correct_rate"]) >= 0.20
    if overall_tm < overall_naive or not crit_b:
        verdict = "NEGATIVE"
    elif by_p[0.9]["naive_correct_rate"] >= 0.99:
        verdict = "INCONCLUSIVE"
    elif crit_a and crit_b and crit_c:
        verdict = "SUPPORTED"
    else:
        verdict = "INCONCLUSIVE"

    results = {
        "paper": "arXiv:2612.14219 TMerge",
        "seed": SEED,
        "groups_per_regime": GROUPS_PER_REGIME,
        "model_cost": 100, "tool_cost": 1,
        "regimes": regimes,
        "overall_tmerge_correct_rate": overall_tm,
        "overall_naive_correct_rate": overall_naive,
        "criteria": {"a_tmerge_ge_99pct": crit_a,
                     "b_recall_fraction_lt_1_low_mod": crit_b,
                     "c_naive_gap_ge_20pp_at_p09": crit_c},
        "verdict": verdict,
    }
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    write_parity(parity, os.path.join(here, "parity_cases.txt"))
    write_parity(parity, os.path.join(here, "rust", "parity_cases.txt"))

    for r in regimes:
        print(f"p={r['p_conflict']:.1f} naive_ok={r['naive_correct_rate']:.4f} "
              f"tmerge_ok={r['tmerge_correct_rate']:.4f} "
              f"recall_frac={r['recall_fraction']:.4f} "
              f"saved={r['merge_model_saved_fraction_vs_serial_rerun']:.4f} "
              f"speedup_tm={r['tmerge_speedup_vs_serial_wall']:.3f}x "
              f"speedup_naive={r['naive_speedup_vs_serial_wall']:.3f}x "
              f"mean_steps={r['mean_steps_per_group']:.1f}")
    print(f"overall tmerge_ok={overall_tm:.4f} naive_ok={overall_naive:.4f}")
    print(f"criteria a={crit_a} b={crit_b} c={crit_c} VERDICT={verdict}")
    print(f"parity cases: {len(parity)}")
    assert verdict == "SUPPORTED", "preregistered criteria not met"
    return results


if __name__ == "__main__":
    main()
