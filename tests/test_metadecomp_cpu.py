"""CPU test for MetaDecomp (arXiv:2611.33822).

Deterministic; no model, no network. Seed 20261129 throughout.
Mirrors the paper's Table 1 (main results), Table 3b (tokens),
Table 4 (ablations) and Table 7 (transfer) as relative predictions
in the synthetic clean-and-place environment.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.metadecomp import (  # noqa: E402
    Env, MetaDecompAgent, OuterLoop, ProceduralMemory, Realization,
    Schema, Task, TransitionDAG, cached_plan_agent, make_tasks,
    react_agent, run_experiment, run_transfer_experiment, train_memory,
)

SEED = 20261129
N = 200
PASS = []


def check(name, cond, detail=""):
    PASS.append((name, bool(cond), detail))
    print(("ok " if cond else "FAIL ") + name + (f" [{detail}]" if detail else ""))
    return cond


def main():
    # E1: units -- schema, DAGs, memory.
    s = Schema()
    check("E1 schema initial fields", s.fields == ("found", "possessed", "placed"),
          str(s.fields))
    check("E1 schema project unknown", s.project({"found": 1, "possessed": None, "placed": 0}) == (1, None, 0))
    check("E1 schema expand", s.expand("clean") and s.fields == ("found", "possessed", "placed", "clean"))
    check("E1 schema expand twice", not s.expand("clean"))
    dag = TransitionDAG(["search", "take", "place"],
                        [("search", "take"), ("take", "place")])
    check("E1 dag acyclic", dag.is_acyclic())
    check("E1 dag topo order", dag.topological_order() == ["search", "take", "place"])
    cyc = TransitionDAG(["a", "b"], [("a", "b"), ("b", "a")])
    check("E1 cyclic dag rejected", not cyc.is_acyclic())
    mem = ProceduralMemory(Schema())
    # Under the coarse schema (no clean field) a cleaning realization
    # is invisible: its endpoints coincide, so it is not stored. That
    # is the paper's motivating example -- possession alone merges
    # histories needing different continuations.
    mem.add_realization(Realization(
        {"found": 1, "possessed": 1, "placed": 0, "clean": 0},
        {"found": 1, "possessed": 1, "placed": 0, "clean": 1},
        ["clean"]))
    check("E1 coarse schema hides cleaning", mem.n_methods() == 0,
          f"methods={mem.n_methods()}")
    mem.schema.expand("clean")
    mem.add_realization(Realization(
        {"found": 1, "possessed": 1, "placed": 0, "clean": 0},
        {"found": 1, "possessed": 1, "placed": 0, "clean": 1},
        ["clean"]))
    check("E1 memory stores method", mem.n_methods() == 1,
          f"methods={mem.n_methods()}")
    mem.add_realization(Realization(
        {"found": 1, "possessed": 1, "placed": 0, "clean": 0},
        {"found": 1, "possessed": 1, "placed": 0, "clean": 1},
        ["scrub"]))
    check("E1 two methods one pair", mem.n_methods() == 2)
    # Reprojection splits methods when the schema gains a field.
    s2 = Schema(("found", "possessed", "placed", "clean"))
    mem.reproject(s2)
    check("E1 reprojection keeps methods", mem.n_methods() == 2)
    mem.add_realization(Realization(
        {"found": 1, "possessed": 1, "placed": 0, "clean": 1},
        {"found": 1, "possessed": 1, "placed": 1, "clean": 1},
        ["place"]))
    paths = mem.reachable_paths((1, 1, 0, 0), {"placed": 1})
    check("E1 recall finds path", len(paths) >= 1,
          f"paths={len(paths)}")

    # E2-E4: main experiment.
    results = run_experiment(n_tasks=N, seed=SEED)
    m = results["methods"]
    for name, v in sorted(m.items()):
        print(f"  {name}: success={v['success_rate']:.3f} "
              f"tokens={v['mean_tokens']:.0f} steps={v['mean_steps']:.2f}")
    print(f"  memory: {results['memory']}")
    full = m["metadecomp"]
    check("E2 full beats react",
          full["success_rate"] >= m["react"]["success_rate"] + 0.03,
          f"{full['success_rate']:.3f} vs {m['react']['success_rate']:.3f}")
    check("E2 full beats cached plan",
          full["success_rate"] >= m["cached_plan"]["success_rate"] + 0.03,
          f"{full['success_rate']:.3f} vs {m['cached_plan']['success_rate']:.3f}")
    check("E2 full cheaper than react",
          full["mean_tokens"] <= 0.85 * m["react"]["mean_tokens"],
          f"{full['mean_tokens']:.0f} vs {m['react']['mean_tokens']:.0f}")
    check("E3 fixed schema worse",
          m["fixed_schema"]["success_rate"] <= full["success_rate"] - 0.01,
          f"{m['fixed_schema']['success_rate']:.3f} vs {full['success_rate']:.3f}")
    check("E3 no reprojection worse",
          m["no_reprojection"]["success_rate"] <= full["success_rate"] - 0.01,
          f"{m['no_reprojection']['success_rate']:.3f} vs {full['success_rate']:.3f}")
    check("E3 no links worse",
          m["no_links"]["success_rate"] <= full["success_rate"] - 0.01,
          f"{m['no_links']['success_rate']:.3f} vs {full['success_rate']:.3f}")
    check("E3 no refinement worse",
          m["no_refinement"]["success_rate"] <= full["success_rate"] - 0.01,
          f"{m['no_refinement']['success_rate']:.3f} vs {full['success_rate']:.3f}")
    check("E4 schema expanded",
          "clean" in results["memory"]["schema_fields"],
          str(results["memory"]["schema_fields"]))
    check("E4 memory learned methods",
          results["memory"]["n_methods"] >= 4,
          f"n_methods={results['memory']['n_methods']}")

    # E5: transfer (Table 7 analogue).
    tr = run_transfer_experiment(n_tasks=150, seed=SEED)
    for name, v in tr.items():
        print(f"  transfer {name}: visible={v['visible']:.3f} "
              f"hidden={v['hidden']:.3f} delta={v['delta_pp']:+.1f}pp "
              f"tokens {v['visible_tokens']:.0f} vs {v['hidden_tokens']:.0f}")
    check("E5 high coverage helps", tr["high"]["delta_pp"] > 0,
          f"{tr['high']['delta_pp']:+.1f}pp")
    check("E5 partial coverage does not help",
          tr["partial"]["delta_pp"] <= 0,
          f"{tr['partial']['delta_pp']:+.1f}pp")
    check("E5 partial coverage costs tokens",
          tr["partial"]["visible_tokens"] > tr["partial"]["hidden_tokens"],
          f"{tr['partial']['visible_tokens']:.0f} vs "
          f"{tr['partial']['hidden_tokens']:.0f}")
    check("E5 low coverage neutral", abs(tr["low"]["delta_pp"]) < 5,
          f"{tr['low']['delta_pp']:+.1f}pp")

    # E6: determinism.
    r2 = run_experiment(n_tasks=N, seed=SEED)
    check("E6 determinism",
          r2["methods"] == results["methods"]
          and r2["memory"] == results["memory"])

    failed = [n for n, ok, _ in PASS if not ok]
    print()
    if failed:
        print(f"FAILED: {len(failed)} checks: {failed}")
        return 1
    print(f"ALL CHECKS PASSED ({len(PASS)} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
