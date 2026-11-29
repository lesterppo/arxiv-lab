"""Generate parity cases for the Rust port of metadecomp.py.

Writes rust/tests/parity_cases.txt with three sections:
  eff|op|f0,f1,f2,f3,f4,f5|0/1   -- effect_satisfied (pure function)
  dag|op1,op2|a>b,c>d|0/1       -- TransitionDAG.is_acyclic
  mem|u|v|op1,op2               -- a trained procedural memory dump
  recall|state|op1,op2|NONE     -- reachable-path recall on that memory

Value encoding (same as the Rust port): 0 unknown, 1 false, 2 true,
3 grime A, 4 grime B, 5 grime heat, 6 grime none. Fields are ordered
found, possessed, placed, clean, open, grime.
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from arxiv_lab.agent.metadecomp import (  # noqa: E402
    ALL_FIELDS,
    OPS,
    OuterLoop,
    ProceduralMemory,
    Realization,
    Schema,
    TransitionDAG,
    _effect_satisfied,
    train_memory,
)

SEED = 20261129
OUT = os.path.join(os.path.dirname(__file__), "rust", "tests", "parity_cases.txt")

VALS_BOOL = [None, 0, 1]
VALS_GRIME = [None, "A", "B", "heat", "none"]


def encode(obs):
    out = []
    for f in ALL_FIELDS:
        v = obs.get(f)
        if v is None:
            out.append(0)
        elif f == "grime":
            out.append({"A": 3, "B": 4, "heat": 5, "none": 6}[v])
        else:
            out.append(2 if v == 1 else 1)
    return ",".join(str(x) for x in out)


def encode_state(state, fields):
    """Encode a projected state tuple (schema-field order) numerically."""
    out = []
    for f, v in zip(fields, state):
        if v is None:
            out.append(0)
        elif f == "grime":
            out.append({"A": 3, "B": 4, "heat": 5, "none": 6}[v])
        else:
            out.append(2 if v == 1 else 1)
    return ",".join(str(x) for x in out)


def main():
    rng = random.Random(SEED)
    lines = []

    # --- effect_satisfied cases (200 random obs x random op) ---
    ops = list(OPS)
    for _ in range(200):
        op = rng.choice(ops)
        obs = {}
        for f in ALL_FIELDS:
            if f == "grime":
                obs[f] = rng.choice(VALS_GRIME)
            else:
                obs[f] = rng.choice(VALS_BOOL)
        lines.append(
            f"eff|{op}|{encode(obs)}|{1 if _effect_satisfied(op, obs) else 0}"
        )

    # --- DAG acyclicity cases ---
    dag_cases = [
        (["search", "take", "place"], [("search", "take"), ("take", "place")]),
        (["clean", "place"], [("clean", "place"), ("place", "clean")]),
        (["search", "take"], []),
        (["search", "take", "clean", "place"],
         [("search", "take"), ("take", "clean"), ("clean", "place")]),
        (["clean", "place", "clean"], [("clean", "place"), ("place", "clean")]),
        (["search"], [("search", "search")]),
        (["take", "clean", "scrub"], [("take", "scrub"), ("take", "clean")]),
    ]
    for ops_list, edges in dag_cases:
        dag = TransitionDAG(ops_list, edges)
        lines.append(
            "dag|" + ",".join(ops_list) + "|"
            + ",".join(f"{a}>{b}" for a, b in edges) + "|"
            + ("1" if dag.is_acyclic() else "0")
        )
    # 20 random DAGs over the 7 ops.
    for _ in range(20):
        k = rng.randint(1, 4)
        chosen = rng.sample(ops, k)
        edges = []
        for _ in range(rng.randint(0, k)):
            a, b = rng.choice(chosen), rng.choice(chosen)
            edges.append((a, b))
        dag = TransitionDAG(chosen, edges)
        lines.append(
            "dag|" + ",".join(chosen) + "|"
            + ",".join(f"{a}>{b}" for a, b in edges) + "|"
            + ("1" if dag.is_acyclic() else "0")
        )

    # --- Trained memory dump + recall cases ---
    outer = OuterLoop()
    train_memory(outer, seed=SEED)
    schema = outer.schema
    lines.append("schema|" + ",".join(schema.fields))
    for (u, v), dags in outer.memory.methods.items():
        for dag in dags:
            lines.append(
                "mem|" + encode_state(u, schema.fields)
                + "|" + encode_state(v, schema.fields)
                + "|" + ",".join(dag.ops)
            )
    # Recall queries: every method endpoint state, plus 40 random states.
    queries = set()
    for (u, v) in outer.memory.methods:
        queries.add(u)
        queries.add(v)
    for _ in range(40):
        queries.add(tuple(
            rng.choice([None, "A", "B", "heat", "none"])
            if f == "grime" else rng.choice([None, 0, 1])
            for f in schema.fields
        ))
    for state in sorted(queries, key=str):
        paths = outer.memory.reachable_paths(state, {"placed": 1})
        if not paths:
            expected = "NONE"
        else:
            ops_out = []
            for dag in paths[0][1]:
                ops_out.extend(dag.ops)
            expected = ",".join(ops_out) if ops_out else "EMPTY"
        lines.append(
            "recall|"
            + encode_state(state, schema.fields)
            + "|"
            + expected
        )

    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} parity cases to {OUT}")
    print(f"schema: {schema.fields}, methods: {outer.memory.n_methods()}, "
          f"states: {outer.memory.n_states()}")


if __name__ == "__main__":
    main()
