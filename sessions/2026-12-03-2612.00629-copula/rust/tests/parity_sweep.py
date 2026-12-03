"""Python-vs-Rust parity sweep for the Copula port.

Compares, with 0 mismatches required (exact equality on ints,
bools, and floats -- the two implementations share the RNG, the
draw order, and the float discipline, so bit-identical results are
expected, not approximate):
  1. SplitMix64 streams (3 seeds x 1000 draws: exact u64, uniforms
     and Irwin-Hall normals).
  2. Single runs (4 policies x 4 DAGs x 10 seeds x 2 plans):
     values, call values, output, costs, executed flags, hits.
  3. A/B pairs (200 seeds x shared/independent): base/edit runs and
     the difference.
  4. Replicate sets (50 sets x 4 policies x 8 replicates): outputs
     and means.
  5. Full experiments (dist/ab/replicates at n=200, plus savings
     and nonmodel): every metric field.

Run:  python3 tests/parity_sweep.py   (from the rust/ directory)
Requires the release binary at ./target/release/copula
(build first: cargo build --release --offline).
"""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))), "src"))

import arxiv_lab.harness.copula as copula

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "..", "target", "release", "copula")


def run_bin(*args):
    return subprocess.check_output([BIN, *args]).decode()


def py_run(dag, policy, seed, plan=None):
    store = copula.Store(seed)
    return copula.run_dag(dag, policy, store, seed, plan=plan)


def check_run(py, rs, where):
    """Exact comparison of one run_dag result dict vs Rust JSON."""
    bad = 0
    for k in ("values", "call_values", "output", "cost_tokens",
              "cost_cpu", "executed", "hits"):
        if py[k] != rs[k]:
            bad += 1
            print("run mismatch %s %s: py %r vs rs %r" % (where, k, py[k], rs[k]))
    return bad


def check_rng():
    bad = 0
    for seed in (1, 20261203, 999983):
        out = json.loads(run_bin("parity", "rng", str(seed), "1000"))
        rng = copula.SplitMix64(seed)
        for i, v in enumerate(out["u64"]):
            if v != rng.next_u64():
                bad += 1
                print("rng u64 mismatch seed=%d i=%d" % (seed, i))
                break
        rng = copula.SplitMix64(seed)
        for i, v in enumerate(out["uniform"]):
            if v != rng.uniform():
                bad += 1
                print("rng uniform mismatch seed=%d i=%d: %r vs %r" % (seed, i, v, rng.uniform()))
                break
        rng = copula.SplitMix64(seed)
        for i, v in enumerate(out["normal"]):
            if v != rng.normal01():
                bad += 1
                print("rng normal mismatch seed=%d i=%d" % (seed, i))
                break
    print("rng streams: %s (%d mismatches)" % ("OK" if bad == 0 else "FAIL", bad))
    return bad


def check_runs():
    bad = 0
    n = 0
    dags = {"ab": copula.AB_DAG, "pipeline": copula.PIPELINE_DAG,
            "repair": copula.REPAIR_DAG, "nonmodel": copula.NONMODEL_DAG}
    for dag_name, dag in dags.items():
        for policy in copula.POLICIES:
            for seed in range(copula.CANONICAL_SEED, copula.CANONICAL_SEED + 10):
                for plan in (None, [0, 0]):
                    args = ["parity", "run", str(seed), policy, dag_name]
                    if plan is not None:
                        args += [str(i) for i in plan]
                    out = json.loads(run_bin(*args))
                    py = py_run(dag, policy, seed, plan=plan)
                    n += 1
                    bad += check_run(py, out, "%s %s %d %s" % (dag_name, policy, seed, plan))
    print("single runs (%d cases): %s (%d mismatches)" % (n, "OK" if bad == 0 else "FAIL", bad))
    return bad


def check_ab():
    bad = 0
    for seed in range(copula.CANONICAL_SEED, copula.CANONICAL_SEED + 200):
        for policy in ("shared", "independent"):
            out = json.loads(run_bin("parity", "ab", str(seed), policy))
            base, edit = copula.run_ab_pair(
                copula.AB_DAG, seed, {copula.AB_CHANGED}, copula.AB_DELTA, policy)
            bad += check_run(base, out["base"], "ab base %d %s" % (seed, policy))
            bad += check_run(edit, out["edit"], "ab edit %d %s" % (seed, policy))
            if out["difference"] != edit["output"] - base["output"]:
                bad += 1
                print("ab difference mismatch %d %s" % (seed, policy))
    print("A/B pairs (400 cases): %s (%d mismatches)" % ("OK" if bad == 0 else "FAIL", bad))
    return bad


def check_replicates():
    bad = 0
    for seed in range(copula.CANONICAL_SEED, copula.CANONICAL_SEED + 50):
        for policy in copula.POLICIES:
            out = json.loads(run_bin("parity", "replicates", str(seed), policy, "8"))
            py = copula.run_replicate_set(copula.AB_DAG, seed, policy, 8)
            if out["outputs"] != py:
                bad += 1
                print("replicates mismatch %d %s" % (seed, policy))
            if out["mean"] != copula._mean(py):
                bad += 1
                print("replicates mean mismatch %d %s" % (seed, policy))
    print("replicate sets (200 cases): %s (%d mismatches)" % ("OK" if bad == 0 else "FAIL", bad))
    return bad


def check_metrics(py, rs, where):
    bad = 0
    for k, v in py.items():
        rv = rs[k]
        if v != rv:
            bad += 1
            print("metric mismatch %s %s: py %r vs rs %r" % (where, k, v, rv))
    return bad


def check_experiments():
    bad = 0
    seed0 = copula.CANONICAL_SEED
    out = json.loads(run_bin("parity", "experiment", "dist", str(seed0), "200"))
    bad += check_metrics(copula.experiment_distribution(n_runs=200, seed0=seed0), out, "dist")
    out = json.loads(run_bin("parity", "experiment", "ab", str(seed0), "200"))
    bad += check_metrics(copula.experiment_ab(n_pairs=200, seed0=seed0), out, "ab")
    out = json.loads(run_bin("parity", "experiment", "replicates", str(seed0), "200"))
    bad += check_metrics(copula.experiment_replicates(n_sets=200, seed0=seed0), out, "replicates")
    out = json.loads(run_bin("parity", "experiment", "savings", str(seed0), "0"))
    py = copula.experiment_savings(seed0=seed0)
    for group in ("pipeline", "repair"):
        bad += check_metrics(py[group], out[group], "savings/" + group)
    out = json.loads(run_bin("parity", "experiment", "nonmodel", str(seed0), "0"))
    py = copula.experiment_nonmodel(seed0=seed0)
    for group in ("numbered", "shared"):
        bad += check_metrics(py[group], out[group], "nonmodel/" + group)
    print("full experiments: %s (%d mismatches)" % ("OK" if bad == 0 else "FAIL", bad))
    return bad


def main():
    total = 0
    total += check_rng()
    total += check_runs()
    total += check_ab()
    total += check_replicates()
    total += check_experiments()
    print("TOTAL MISMATCHES: %d" % total)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
