"""Python-vs-Rust parity harness for arXiv:2612.35337 verification_loops.

Generates 3,000 deterministic random test cases (600 each across fixed-round,
accept-stop, chain+importance, exact DAG+conditional-non-harm, and pooled audit),
compares Python outputs against the compiled Rust binary (`--parity`), and fails
on any mismatch exceeding 1e-12.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from arxiv_lab.agent.verification_loops import (  # noqa: E402
    ChainNode,
    DagNode,
    LoopParams,
    SplitMix64,
    accept_stop_accuracy,
    accept_stop_limit,
    chain_importance,
    check_dag_conditional_non_harm,
    eval_chain,
    eval_dag_exact,
    fixed_round_accuracy,
    make_loop_from_target,
    pooled_prediction_audit,
)

TOL = 1e-12


def main() -> None:
    bin_path = os.path.join(HERE, "target", "release", "verification_loops")
    if not os.path.exists(bin_path):
        bin_path = os.path.join(HERE, "target", "debug", "verification_loops")
    if not os.path.exists(bin_path):
        raise FileNotFoundError("Compile the Rust binary first (`cargo build --release`).")

    rng = SplitMix64(0x9A81_7C26_1235_3370)
    lines = []
    expected = []

    # 600 fixed-round cases
    for _ in range(600):
        x0 = rng.uniform()
        p, q, a, b = rng.uniform(), rng.uniform(), rng.uniform(), rng.uniform()
        k = rng.rand_int(0, 12)
        lp = LoopParams(p=p, q=q, a=a, b=b)
        lines.append(f"FR\t{x0:.17g}\t{p:.17g}\t{q:.17g}\t{a:.17g}\t{b:.17g}\t{k}")
        expected.append(("FR", (fixed_round_accuracy(x0, lp, k),)))

    # 600 accept-stop cases
    for _ in range(600):
        x0 = rng.uniform()
        p, q = rng.uniform(), rng.uniform()
        a, b = rng.uniform_range(0.0, 0.99), rng.uniform_range(0.0, 0.99)
        k = rng.rand_int(0, 15)
        lp = LoopParams(p=p, q=q, a=a, b=b)
        lim = accept_stop_limit(x0, lp)
        lines.append(f"AS\t{x0:.17g}\t{p:.17g}\t{q:.17g}\t{a:.17g}\t{b:.17g}\t{k}")
        expected.append(("AS", (accept_stop_accuracy(x0, lp, k), -1.0 if lim is None else lim)))

    # 600 chain + importance cases
    for _ in range(600):
        x1 = rng.uniform()
        h01, h11 = rng.uniform(), rng.uniform()
        h02, h12 = rng.uniform(), rng.uniform()
        xs0, lam0, k0 = rng.uniform(), rng.uniform_range(0.0, 0.99), rng.rand_int(0, 6)
        xs1, lam1, k1 = rng.uniform(), rng.uniform_range(0.0, 0.99), rng.rand_int(0, 6)
        xs2, lam2, k2 = rng.uniform(), rng.uniform_range(0.0, 0.99), rng.rand_int(0, 6)
        nodes = [ChainNode(h01, h11), ChainNode(h02, h12)]
        loops = {
            0: (make_loop_from_target(xs0, lam0), k0),
            1: (make_loop_from_target(xs1, lam1), k1),
            2: (make_loop_from_target(xs2, lam2), k2),
        }
        lines.append(
            f"CH\t{x1:.17g}\t{h01:.17g}\t{h11:.17g}\t{h02:.17g}\t{h12:.17g}\t"
            f"{xs0:.17g}\t{lam0:.17g}\t{k0}\t{xs1:.17g}\t{lam1:.17g}\t{k1}\t"
            f"{xs2:.17g}\t{lam2:.17g}\t{k2}"
        )
        expected.append(("CH", (eval_chain(x1, nodes, loops), chain_importance(nodes, loops, 0))))

    # 600 DAG cases
    for _ in range(600):
        p0 = rng.uniform()
        n10, n11 = rng.uniform(), rng.uniform()
        n20, n21 = rng.uniform(), rng.uniform()
        k00, k01, k10, k11 = rng.uniform(), rng.uniform(), rng.uniform(), rng.uniform()
        xs1, lam1, k1 = rng.uniform(), rng.uniform_range(0.0, 0.99), rng.rand_int(0, 6)
        nodes = [
            DagNode((), (p0,)),
            DagNode((0,), (n10, n11)),
            DagNode((0,), (n20, n21)),
            DagNode((1, 2), (k00, k01, k10, k11)),
        ]
        loops = {1: (make_loop_from_target(xs1, lam1), k1)}
        acc, m = eval_dag_exact(nodes, loops)
        ok = 1 if check_dag_conditional_non_harm(nodes, loops) else 0
        lines.append(
            f"DAG\t{p0:.17g}\t{n10:.17g}\t{n11:.17g}\t{n20:.17g}\t{n21:.17g}\t"
            f"{k00:.17g}\t{k01:.17g}\t{k10:.17g}\t{k11:.17g}\t{xs1:.17g}\t{lam1:.17g}\t{k1}"
        )
        expected.append(("DAG", (acc, m[1], ok)))

    # 600 pooled audit cases
    for _ in range(600):
        raw = [rng.uniform_range(0.1, 1.0) for _ in range(3)]
        s = sum(raw)
        w = [r / s for r in raw]
        z = [rng.uniform_range(0.05, 0.95) for _ in range(3)]
        c = [rng.uniform_range(0.0, 1.0) for _ in range(3)]
        imp = [rng.uniform_range(0.0, 1.0) for _ in range(3)]
        d = [rng.uniform_range(0.0, 0.5) for _ in range(3)]
        res = pooled_prediction_audit(w, z, c, imp, d)
        lines.append(
            "POOL\t" + "\t".join(f"{x:.17g}" for x in (w + z + c + imp + d))
        )
        expected.append(("POOL", (res["true_gain"], res["pooled_product"], res["obs_pooled_pred"])))

    proc = subprocess.run(
        [bin_path, "--parity"],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(out_lines) == len(expected), f"{len(out_lines)} != {len(expected)}"

    mismatches = 0
    max_err = 0.0
    per_op = {"FR": 0, "AS": 0, "CH": 0, "DAG": 0, "POOL": 0}
    for (op, exp), got_line in zip(expected, out_lines):
        per_op[op] += 1
        got = got_line.split("\t")
        if op == "DAG":
            g0, g1, g2 = float(got[0]), float(got[1]), int(got[2])
            e0, e1, e2 = exp
            err = max(abs(g0 - e0), abs(g1 - e1))
            max_err = max(max_err, err)
            if err > TOL or g2 != e2:
                mismatches += 1
        else:
            vals = [float(x) for x in got]
            err = max(abs(a - b) for a, b in zip(vals, exp))
            max_err = max(max_err, err)
            if err > TOL:
                mismatches += 1

    print(
        f"parity: cases={len(expected)} per_op={per_op} mismatches={mismatches} max_err={max_err:.3e}"
    )
    assert mismatches == 0, f"parity failed with {mismatches} mismatches"

    # Also write rust/results.json if verify output is passed via env
    verify_json_path = os.path.join(HERE, "_verify_tmp.json")
    verify_data = None
    if os.path.exists(verify_json_path):
        with open(verify_json_path, encoding="utf-8") as f:
            verify_data = json.load(f)
        os.remove(verify_json_path)

    payload = {
        "parity": {
            "cases": len(expected),
            "per_op": per_op,
            "mismatches": mismatches,
            "max_abs_err": max_err,
            "tol": TOL,
        },
        "verify": verify_data,
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
