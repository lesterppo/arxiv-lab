"""Python-vs-Rust parity sweep for the TAME port.

Compares, with 0 mismatches required:
  1. SplitMix64 streams (3 seeds x 1000 draws: exact u64 equality,
     plus uniforms and Irwin-Hall normals to <1e-12).
  2. Proposer outputs (seeds 1..100: exact delta vectors to <1e-12).
  3. Single loops (all 4 rules x margin on/off x n_held 8/32, seeds
     20261202..20261211): accepted counts exact, every deployed
     state's floats to <1e-12.
  4. Full experiments (seed 20261202 x 30 runs, and one more seed x
     15 runs, n_held 32): all metrics, ints exact, floats <1e-12.

Run:  python3 tests/parity_sweep.py   (from the rust/ directory)
Requires the release binary at ./target/release/tame
(build first: cargo build --release --offline).
"""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))), "src"))

import arxiv_lab.loops.tame as tame

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "..", "target", "release", "tame")
TOL = 1e-12


def run_bin(*args):
    return subprocess.check_output([BIN, *args]).decode()


def close(a, b, tol=TOL):
    return abs(a - b) <= tol


def check_rng():
    bad = 0
    for seed in (1, 20261202, 999983):
        out = json.loads(run_bin("parity", "rng", str(seed), "1000"))
        rng = tame.SplitMix64(seed)
        for i, v in enumerate(out["u64"]):
            if v != rng.next_u64():
                bad += 1
                print("rng u64 mismatch seed=%d i=%d" % (seed, i))
                break
        rng = tame.SplitMix64(seed)
        for i, v in enumerate(out["uniform"]):
            if not close(v, rng.uniform()):
                bad += 1
                print("rng uniform mismatch seed=%d i=%d" % (seed, i))
                break
        rng = tame.SplitMix64(seed)
        for i, v in enumerate(out["normal"]):
            if not close(v, rng.normal01()):
                bad += 1
                print("rng normal mismatch seed=%d i=%d" % (seed, i))
                break
    print("rng streams: %s (%d mismatches)" % ("OK" if bad == 0 else "FAIL", bad))
    return bad


def check_propose():
    bad = 0
    for seed in range(1, 101):
        out = json.loads(run_bin("parity", "propose", str(seed)))
        rng = tame.SplitMix64(seed)
        d = tame._propose(rng, [tame.START_LEVEL] * tame.N_CATEGORIES)
        for j in range(tame.N_CATEGORIES):
            if not close(out["delta"][j], d[j]):
                bad += 1
                print("propose mismatch seed=%d k=%d: %r vs %r" % (seed, j, out["delta"][j], d[j]))
                break
    print("propose (100 seeds): %s (%d mismatches)" % ("OK" if bad == 0 else "FAIL", bad))
    return bad


def check_loops():
    bad = 0
    n = 0
    for seed in range(tame.CANONICAL_SEED, tame.CANONICAL_SEED + 10):
        for rule in tame.RULES:
            for margin in (True, False):
                for n_held in (8, 32):
                    out = json.loads(run_bin(
                        "parity", "loop", str(seed), rule,
                        "1" if margin else "0", str(n_held)))
                    r = tame.run_loop(seed, rule, margin=margin, n_held=n_held)
                    n += 1
                    if out["accepted"] != r["accepted"]:
                        bad += 1
                        print("loop accepted mismatch %s %s %s %d" % (seed, rule, margin, n_held))
                        continue
                    if out["eval_items"] != r["eval_items"]:
                        bad += 1
                        print("loop eval_items mismatch %s %s %s %d" % (seed, rule, margin, n_held))
                    if len(out["states"]) != len(r["states"]):
                        bad += 1
                        print("loop states len mismatch %s %s %s %d" % (seed, rule, margin, n_held))
                        continue
                    for si, (a, b) in enumerate(zip(out["states"], r["states"])):
                        for j in range(tame.N_CATEGORIES):
                            if not close(a[j], b[j]):
                                bad += 1
                                print("loop state mismatch %s %s %s %d state %d k %d" % (
                                    seed, rule, margin, n_held, si, j))
                                break
                        else:
                            continue
                        break
    print("loops (%d cases): %s (%d mismatches)" % (n, "OK" if bad == 0 else "FAIL", bad))
    return bad


def check_experiments():
    bad = 0
    for seed0, n_seeds in ((tame.CANONICAL_SEED, 30), (20261203, 15)):
        out = json.loads(run_bin("parity", "experiment", str(seed0), str(n_seeds), "32"))
        # Python run_experiment adds CANONICAL_SEED to each seed, so
        # pass the offset range to reproduce the Rust seed0..seed0+n.
        off = seed0 - tame.CANONICAL_SEED
        res = tame.run_experiment(
            seeds=range(off, off + n_seeds),
            rules=[(r, True) for r in tame.RULES],
            n_held=32)
        py = {}
        for name, m in res.items():
            py[name] = m
        for name, m in py.items():
            rm = out[name]
            for k, v in m.items():
                rv = rm[k]
                if isinstance(v, int):
                    if v != rv:
                        bad += 1
                        print("experiment int mismatch %s %s: %r vs %r" % (name, k, v, rv))
                else:
                    if v is None or rv is None:
                        if v != rv:
                            bad += 1
                            print("experiment None mismatch %s %s" % (name, k))
                    elif not close(v, rv):
                        bad += 1
                        print("experiment float mismatch %s %s: %r vs %r" % (name, k, v, rv))
    print("experiments: %s (%d mismatches)" % ("OK" if bad == 0 else "FAIL", bad))
    return bad


def main():
    total = 0
    total += check_rng()
    total += check_propose()
    total += check_loops()
    total += check_experiments()
    print("TOTAL MISMATCHES: %d" % total)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
