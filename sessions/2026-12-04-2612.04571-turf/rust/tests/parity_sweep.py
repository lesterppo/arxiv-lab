"""Python-vs-Rust parity sweep for the TURF port.

Compares, with 0 mismatches required:
  1. SplitMix64 streams (3 seeds x 1000 draws: exact uniforms as float bits,
     choice indices, and Acklam normals).
  2. Signals on random outcome/response lists (200 cases): dispersion,
     entropy dispersion, disagreement, multiset disagreement, TURF fusion,
     SC risk.
  3. Beta posterior probabilities (12 parameter combos).
  4. Full benchmark (seed 20261204, 2000 tasks, budgets 2/3/4/6/8/12):
     AUROC/AUPR per method.
  5. Adaptive stopping (seed 20261204, 2000 tasks, cap 16): per-task
     rollouts-used lists (exact ints) + summary AUROC/AUPR.

Exactness: integers, bools and rational-arithmetic floats (dispersion,
Jaccard disagreement, TURF fusion, SC) are compared bit-for-bit -- the two
implementations share the RNG, the draw order and the operation order, so
bit-identical results are expected. Floats that pass through a
transcendental or a compensated sum (entropy dispersion: ln + sum;
AUROC/AUPR: rank sums; beta posterior: lgamma) are compared with a
1e-9 relative tolerance, because Rust std has no lgamma (Lanczos
approximation) and CPython's sum() is Neumaier-compensated while Rust's
is left-to-right -- both differ from the true value by <= 1 ulp, and the
tolerance only absorbs that, never a real divergence. Any mismatch beyond
tolerance is a failure to investigate, not a rounding difference to wave
through.

Run:  python3 tests/parity_sweep.py   (from the rust/ directory)
Requires the release binary at ./target/release/turf
(build first: cargo build --release --offline).
"""

import json
import math
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))), "src"))

import arxiv_lab.agent.turf as turf

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "..", "target", "release", "turf")
TOL = 1e-9


def run_bin(*args):
    return subprocess.check_output([BIN, *args]).decode()


def close(a, b, tol=TOL):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def check_rng():
    bad = 0
    for seed in (1, 20261204, 999983):
        n = 1000
        rs = json.loads(run_bin("parity", "rng", str(seed), str(n)))
        rng = turf.Rng(seed)
        for i in range(n):
            u = rng.uniform()
            if u.hex() != float(rs["uniforms"][i]).hex():
                bad += 1
                print(f"rng uniform mismatch seed={seed} i={i}: py {u.hex()} vs rs {rs['uniforms'][i]}")
                break
            c = int(rng.uniform() * 7) % 7
            if c != rs["choice_idx_7"][i]:
                bad += 1
                print(f"rng choice mismatch seed={seed} i={i}: py {c} vs rs {rs['choice_idx_7'][i]}")
                break
        rng2 = turf.Rng(seed)
        for i in range(n):
            v = rng2.normal()
            if not close(v, rs["normals"][i], 1e-12):
                bad += 1
                print(f"rng normal mismatch seed={seed} i={i}: py {v!r} vs rs {rs['normals'][i]!r}")
                break
    print(f"rng: {'OK' if bad == 0 else f'{bad} MISMATCHES'}")
    return bad


def check_signals():
    bad = 0
    seed, n = 424242, 200
    rs = json.loads(run_bin("parity", "signals", str(seed), str(n)))
    rng = turf.Rng(seed)
    outcomes_pool = ["ok:commit", "ok:commit+retry", "err:timeout", "err:denied"]
    responses_pool = [
        "task completed successfully database updated",
        "error timeout while updating database retry",
        "failed partial write rolled back changes",
        "task completed successfully database updated rows affected",
    ]
    for i in range(n):
        k = 2 + int(rng.uniform() * 11) % 11
        outcomes = [outcomes_pool[int(rng.uniform() * 4) % 4] for _ in range(k)]
        responses = [responses_pool[int(rng.uniform() * 4) % 4] for _ in range(k)]
        py = {
            "dispersion": turf.outcome_dispersion(outcomes),
            "entropy_dispersion": turf.entropy_dispersion(outcomes),
            "disagreement": turf.response_disagreement(responses),
            "disagreement_multiset": turf.response_disagreement_multiset(responses),
            "turf": turf.turf_score(outcomes, responses),
            "sc": turf.self_consistency_risk(responses),
        }
        for key, pv in py.items():
            rv = rs[i][key]
            tol = 1e-12 if key == "entropy_dispersion" else 0.0
            if tol:
                ok = close(pv, rv, tol)
            else:
                ok = pv == rv
            if not ok:
                bad += 1
                print(f"signals mismatch case={i} {key}: py {pv!r} vs rs {rv!r}")
    print(f"signals: {'OK' if bad == 0 else f'{bad} MISMATCHES'}")
    return bad


def check_beta():
    bad = 0
    combos = [
        (1.0, 1.0, 0.5), (2.0, 5.0, 0.3), (5.0, 2.0, 0.7), (11.0, 1.0, 0.8),
        (1.0, 11.0, 0.5), (15.0, 1.0, 0.8), (1.0, 15.0, 0.5), (3.0, 3.0, 0.5),
        (9.0, 4.0, 0.75), (4.0, 9.0, 0.25), (12.0, 2.0, 0.9), (2.0, 12.0, 0.1),
    ]
    for a, b, t in combos:
        rs = json.loads(run_bin("parity", "beta", repr(a), repr(b), repr(t)))
        pa = turf.beta_posterior_prob(a, b, t, above=True)
        pb = turf.beta_posterior_prob(a, b, t, above=False)
        if not close(pa, rs["p_above"]) or not close(pb, rs["p_below"]):
            bad += 1
            print(f"beta mismatch a={a} b={b} t={t}: py ({pa!r},{pb!r}) vs rs ({rs['p_above']!r},{rs['p_below']!r})")
    print(f"beta: {'OK' if bad == 0 else f'{bad} MISMATCHES'}")
    return bad


def check_benchmark():
    bad = 0
    seed, n = 20261204, 2000
    tasks = turf.gen_benchmark(seed, n, 16)
    labels = [t["label"] for t in tasks]
    for k in (2, 3, 4, 6, 8, 12):
        rs = json.loads(run_bin("parity", "benchmark", str(seed), str(n), str(k)))
        if rs["n_failed"] != sum(labels):
            bad += 1
            print(f"benchmark K={k}: n_failed py {sum(labels)} vs rs {rs['n_failed']}")
        for m in ("turf", "sc", "dispersion", "disagreement"):
            scores = [turf.score_task(t["rollouts"][:k], m) for t in tasks]
            pa, pp = turf.auroc(scores, labels), turf.aupr(scores, labels)
            if not close(pa, rs[m]["auroc"]) or not close(pp, rs[m]["aupr"]):
                bad += 1
                print(f"benchmark K={k} {m}: py AUROC {pa!r} AUPR {pp!r} vs rs {rs[m]}")
    print(f"benchmark: {'OK' if bad == 0 else f'{bad} MISMATCHES'}")
    return bad


def check_adaptive():
    bad = 0
    seed, n, cap = 20261204, 2000, 16
    tasks = turf.gen_benchmark(seed, n, cap)
    labels = [t["label"] for t in tasks]
    rs = json.loads(run_bin("parity", "adaptive", str(seed), str(n), str(cap)))
    used_py = [turf.adaptive_rollouts_used(t) for t in tasks]
    if used_py != rs["used"]:
        diffs = [i for i, (a, b) in enumerate(zip(used_py, rs["used"])) if a != b]
        bad += len(diffs)
        print(f"adaptive used-list mismatches at {diffs[:10]} (of {len(diffs)})")
    adapt_scores = [turf.score_task(t["rollouts"][:u], "turf")
                    for t, u in zip(tasks, used_py)]
    fixed_scores = [turf.score_task(t["rollouts"][:cap], "turf") for t in tasks]
    for key, pv in (
        ("auroc", turf.auroc(adapt_scores, labels)),
        ("auroc_fixed", turf.auroc(fixed_scores, labels)),
        ("aupr", turf.aupr(adapt_scores, labels)),
        ("aupr_fixed", turf.aupr(fixed_scores, labels)),
    ):
        if not close(pv, rs[key]):
            bad += 1
            print(f"adaptive {key}: py {pv!r} vs rs {rs[key]!r}")
    mean_used = sum(used_py) / len(used_py)
    if not close(mean_used, rs["mean_rollouts_used"]) or not close(1 - mean_used / cap, rs["saving_frac"]):
        bad += 1
        print(f"adaptive saving: py {mean_used} vs rs {rs['mean_rollouts_used']}")
    print(f"adaptive: {'OK' if bad == 0 else f'{bad} MISMATCHES'}")
    return bad


def main():
    total = 0
    total += check_rng()
    total += check_signals()
    total += check_beta()
    total += check_benchmark()
    total += check_adaptive()
    if total == 0:
        print("PARITY SWEEP PASSED: 0 mismatches")
        return 0
    print(f"PARITY SWEEP FAILED: {total} mismatches")
    return 1


if __name__ == "__main__":
    sys.exit(main())
