"""Python-vs-Rust parity sweep for the shared-resource port.

Compares, with 0 mismatches required:
  1. SplitMix64 streams (3 seeds x 1000 draws, exact u64 equality).
  2. Request generation (3 seeds, exact budget + items).
  3. One-request mechanism outputs (`parity case`, seeds 1..100):
     every line compared exactly, except the three gate floats
     (slack/sd/se) compared to <1e-12 (they are bit-identical in
     practice; the tolerance only guards the decimal round-trip).
  4. Full experiments (seed 20261201 x 300 requests, and one more
     seed x 150 requests): all 22 metrics, ints exact, floats <1e-12.

Run:  python3 tests/parity_sweep.py   (from the rust/ directory)
Requires the release binary at ./target/release/shared-resource
(build first: cargo build --release --offline).
"""

import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))), "src"))

import arxiv_lab.harness.shared_resource as sr

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "..", "target", "release", "shared-resource")


def run_bin(*args):
    return subprocess.check_output([BIN, *args]).decode()


def check_rng():
    bad = 0
    for seed in (1, 20261201, 999983):
        rng = sr.SplitMix64(seed)
        py = [str(rng.next_u64()) for _ in range(1000)]
        rs = run_bin("parity", "rng", str(seed), "1000").split()
        if py != rs:
            bad += 1
            print("RNG MISMATCH seed=%d" % seed)
    print("rng parity: %s" % ("OK" if bad == 0 else "%d mismatches" % bad))
    return bad


def check_request():
    bad = 0
    for seed in (1, 20261201, 999983):
        rng = sr.SplitMix64(seed)
        req = sr.generate_request(rng)
        py = [str(req.budget)] + ["%d,%d" % it for it in req.items]
        rs = run_bin("parity", "request", str(seed)).split()
        rs = [rs[0].split("=", 1)[1]] + rs[1:]
        if py != rs:
            bad += 1
            print("REQUEST MISMATCH seed=%d" % seed)
    print("request parity: %s" % ("OK" if bad == 0 else "%d mismatches" % bad))
    return bad


def py_case(seed):
    rng = sr.SplitMix64(seed)
    req = sr.generate_request(rng)
    out = {"budget": str(req.budget),
           "items": ";".join("%d,%d" % it for it in req.items)}
    seq_plan, seq_calls, _ = sr.sequential_compose(req, rng)
    out["seq_plan"] = ",".join(map(str, seq_plan))
    out["seq_calls"] = str(seq_calls)
    out["seq_true_cost"] = str(req.true_cost(seq_plan))
    out["seq_utility"] = str(req.utility(seq_plan))
    ge = sr.sample_estimates(rng, req.items, sr.K_GATE)
    at_risk, slack, sd, se = sr.slack_gate(req, seq_plan, ge)
    out["at_risk"] = str(at_risk).lower()
    out["slack"] = format(slack, ".17e")
    out["gate_sd"] = format(sd, ".17e")
    out["gate_se"] = format(se, ".17e")
    jplan, jcalls = sr.joint_solve(req, ge, sr.JOINT_Z)
    out["joint_plan"] = ",".join(map(str, jplan))
    out["joint_calls"] = str(jcalls)
    aj_plan, aj_calls = sr.always_joint(req, ge)
    out["aj_plan"] = ",".join(map(str, aj_plan))
    out["aj_calls"] = str(aj_calls)
    exh_util, exh_plan = sr.exhaustive_optimum(req)
    out["exh_util"] = str(exh_util)
    out["exh_plan"] = ",".join(map(str, exh_plan))
    trimmed = sr.trim_plan(req, seq_plan, ge, sr.Z_CERT)
    out["trimmed_plan"] = ",".join(map(str, trimmed))
    orch = sr.orchestrate(req, rng, seq_plan, ge)
    out["orch_plan"] = ",".join(map(str, orch["plan"])) if orch["plan"] else "-"
    out["orch_calls"] = str(orch["calls"])
    out["orch_path"] = orch["path"]
    out["orch_trimmed"] = str(orch["trimmed"])
    out["seq_cert"] = str(sr.certify(req, seq_plan, rng)).lower()
    out["seq_resim_fail"] = str(sr.resimulate(req, seq_plan, rng)).lower()
    if orch["plan"] is not None:
        out["orch_resim_reject"] = str(
            sr.resimulate(req, orch["plan"], rng)).lower()
        out["orch_true_over"] = str(
            req.true_cost(orch["plan"]) > req.budget).lower()
    return out


def check_cases(n_seeds=100):
    bad = 0
    float_keys = ("slack", "gate_sd", "gate_se")
    for seed in range(1, n_seeds + 1):
        py = py_case(seed)
        rs = {}
        for line in run_bin("parity", "case", str(seed)).strip().split("\n"):
            k, v = line.split("=", 1)
            rs[k] = v
        for k in sorted(set(py) | set(rs)):
            a, b = py.get(k), rs.get(k)
            if a is None or b is None:
                print("seed %d key %s missing: py=%r rs=%r" % (seed, k, a, b))
                bad += 1
                continue
            ok = (abs(float(a) - float(b)) < 1e-12
                  if k in float_keys else a == b)
            if not ok:
                print("seed %d MISMATCH %-18s py=%r rs=%r" % (seed, k, a, b))
                bad += 1
    print("case parity (%d seeds): %s"
          % (n_seeds, "OK" if bad == 0 else "%d mismatches" % bad))
    return bad


def check_experiments():
    keys = ["n_requests", "seed", "n_feasible", "sequential_overrun_rate",
            "sequential_cert_fail_rate", "sequential_resim_fail_rate",
            "always_joint_overrun_rate", "always_joint_mean_calls",
            "orchestrator_mean_calls", "orchestrator_call_ratio",
            "at_risk_rate", "gate_flagged_overrun_rate",
            "gate_safe_overrun_rate", "mean_items_trimmed",
            "orchestrator_released", "orchestrator_resim_reject_rate",
            "orchestrator_true_overrun_rate", "orchestrator_recovery_rate",
            "mean_utility_gap", "model_shift_overrun_rate",
            "mean_sequential_utility", "mean_exhaustive_utility"]
    bad = 0
    for seed, n in ((sr.CANONICAL_SEED, 300), (777, 150)):
        py = sr.run_experiment(n_requests=n, seed=seed)
        rs = json.loads(run_bin("parity", "experiment", str(seed), str(n)))
        for k in keys:
            a = py["params"]["seed"] if k == "seed" else py[k]
            b = rs[k]
            ok = (a == b) if isinstance(a, int) else abs(a - b) < 1e-12
            if not ok:
                print("experiment seed=%d n=%d MISMATCH %-34s py=%r rs=%r"
                      % (seed, n, k, a, b))
                bad += 1
    print("experiment parity: %s" % ("OK" if bad == 0 else "%d mismatches" % bad))
    return bad


def main():
    total = 0
    total += check_rng()
    total += check_request()
    total += check_cases()
    total += check_experiments()
    print("PARITY SWEEP: %s"
          % ("0 MISMATCHES -- PARITY VERIFIED" if total == 0
             else "%d MISMATCHES" % total))
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
