"""Preregistered experiment for arXiv:2612.39741 DESA (see PREREG.md).

Evaluates C1-C7, writes deterministic elapsed-free results.json.
Rust parity (C6) uses rust/target/release/desa39741 (build first:
cd rust && cargo build --release --offline); RUST_BIN overrides.
"""
import json
import math
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mechanism as me

HERE = os.path.dirname(os.path.abspath(__file__))


def rel(a, b):
    return abs(a - b) / max(1.0, abs(b))


def rand_deltas(rng, scales, m=32, n=28):
    return [[[rng.gauss(0.0, sc) for _ in range(n)] for _ in range(m)]
            for sc in scales]


def entropy(q):
    return -sum(x * math.log(x) for x in q if x > 0)


# --------------------------------------------------------------------- C1
def c1():
    rng = random.Random(39741)
    pools = 20
    max_t_err = max_share_err = max_deliv_err = 0.0
    max_gamma_err = max_ortho = 0.0
    for _ in range(pools):
        scales = [10 ** rng.uniform(-0.7, 0.7) for _ in range(5)]
        deltas = rand_deltas(rng, scales)
        _d, info = me.desa_merge(deltas, 4, 0.0)
        max_t_err = max(max_t_err, *(rel(t, e) for t, e in zip(info["t"], info["e"])))
        max_share_err = max(max_share_err,
                            *(abs(s - a) for s, a in zip(info["shares"], info["alpha"])))
        max_deliv_err = max(max_deliv_err, *(rel(dv, e) for dv, e in
                                             zip(info["delivered_energy"], info["e"])))
        max_gamma_err = max(max_gamma_err, abs(info["gamma"] - 1.0))
        max_ortho = max(max_ortho, info["ortho_err_u"], info["ortho_err_v"])
    ok = (max_t_err < 1e-12 and max_share_err < 1e-12 and max_deliv_err < 1e-9
          and max_gamma_err < 1e-12 and max_ortho < 1e-9)
    return ok, {"pools": pools, "max_t_rel_err": max_t_err,
                "max_share_abs_err": max_share_err,
                "max_delivered_rel_err": max_deliv_err,
                "max_gamma_err": max_gamma_err, "max_ortho_err": max_ortho}


# --------------------------------------------------------------------- C2
def heterogeneous_e(rng, n=5, min_ratio=7.0):
    while True:
        e = [math.exp(rng.gauss(0.0, 1.2)) for _ in range(n)]
        if max(e) / min(e) >= min_ratio:
            return e


def c2():
    rng = random.Random(20261224)
    pools = 200
    betas = [0.0, 0.25, 0.5, 0.75, 1.0]
    max_prop_err = max_uniform_err = 0.0
    entropy_mono = ratio_mono = reversal = 0
    for _ in range(pools):
        e = heterogeneous_e(rng)
        ents, ratios = [], []
        for beta in betas:
            a = me.allocate(e, beta)
            raw = [x ** (1.0 - beta) for x in e]
            expect = [x / sum(raw) for x in raw]
            max_prop_err = max(max_prop_err,
                               *(abs(s - x) for s, x in zip(a["shares"], expect)))
            ents.append(entropy(a["shares"]))
            ratios.append(max(a["shares"]) / min(a["shares"]))
        a1 = me.allocate(e, 1.0)
        max_uniform_err = max(max_uniform_err,
                              *(abs(s - 0.2) for s in a1["shares"]))
        if all(ents[i] <= ents[i + 1] + 1e-15 for i in range(len(ents) - 1)):
            entropy_mono += 1
        if all(ratios[i] >= ratios[i + 1] - 1e-12 for i in range(len(ratios) - 1)):
            ratio_mono += 1
        a15 = me.allocate(e, 1.5)
        imax = max(range(len(e)), key=lambda i: e[i])
        imin = min(range(len(e)), key=lambda i: e[i])
        if a15["shares"][imax] < a15["shares"][imin]:
            reversal += 1
    ok = (max_prop_err < 1e-12 and max_uniform_err < 1e-12
          and entropy_mono == pools and ratio_mono == pools and reversal == pools)
    return ok, {"pools": pools, "max_proportionality_err": max_prop_err,
                "max_uniform_err": max_uniform_err,
                "entropy_monotone_pools": entropy_mono,
                "ratio_monotone_pools": ratio_mono,
                "beta1p5_reversal_pools": reversal}


# --------------------------------------------------------------------- C3
def oracle_shares(e, beta, phi):
    """Independent bisection oracle for t_i = max(floor_i, lambda u_i)."""
    total = sum(e)
    alpha = [x / total for x in e]
    floorfrac = [phi[i] * alpha[i] for i in range(len(e))]
    logu = [(1.0 - beta) * math.log(x) for x in e]
    shift = max(logu)
    u = [math.exp(x - shift) for x in logu]
    mass = sum(u)
    floors = [f * mass for f in floorfrac]

    def total_at(lam):
        return sum(max(floors[i], lam * u[i]) for i in range(len(e)))

    lo, hi = 0.0, 1.0
    while total_at(hi) < mass:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if total_at(mid) < mass:
            lo = mid
        else:
            hi = mid
    lam = 0.5 * (lo + hi)
    t = [max(floors[i], lam * u[i]) for i in range(len(e))]
    return [x / mass for x in t]


def c3_cases():
    rng = random.Random(3974103)
    cases = []
    for _ in range(3000):
        n = rng.randint(2, 64)
        e = [10 ** rng.uniform(-6, 6) for _ in range(n)]  # up to 1e12 range
        beta = rng.uniform(0.0, 4.0)
        phi = [rng.uniform(0.0, 0.999) if rng.random() < 0.5 else 0.0
               for _ in range(n)]
        cases.append((e, beta, phi))
    # adversarial: floors near saturation, dominant expert, equal e, N=2
    cases += [
        ([1.0, 1.0], 3.0, [0.999, 0.999]),
        ([1e12, 1.0, 1e-12], 4.0, [0.999, 0.999, 0.999]),
        ([1.0] * 50, 2.0, [0.99] * 50),
        ([100.0, 1.0], 4.0, [0.999, 0.0]),
        ([1.0, 100.0], 0.0, [0.0, 0.999]),
        ([5.0], 2.0, [0.9]),
        ([1e-9, 1e9], 1.5, [0.886, 0.886]),
        ([3.0, 3.0, 3.0], 5.0, [0.999, 0.0, 0.0]),
    ]
    return cases


def c3():
    cases = c3_cases()
    max_oracle_err = max_sum_err = max_floor_viol = max_kkt_err = 0.0
    max_iters_ratio = 0.0
    clamped_cases = 0
    for e, beta, phi in cases:
        a = me.allocate(e, beta, phi)
        expect = oracle_shares(e, beta, phi)
        max_oracle_err = max(max_oracle_err,
                             *(abs(s - x) for s, x in zip(a["shares"], expect)))
        max_sum_err = max(max_sum_err, abs(sum(a["shares"]) - 1.0))
        for i in range(len(e)):
            viol = phi[i] * a["alpha"][i] - a["shares"][i]
            max_floor_viol = max(max_floor_viol, viol)
        if a["clamped"]:
            clamped_cases += 1
        logu = [(1.0 - beta) * math.log(x) for x in e]
        shift = max(logu)
        u = [math.exp(x - shift) for x in logu]
        ratios = [a["shares"][i] * sum(u) / u[i] for i in range(len(e))
                  if i not in a["clamped"]]
        if ratios:
            max_kkt_err = max(max_kkt_err,
                              *(rel(r, ratios[0]) for r in ratios))
        max_iters_ratio = max(max_iters_ratio, a["iterations"] / len(e))
    ok = (max_oracle_err < 1e-9 and max_sum_err < 1e-12
          and max_floor_viol < 1e-12 and max_kkt_err < 1e-9
          and max_iters_ratio <= 1.0)
    return ok, {"cases": len(cases), "clamped_cases": clamped_cases,
                "max_oracle_share_err": max_oracle_err,
                "max_sum_err": max_sum_err,
                "max_floor_violation": max_floor_viol,
                "max_kkt_rel_err": max_kkt_err,
                "max_iterations_over_N": max_iters_ratio}


# --------------------------------------------------------------------- C4
def c4():
    rng = random.Random(3974104)
    cases = 500
    max_pre_err = max_share_err = max_norm_err = max_ratio_err = 0.0
    inflation = []
    for _ in range(cases):
        n_exp = rng.randint(2, 8)
        blocks, s = [], []
        for i in range(n_exp):
            for _ in range(rng.randint(1, 6)):
                blocks.append(i)
                s.append(10 ** rng.uniform(-2, 1))
        e = [0.0] * n_exp
        for a, b in enumerate(blocks):
            e[b] += s[a] * s[a]
        beta = rng.uniform(0.0, 3.0)
        phi = [rng.uniform(0, 0.99) if rng.random() < 0.4 else 0.0
               for _ in range(n_exp)]
        alloc = me.allocate(e, beta, phi)
        r = me.rescale_blocks(s, blocks, alloc["t"], e)
        pre = [0.0] * n_exp
        post = [0.0] * n_exp
        for a, b in enumerate(blocks):
            pre[b] += r["s_alloc_pre"][a] ** 2
            post[b] += r["s_alloc"][a] ** 2
        max_pre_err = max(max_pre_err,
                          *(rel(pre[i], alloc["t"][i]) for i in range(n_exp)))
        max_share_err = max(max_share_err, *(abs(post[i] / r["norm_s"] ** 2
                                                 - alloc["shares"][i])
                                             for i in range(n_exp)))
        max_norm_err = max(max_norm_err, rel(
            math.sqrt(sum(x * x for x in r["s_alloc"])), r["norm_s"]))
        for a in range(len(s)):
            for b in range(len(s)):
                if blocks[a] == blocks[b] and s[b] > 0 and r["s_alloc"][b] > 0:
                    max_ratio_err = max(max_ratio_err, rel(
                        r["s_alloc"][a] / r["s_alloc"][b], s[a] / s[b]))
        inflation.append(r["norm_pre"] / r["norm_s"])
    # full-frame Frobenius identity on synthetic pools
    rng2 = random.Random(39741)
    max_delta_err = 0.0
    for _ in range(10):
        scales = [10 ** rng2.uniform(-0.7, 0.7) for _ in range(5)]
        _d, info = me.desa_merge(rand_deltas(rng2, scales), 4, 1.5,
                                 [0, 0, 0, 0, 0.886])
        max_delta_err = max(max_delta_err,
                            rel(info["delta_frobenius"], info["norm_s"]))
    inflation.sort()
    ok = (max_pre_err < 1e-12 and max_share_err < 1e-12 and max_norm_err < 1e-12
          and max_ratio_err < 1e-12 and max_delta_err < 1e-9)
    return ok, {"cases": cases, "max_pre_block_rel_err": max_pre_err,
                "max_post_share_err": max_share_err,
                "max_norm_rel_err": max_norm_err,
                "max_within_block_ratio_rel_err": max_ratio_err,
                "max_delta_frobenius_rel_err": max_delta_err,
                "no_renorm_norm_inflation_median": inflation[len(inflation) // 2],
                "no_renorm_norm_inflation_max": inflation[-1]}


# --------------------------------------------------------------------- C5
def c5():
    rng = random.Random(3974105)
    pools = 2000
    tau = 0.15

    def recovery(shares):
        return sum(1.0 - math.exp(-s / tau) for s in shares) / len(shares)

    strict = 0
    sums = {0.0: 0.0, 0.5: 0.0, 1.0: 0.0, "beta3": 0.0, "beta3_floor": 0.0}
    floor_share_ok = 0
    for _ in range(pools):
        e = heterogeneous_e(rng)
        rec = {}
        for beta in (0.0, 0.5, 1.0):
            rec[beta] = recovery(me.allocate(e, beta)["shares"])
            sums[beta] += rec[beta]
        if rec[0.0] < rec[0.5] < rec[1.0]:
            strict += 1
        imax = max(range(len(e)), key=lambda i: e[i])
        phi = [0.0] * len(e)
        phi[imax] = 0.886
        unfloored = me.allocate(e, 3.0)
        floored = me.allocate(e, 3.0, phi)
        sums["beta3"] += recovery(unfloored["shares"])
        sums["beta3_floor"] += recovery(floored["shares"])
        if floored["shares"][imax] >= 0.886 * floored["alpha"][imax] - 1e-15:
            floor_share_ok += 1
    means = {str(k): v / pools for k, v in sums.items()}
    ok = (strict >= 0.9 * pools and means["0.0"] < means["0.5"] < means["1.0"]
          and means["beta3_floor"] >= means["beta3"]
          and floor_share_ok == pools)
    return ok, {"pools": pools, "tau": tau,
                "strict_increase_pools": strict,
                "mean_recovery": means,
                "floor_share_ok_pools": floor_share_ok}


# --------------------------------------------------------------------- C6
def c6():
    rng = random.Random(3974106)
    cases = []
    for beta in (0.0, 0.5, 1.0, 1.5, 3.0):
        cases.append(([39.62, 20.0, 15.0, 20.87, 4.51], beta,
                      [0.886, 0.0, 0.0, 0.0, 0.0]))
        cases.append(([7.02, 1.0, 2.0], beta, [0.0, 0.0, 0.0]))
    for _ in range(600):
        n = rng.randint(2, 32)
        e = [10 ** rng.uniform(-6, 6) for _ in range(n)]
        beta = rng.uniform(0.0, 4.0)
        phi = [rng.uniform(0.0, 0.999) if rng.random() < 0.5 else 0.0
               for _ in range(n)]
        cases.append((e, beta, phi))
    rust_bin = os.environ.get(
        "RUST_BIN", os.path.join(HERE, "rust", "target", "release", "desa39741"))
    if not os.path.isfile(rust_bin):
        return False, {"cases": len(cases), "error": f"rust binary missing: {rust_bin}"}
    lines = []
    for e, beta, phi in cases:
        lines.append("{};{};{}".format(
            repr(beta),
            ",".join(repr(x) for x in e),
            ",".join(repr(x) for x in phi)))
    proc = subprocess.run([rust_bin], input="\n".join(lines) + "\n",
                          capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        return False, {"cases": len(cases), "error": proc.stderr[-500:]}
    out = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    if len(out) != len(cases):
        return False, {"cases": len(cases), "rust_lines": len(out)}
    max_diff = 0.0
    violations = 0
    for (e, beta, phi), line in zip(cases, out):
        shares_s, _clamped, _iters = line.split(";")
        rust_shares = [float(x) for x in shares_s.split(",")]
        py = me.allocate(e, beta, phi)
        max_diff = max(max_diff, *(abs(a - b) for a, b in
                                   zip(rust_shares, py["shares"])))
        if abs(sum(rust_shares) - 1.0) > 1e-12:
            violations += 1
        for i in range(len(e)):
            if rust_shares[i] < phi[i] * py["alpha"][i] - 1e-12:
                violations += 1
    ok = max_diff < 1e-12 and violations == 0
    return ok, {"cases": len(cases), "max_share_diff": max_diff,
                "violations": violations}


# --------------------------------------------------------------------- C7
def c7():
    n = 100_000
    rng = random.Random(3974107)
    e = [math.exp(rng.gauss(0.0, 2.0)) for _ in range(n)]
    phi = [0.9 if i % 10 == 0 else 0.0 for i in range(n)]
    a = me.allocate(e, 1.5, phi)
    sum_err = abs(sum(a["shares"]) - 1.0)
    floor_viol = max(phi[i] * a["alpha"][i] - a["shares"][i] for i in range(n))
    rng2 = random.Random(39741)
    deltas = rand_deltas(rng2, [1.0, 0.5, 2.0, 0.25, 0.8, 1.4, 0.35, 0.65],
                         m=64, n=48)
    _d, info = me.desa_merge(deltas, 6, 1.5,
                             [0, 0, 0, 0, 0.886, 0, 0, 0])
    delta_err = rel(info["delta_frobenius"], info["norm_s"])
    total_deliv = sum(info["delivered_energy"])
    share_err = max(abs(info["delivered_energy"][i] / total_deliv
                        - info["shares"][i]) for i in range(8))
    ok = (sum_err < 1e-9 and floor_viol < 1e-12 and a["iterations"] <= n
          and delta_err < 1e-9 and share_err < 1e-9)
    return ok, {"large_n": n, "large_n_sum_err": sum_err,
                "large_n_max_floor_violation": floor_viol,
                "large_n_iterations": a["iterations"],
                "large_n_clamped": len(a["clamped"]),
                "operator_shape": "64x48, N=8, k=6",
                "operator_delta_frobenius_rel_err": delta_err,
                "operator_delivered_share_err": share_err,
                "operator_ortho_err_u": info["ortho_err_u"],
                "operator_ortho_err_v": info["ortho_err_v"]}


def main():
    results = {"paper": "arXiv:2612.39741", "lane": "Muse + Muse VM"}
    all_ok = True
    for name, fn in [("C1", c1), ("C2", c2), ("C3", c3), ("C4", c4),
                     ("C5", c5), ("C6", c6), ("C7", c7)]:
        ok, detail = fn()
        results[name] = {"pass": ok, **detail}
        all_ok = all_ok and ok
        print(f"{name}: {'PASS' if ok else 'FAIL'} {json.dumps(detail, sort_keys=True)}")
    results["overall"] = "ALL CRITERIA PASS" if all_ok else "SOME CRITERIA FAIL"
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print("OVERALL:", results["overall"])
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
