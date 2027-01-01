"""Unit tests for seqpass mechanism (arXiv 2612.50708). Deterministic."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqpass as sp  # noqa: E402

CHECKS = 0


def check(cond, msg):
    global CHECKS
    CHECKS += 1
    assert cond, msg


def close(a, b, tol=1e-12):
    return abs(a - b) <= tol


def main():
    # pass_at_k basics
    check(close(sp.pass_at_k(0.5, 1), 0.5), "pass@1")
    check(close(sp.pass_at_k(0.5, 2), 0.75), "pass@2")
    check(close(sp.pass_at_k(0.0, 16), 0.0), "p=0")
    check(close(sp.pass_at_k(1.0, 16), 1.0), "p=1")
    check(close(sp.pass_at_k(0.3, 0), 0.0), "k=0")

    # chen estimator edges + known value: n=4,c=1,k=2 -> 1-C(3,2)/C(4,2)=0.5
    check(close(sp.chen_estimator(4, 1, 2), 0.5), "chen known")
    check(sp.chen_estimator(16, 0, 8) == 0.0, "chen c=0")
    check(sp.chen_estimator(16, 16, 8) == 1.0, "chen c=n")
    check(sp.chen_estimator(16, 9, 8) == 1.0, "chen failures<k")
    check(close(sp.chen_estimator(16, 1, 16), 1.0), "chen k=n c=1")
    check(close(sp.chen_estimator(16, 0, 16), 0.0), "chen k=n c=0")
    try:
        sp.chen_estimator(4, 1, 8)
        check(False, "chen n<k raises")
    except ValueError:
        check(True, "chen n<k raises")

    # indicator / ipw
    check(sp.indicator_estimator(3, 8) == 1.0, "ind hit")
    check(sp.indicator_estimator(9, 8) == 0.0, "ind late")
    check(sp.indicator_estimator(None, 8) == 0.0, "ind none")
    check(close(sp.ipw_estimator(1, 8, [0.5] * 15), 1.0), "ipw t=1")
    check(close(sp.ipw_estimator(3, 8, [0.5] * 15), 4.0), "ipw t=3")
    check(sp.ipw_estimator(None, 8, [0.5] * 15) == 0.0, "ipw none")
    check(sp.ipw_estimator(9, 8, [0.5] * 15) == 0.0, "ipw late")
    try:
        sp.ipw_estimator(4, 8, [0.9, 0.9, 0.0] + [0.9] * 12)
        check(False, "ipw gamma=0 raises")
    except ValueError:
        check(True, "ipw gamma=0 raises")

    # endpoint coverage
    check(sp.endpoint_coverage_ok([0.85] * 15), "coverage ok")
    check(not sp.endpoint_coverage_ok([0.85] * 14), "coverage short")
    check(not sp.endpoint_coverage_ok([0.0] + [0.85] * 14), "coverage zero")
    check(sp.endpoint_coverage_ok([0.01] * 15), "coverage thin but ok")

    # exact unbiasedness spot cells incl rare success
    for p in (0.01, 0.05, 0.3):
        for k in (1, 4, 16):
            theta = sp.pass_at_k(p, k)
            check(close(sp.exact_indicator(p, k)[0], theta), "ind unbiased")
            check(close(sp.exact_chen(p, 16, k)[0], theta, 1e-12),
                  "chen unbiased")
            check(close(sp.exact_ipw(p, k, 0.7)[0], theta, 1e-12),
                  "ipw unbiased")

    # naive futility bias formula
    bias = sp.exact_naive_futility(0.1, 16, 3)[0] - sp.pass_at_k(0.1, 16)
    check(close(bias, -(sp.pass_at_k(0.1, 16) - sp.pass_at_k(0.1, 3))),
          "naive bias formula")

    # variance bound sharpness + ipw above bound
    theta = sp.pass_at_k(0.05, 8)
    check(close(sp.exact_indicator(0.05, 8)[1], theta * (1 - theta)),
          "indicator var sharp")
    check(sp.exact_ipw(0.05, 8, 0.85)[1] >= theta * (1 - theta),
          "ipw var above bound")
    check(close(sp.variance_lower_bound(theta, theta), theta * (1 - theta)),
          "bound at pi=theta")
    check(sp.variance_lower_bound(0.1, 0.0) == math.inf, "bound pi=0")

    # beta pool sanity: Beta(2,8) mean 0.2, monotone quantiles
    pool = sp.pool_ps(200, 2.0, 8.0)
    check(abs(sum(pool) / len(pool) - 0.2) < 0.01, "pool mean")
    check(all(a < b for a, b in zip(pool, pool[1:])), "pool monotone")
    check(close(sp.beta_quantile(0.5, 1.0, 1.0), 0.5, 1e-9), "beta median")

    # parity digest stable + case count
    values = sp.parity_cases()
    check(len(values) == 2400 * 4, "parity case count")
    check(sp.fnv1a_digest(values) == sp.fnv1a_digest(sp.parity_cases()),
          "digest deterministic")

    print(f"test_seqpass: {CHECKS}/{CHECKS} checks passed")


if __name__ == "__main__":
    main()
