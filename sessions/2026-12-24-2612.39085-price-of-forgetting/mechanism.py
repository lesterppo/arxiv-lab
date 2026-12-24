"""Exact-mechanism analysis for arXiv:2612.39085.

Paper: "Some Things Are Best Left Remembered: The Privacy Cost of Forgetting
in AI Agents" (Igor Santos-Grueiro, 2026-12-23), arXiv:2612.39085.

Model tested (the paper's exact stochastic mechanism, not LLM behaviour):
  N options; user acceptable set S is uniform over the C(N, k) k-subsets.
  A session's pick is uniform over S unless memory/seed forces a repeat.
  The service sees the set A of distinct observed picks, |A| = d, and infers S.
  Leakage in bits is I(S; A) = H(S) - H(S | A), and by symmetry of the uniform
  prior over k-subsets:
      H(S)        = log2 C(N, k)
      H(S | A)    = log2 C(N - d, k - d)
      I(S; A)     = log2 C(N, k) - E_d[log2 C(N - d, k - d)].
  Policies over T sessions:
    KEEP   : copy-memory; first pick repeated for all T sessions (d = 1).
    DELETE : copy-memory; deleted after session T/2, second half repeats a
             fresh independent uniform pick from S (d in {1, 2} for T >= 2).
    SEED   : pick uniform from S once, repeated always; deletion changes
             nothing (modelling a seed independent of the user; d = 1).
    NOMEM  : iid uniform pick from S every session; d has the occupancy
             distribution P(d=m) = (k)_m * S(T,m) / k^T, m = 1..min(k,T),
             where (k)_m is a falling factorial and S(T,m) a Stirling number of
             the second kind.

All expectations of d are exact rationals (fractions.Fraction). Leakage is
computed from the exact rational distribution of d using float log2 of exact
integer binomials.
"""

from __future__ import annotations

from fractions import Fraction
from math import comb, log2
from typing import Dict, Iterable, Tuple

POLICIES: Tuple[str, ...] = ("KEEP", "DELETE", "SEED", "NOMEM")

DEFAULT_GRID_NS = (10, 20, 50)
DEFAULT_GRID_KS = (2, 3, 4, 5, 10)
DEFAULT_GRID_TS = (2, 15, 30)


def _validate(N: int, k: int, T: int) -> None:
    if not isinstance(N, int) or isinstance(N, bool) or N < 1:
        raise ValueError(f"N must be a positive int, got {N!r}")
    if not isinstance(k, int) or isinstance(k, bool) or not (1 <= k <= N):
        raise ValueError(f"k must satisfy 1 <= k <= N={N}, got {k!r}")
    if not isinstance(T, int) or isinstance(T, bool) or T < 1:
        raise ValueError(f"T must be a positive int, got {T!r}")


def log2_comb(n: int, k: int) -> float:
    """log2 of the exact integer binomial coefficient C(n, k)."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid binomial C({n}, {k})")
    return log2(comb(n, k))


def delete_split(T: int) -> Tuple[int, int]:
    """Sessions before / after deletion under DELETE.

    Deletion happens after `max(1, T // 2)` sessions (T // 2 for even T, floor
    for odd T). For T = 1 there is no second half; DELETE degenerates to KEEP.
    """
    if T < 1:
        raise ValueError("T must be >= 1")
    first = max(1, T // 2)
    return first, T - first


def falling_factorial(k: int, m: int) -> int:
    """k * (k-1) * ... * (k-m+1), with (k)_0 = 1."""
    if m < 0 or m > k:
        raise ValueError(f"invalid falling factorial ({k})_{m}")
    out = 1
    for i in range(m):
        out *= k - i
    return out


def stirling2_table(n_max: int) -> list:
    """Stirling numbers of the second kind S(n, m), 0 <= n, m <= n_max."""
    if n_max < 0:
        raise ValueError("n_max must be >= 0")
    table = [[0] * (n_max + 1) for _ in range(n_max + 1)]
    table[0][0] = 1
    for n in range(1, n_max + 1):
        for m in range(1, n + 1):
            table[n][m] = table[n - 1][m - 1] + m * table[n - 1][m]
    return table


def d_distribution(policy: str, N: int, k: int, T: int) -> Dict[int, Fraction]:
    """Exact distribution of d = |distinct observed picks| under each policy."""
    _validate(N, k, T)
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")
    if policy in ("KEEP", "SEED"):
        return {1: Fraction(1)}
    if policy == "DELETE":
        first, second = delete_split(T)
        if second == 0 or k == 1:
            return {1: Fraction(1)}
        return {1: Fraction(1, k), 2: Fraction(k - 1, k)}
    # NOMEM: iid uniform draws from the k-element set S.
    if T == 1 or k == 1:
        return {1: Fraction(1)}
    table = stirling2_table(T)
    denom = k ** T
    dist: Dict[int, Fraction] = {}
    for m in range(1, min(k, T) + 1):
        s = table[T][m]
        if s == 0:
            continue
        p = Fraction(falling_factorial(k, m) * s, denom)
        if p:
            dist[m] = p
    return dist


def expected_distinct(policy: str, N: int, k: int, T: int) -> Fraction:
    """Exact rational E[distinct observed picks] under `policy`."""
    dist = d_distribution(policy, N, k, T)
    return sum((Fraction(m) * p for m, p in dist.items()), Fraction(0))


def leakage_bits(policy: str, N: int, k: int, T: int) -> float:
    """Exact-mechanism leakage I(S; A) in bits under `policy`."""
    dist = d_distribution(policy, N, k, T)
    h_prior = log2_comb(N, k)
    total = 0.0
    for d, p in dist.items():
        # float(Fraction) is correctly rounded in CPython.
        total += float(p) * (h_prior - log2_comb(N - d, k - d))
    return total


def price_of_forgetting_bits(N: int, k: int, T: int) -> float:
    """I_DELETE - I_KEEP in bits."""
    return leakage_bits("DELETE", N, k, T) - leakage_bits("KEEP", N, k, T)


def default_grid() -> Iterable[Tuple[int, int, int]]:
    """Registered grid: N in {10,20,50}, k in {2,3,4,5,10} with k < N, T in {2,15,30}."""
    for N in DEFAULT_GRID_NS:
        for k in DEFAULT_GRID_KS:
            if k >= N:
                continue
            for T in DEFAULT_GRID_TS:
                yield N, k, T


def frac_str(fr: Fraction) -> str:
    """Canonical reduced rational string 'num/den'."""
    return f"{fr.numerator}/{fr.denominator}"
