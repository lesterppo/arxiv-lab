"""Deterministic certification accounting for agent-benchmark progress.

Implements the core statistical certification primitives from:
  Ayan Chatterjee, "How Much of Agent-Benchmark Progress Is Certifiable?"
  arXiv:2612.36344v1 (22 Dec 2026).

Key mechanisms implemented (pure Python stdlib, bounded, deterministic):
  1. Binary KL divergence ``kl_bernoulli(p, q)`` and selection penalty
     ``c = (b * ln(2) + ln(1 / (delta * pi(h)))) / n``.
  2. One-sided Chernoff-kl lower bound on ``[0, 1]`` for task-level vs.
     environment-level denominator accounting.
  3. Paired Chernoff-kl lower bound on ``[-bound, bound]``, which reduces on
     the all-ones sample (D_j = +bound) to ``(2 * exp(-c) - 1) * bound``.
  4. Exact selection-bit capacity ``b_max = n - log2(1 / (delta * pi(h)))``
     and minimum certifiable uniform gain under Chernoff-kl.
  5. Distribution-free Waudby-Smith & Ramdas (2024) predictable betting
     lower bound on paired differences ``D_j in [-bound, bound]``.
  6. Hierarchical benchmark certification comparing pooled task-level vs.
     equal-weight environment-level bounds.
  7. Compact SplitMix64 deterministic PRNG for cross-language Python/Rust
     parity testing without storing large fixture files.

No LLM calls, no network I/O, no external dependencies, no secrets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

LN_2 = math.log(2.0)
_BISECTION_ITERS = 100
_MASK_64 = (1 << 64) - 1


@dataclass(frozen=True)
class HierarchicalReport:
    """Comparison of task-level vs. environment-level certification bounds."""

    num_tasks: int
    num_environments: int
    delta: float
    b_bits: float
    prior_weight: float
    bound: float
    task_mean: float
    env_mean: float
    task_penalty: float
    env_penalty: float
    task_kl_lower: float
    env_kl_lower: float
    task_betting_lower: float
    env_betting_lower: float
    task_kl_certified: bool
    env_kl_certified: bool
    task_betting_certified: bool
    env_betting_certified: bool


def _validate_prob_params(delta: float, b_bits: float, prior_weight: float) -> None:
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if b_bits < 0.0 or not math.isfinite(b_bits):
        raise ValueError(f"b_bits must be finite and >= 0, got {b_bits}")
    if not (0.0 < prior_weight <= 1.0):
        raise ValueError(f"prior_weight must be in (0, 1], got {prior_weight}")


def kl_bernoulli(p: float, q: float) -> float:
    """Return the Bernoulli KL divergence ``kl(p || q)`` in nats."""
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {p}")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")
    if p == 0.0:
        return 0.0 if q == 0.0 else (-math.log(1.0 - q) if q < 1.0 else math.inf)
    if p == 1.0:
        return 0.0 if q == 1.0 else (-math.log(q) if q > 0.0 else math.inf)
    if q == 0.0 or q == 1.0:
        return math.inf
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def selection_penalty(
    n: int,
    delta: float = 0.05,
    b_bits: float = 0.0,
    prior_weight: float = 1.0,
) -> float:
    """Compute effective KL penalty ``c = (b * ln 2 + ln(1 / (delta * pi))) / n``."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    _validate_prob_params(delta, b_bits, prior_weight)
    return (b_bits * LN_2 + math.log(1.0 / (delta * prior_weight))) / float(n)


def chernoff_kl_lower_bound(
    sample_mean: float,
    n: int,
    delta: float = 0.05,
    b_bits: float = 0.0,
    prior_weight: float = 1.0,
) -> float:
    """Lower bound on mean of ``n`` bounded variables in ``[0, 1]``.

    Solves ``inf { q in [0, sample_mean] : kl(sample_mean || q) <= c }`` where
    ``c = selection_penalty(n, delta, b_bits, prior_weight)``.
    """
    if not (0.0 <= sample_mean <= 1.0):
        raise ValueError(f"sample_mean must be in [0, 1], got {sample_mean}")
    c = selection_penalty(n, delta=delta, b_bits=b_bits, prior_weight=prior_weight)
    if sample_mean == 0.0:
        return 0.0
    if sample_mean == 1.0:
        return math.exp(-c)
    lo, hi = 0.0, sample_mean
    for _ in range(_BISECTION_ITERS):
        mid = 0.5 * (lo + hi)
        if kl_bernoulli(sample_mean, mid) > c:
            lo = mid
        else:
            hi = mid
    return lo


def chernoff_kl_paired_lower_bound(
    diffs: Sequence[float],
    delta: float = 0.05,
    b_bits: float = 0.0,
    prior_weight: float = 1.0,
    bound: float = 1.0,
) -> float:
    """Paired Chernoff-kl lower bound for differences ``D_j in [-bound, bound]``.

    Maps ``X_j = (D_j + bound) / (2 * bound) in [0, 1]``, computes the
    one-sided Chernoff-kl lower bound on ``E[X]``, and maps back to
    ``[-bound, bound]``.

    On the all-ones sample (``D_j = +bound``), this equals exactly
    ``(2 * exp(-c) - 1) * bound``.
    """
    if bound <= 0.0 or not math.isfinite(bound):
        raise ValueError(f"bound must be finite and > 0, got {bound}")
    n = len(diffs)
    if n == 0:
        raise ValueError("diffs must be non-empty")
    for d in diffs:
        if d < -bound - 1e-12 or d > bound + 1e-12:
            raise ValueError(f"diff {d} outside [-{bound}, {bound}]")
    mean_d = sum(diffs) / float(n)
    x_bar = (mean_d + bound) / (2.0 * bound)
    x_bar = min(1.0, max(0.0, x_bar))
    q_lo = chernoff_kl_lower_bound(
        x_bar, n=n, delta=delta, b_bits=b_bits, prior_weight=prior_weight
    )
    return (2.0 * q_lo - 1.0) * bound


def max_selection_bits(
    n: int,
    delta: float = 0.05,
    prior_weight: float = 1.0,
) -> float:
    """Exact selection-bit threshold where paired Chernoff-kl all-ones bound hits 0.

    Returns ``n - log2(1 / (delta * prior_weight))``. Above this charge, no
    outcome in ``[-bound, bound]`` can certify a strictly positive gain.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    _validate_prob_params(delta, 0.0, prior_weight)
    return float(n) - math.log2(1.0 / (delta * prior_weight))


def min_certifiable_uniform_gain(
    n: int,
    delta: float = 0.05,
    b_bits: float = 0.0,
    prior_weight: float = 1.0,
    bound: float = 1.0,
) -> Optional[float]:
    """Minimum uniform gain ``epsilon in [0, bound]`` certifiable > 0.

    Returns ``None`` if ``c >= ln(2)`` (no outcome in ``[-bound, bound]``
    suffices).
    """
    if bound <= 0.0 or not math.isfinite(bound):
        raise ValueError(f"bound must be finite and > 0, got {bound}")
    c = selection_penalty(n, delta=delta, b_bits=b_bits, prior_weight=prior_weight)
    if c >= LN_2:
        return None
    lo, hi = 0.5, 1.0
    for _ in range(_BISECTION_ITERS):
        mid = 0.5 * (lo + hi)
        if kl_bernoulli(mid, 0.5) < c:
            lo = mid
        else:
            hi = mid
    return (2.0 * hi - 1.0) * bound


def _log_betting_wealth(
    x_seq: Sequence[float],
    mu: float,
    max_lambda: float = 0.99,
) -> float:
    """Log wealth ``sum_t ln(1 + lambda_t * (x_t - mu))`` for ``x_t in [0, 1]``.

    Uses the Waudby-Smith & Ramdas (2024) predictable plug-in stake:
      mu_hat_{t-1} = (0.5 + sum_{i<t} x_i) / t
      var_hat_{t-1} = (0.25 + sum_{i<t} (x_i - mu_hat_{i})^2) / t
      lambda_t = min(max_lambda, sqrt(2 * ln(2) / (var_hat_{t-1} * n)))
    clamped strictly below ``1 / max(mu, 1 - mu)``? Here we use the standard
    non-negative betting stake for the lower-bound test ``H0: E[X] <= mu``:
    ``0 <= lambda_t <= min(max_lambda, 0.99 / max(mu, 1e-12))`` so that
    ``1 + lambda_t * (x_t - mu) > 0`` always holds for every ``x_t in [0, 1]``.
    """
    n = len(x_seq)
    if n == 0:
        return 0.0
    log_w = 0.0
    s_x = 0.0
    s_var = 0.0
    safe_cap = max_lambda / max(mu, 1e-12) if mu > 0.0 else max_lambda
    scale_num = math.sqrt(2.0 * LN_2 / float(n))
    for t_idx, x_t in enumerate(x_seq, start=1):
        mu_hat = (0.5 + s_x) / float(t_idx)
        var_hat = (0.25 + s_var) / float(t_idx)
        lam = scale_num / math.sqrt(max(var_hat, 1e-9))
        lam = min(lam, max_lambda, safe_cap)
        lam = max(0.0, lam)
        factor = 1.0 + lam * (x_t - mu)
        if factor <= 1e-15:
            return -math.inf
        log_w += math.log(factor)
        s_x += x_t
        diff = x_t - mu_hat
        s_var += diff * diff
    return log_w


def waudby_smith_ramdas_betting_lower_bound(
    diffs: Sequence[float],
    delta: float = 0.05,
    b_bits: float = 0.0,
    prior_weight: float = 1.0,
    bound: float = 1.0,
    max_lambda: float = 0.9,
) -> float:
    """Distribution-free betting lower bound on ``E[D_j]`` for ``D_j in [-bound, bound]``.

    Finds the infimum ``mu in [0, 1]`` on the rescaled sequence
    ``X_j = (D_j + bound) / (2 * bound)`` for which the predictable betting
    log-wealth does not exceed ``b * ln(2) + ln(1 / (delta * prior_weight))``,
    then maps back to ``[-bound, bound]``.
    """
    if bound <= 0.0 or not math.isfinite(bound):
        raise ValueError(f"bound must be finite and > 0, got {bound}")
    if not (0.0 < max_lambda < 1.0):
        raise ValueError(f"max_lambda must be in (0, 1), got {max_lambda}")
    _validate_prob_params(delta, b_bits, prior_weight)
    n = len(diffs)
    if n == 0:
        raise ValueError("diffs must be non-empty")

    x_seq: List[float] = []
    for d in diffs:
        if d < -bound - 1e-12 or d > bound + 1e-12:
            raise ValueError(f"diff {d} outside [-{bound}, {bound}]")
        x_seq.append(min(1.0, max(0.0, (d + bound) / (2.0 * bound))))

    threshold = b_bits * LN_2 + math.log(1.0 / (delta * prior_weight))
    if _log_betting_wealth(x_seq, 0.0, max_lambda=max_lambda) <= threshold:
        return -bound

    lo, hi = 0.0, 1.0
    for _ in range(_BISECTION_ITERS):
        mid = 0.5 * (lo + hi)
        if _log_betting_wealth(x_seq, mid, max_lambda=max_lambda) > threshold:
            lo = mid
        else:
            hi = mid
    return (2.0 * lo - 1.0) * bound


def certify_hierarchical(
    task_diffs_by_env: Mapping[str, Sequence[float]],
    delta: float = 0.05,
    b_bits: float = 0.0,
    prior_weight: float = 1.0,
    bound: float = 1.0,
) -> HierarchicalReport:
    """Compare pooled task-level vs. equal-weight environment-level bounds."""
    if not task_diffs_by_env:
        raise ValueError("task_diffs_by_env must be non-empty")
    env_keys = sorted(task_diffs_by_env.keys())
    all_task_diffs: List[float] = []
    env_means: List[float] = []
    for key in env_keys:
        seq = task_diffs_by_env[key]
        if not seq:
            raise ValueError(f"environment {key!r} has no tasks")
        all_task_diffs.extend(seq)
        env_means.append(sum(seq) / float(len(seq)))

    n_tasks = len(all_task_diffs)
    n_envs = len(env_means)
    task_pen = selection_penalty(n_tasks, delta, b_bits, prior_weight)
    env_pen = selection_penalty(n_envs, delta, b_bits, prior_weight)

    task_kl = chernoff_kl_paired_lower_bound(
        all_task_diffs, delta, b_bits, prior_weight, bound
    )
    env_kl = chernoff_kl_paired_lower_bound(
        env_means, delta, b_bits, prior_weight, bound
    )
    task_bet = waudby_smith_ramdas_betting_lower_bound(
        all_task_diffs, delta, b_bits, prior_weight, bound
    )
    env_bet = waudby_smith_ramdas_betting_lower_bound(
        env_means, delta, b_bits, prior_weight, bound
    )

    return HierarchicalReport(
        num_tasks=n_tasks,
        num_environments=n_envs,
        delta=delta,
        b_bits=b_bits,
        prior_weight=prior_weight,
        bound=bound,
        task_mean=sum(all_task_diffs) / float(n_tasks),
        env_mean=sum(env_means) / float(n_envs),
        task_penalty=task_pen,
        env_penalty=env_pen,
        task_kl_lower=task_kl,
        env_kl_lower=env_kl,
        task_betting_lower=task_bet,
        env_betting_lower=env_bet,
        task_kl_certified=(task_kl > 0.0),
        env_kl_certified=(env_kl > 0.0),
        task_betting_certified=(task_bet > 0.0),
        env_betting_certified=(env_bet > 0.0),
    )


class SplitMix64:
    """Deterministic 64-bit PRNG matching the Rust port bit-for-bit."""

    def __init__(self, seed: int) -> None:
        self.state = seed & _MASK_64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK_64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK_64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK_64
        return (z ^ (z >> 31)) & _MASK_64

    def next_f64(self) -> float:
        """Uniform float in [0, 1) using top 53 bits."""
        return float(self.next_u64() >> 11) * (1.0 / float(1 << 53))

    def next_range_int(self, lo: int, hi: int) -> int:
        """Uniform integer in [lo, hi] inclusive."""
        span = hi - lo + 1
        return lo + (self.next_u64() % span)


def generate_parity_case(rng: SplitMix64) -> Tuple[List[float], float, float, float]:
    """Generate a single compact parity test case ``(diffs, delta, b_bits, bound)``."""
    n = rng.next_range_int(4, 48)
    delta_choices = (0.01, 0.025, 0.05, 0.10)
    delta = delta_choices[rng.next_range_int(0, len(delta_choices) - 1)]
    b_bits = float(rng.next_range_int(0, 16)) * 0.5
    bound = 1.0
    bias = rng.next_f64() * 1.4 - 0.2  # [-0.2, 1.2) shifted toward positive
    diffs = []
    for _ in range(n):
        u = rng.next_f64()
        # Bounded paired difference in [-1, 1]
        d = max(-1.0, min(1.0, (2.0 * u - 1.0) * 0.65 + bias * 0.5))
        diffs.append(d)
    return diffs, delta, b_bits, bound
