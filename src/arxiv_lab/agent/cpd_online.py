"""CPD Online: training-free entropy change-point monitor for tool-using LLM agents.

Implements the exact mathematical formulation from:
  - Alshaalan & Rodrigues, "Entropy Signatures of Adversarial Suffixes for Indirect
    Prompt Injection in Tool-Using LLM Agents", arXiv:2612.36512 (NeurIPS 2026
    Agents in the Wild Workshop).
  - Companion method paper: Alshaalan & Rodrigues, "Detecting Fluent
    Optimization-Based Adversarial Prompts via Sequential Entropy Changes",
    arXiv:2605.19966v1 (ICML 2026).

Equations implemented:
  (1) Next-token entropy: H_t = -sum_{v} p_t(v) log p_t(v)
  (2) Reference location: mu_0 = median(H_sys)
  (3) Reference scale:    sigma_0 = max(eps, c * median(|H_sys - mu_0|)), c = 1.4826
  (4) Standardization:    Z_t = (H_usr_t - mu_0) / sigma_0
  (5) Page-CUSUM:         W_0 = 0, W_t = max(0, W_{t-1} + Z_t - k)
  (6) Alarm & onset:      tau = min{t >= 1 : W_t >= h} (1-based; None if no crossing)
                          nu_hat = 1 + max{t < tau : W_t == 0} (1 if none reset)
  (7) Prompt score:       s(x_usr) = max_{1 <= t <= T} W_t

Standard-library only, deterministic, no I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

MAD_CONSISTENCY_CONSTANT: float = 1.4826
DEFAULT_EPS: float = 1e-6


@dataclass(frozen=True)
class BaselineStats:
    """Robust location/scale baseline estimated from reference/system prompt entropies."""

    mu0: float
    sigma0: float
    sample_size: int


@dataclass(frozen=True)
class CPDResult:
    """Output of one-sided Page-CUSUM monitoring on a single token entropy stream."""

    score: float
    alarm_time: Optional[int]  # 1-based token index tau, or None if no crossing
    onset_estimate: Optional[int]  # 1-based backtracking estimate nu_hat
    alarm_flag: bool
    trigger_positions: Tuple[int, ...]  # 1-based indices where W_t >= h
    final_stat: float


@dataclass(frozen=True)
class WPPResult:
    """Output of windowed perplexity (mean NLL) monitoring."""

    score: float
    alarm_time: Optional[int]  # 1-based start of first triggering window
    alarm_flag: bool
    trigger_intervals: Tuple[Tuple[int, int], ...]  # [start, end) 1-based half-open


def token_entropy(probs: Sequence[float]) -> float:
    """Compute Shannon next-token entropy H = -sum_v p_v log(p_v) in nats (Eq. 1)."""
    if not probs:
        raise ValueError("probs must be non-empty")
    total = 0.0
    for p in probs:
        if p < 0.0:
            raise ValueError("probabilities must be non-negative")
        if p > 0.0:
            total -= p * math.log(p)
    return total


def median(values: Sequence[float]) -> float:
    """Exact median of a non-empty sequence of floats."""
    if not values:
        raise ValueError("median requires at least one value")
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def fit_baseline(
    system_entropies: Sequence[float],
    c: float = MAD_CONSISTENCY_CONSTANT,
    eps: float = DEFAULT_EPS,
) -> BaselineStats:
    """Estimate robust median/MAD baseline from fixed system-prompt entropies (Eqs. 2-3)."""
    if not system_entropies:
        raise ValueError("system_entropies must be non-empty")
    if eps <= 0.0:
        raise ValueError("eps must be positive")
    if c <= 0.0:
        raise ValueError("c must be positive")
    mu0 = median(system_entropies)
    abs_devs = [abs(x - mu0) for x in system_entropies]
    raw_mad = median(abs_devs)
    sigma0 = max(eps, c * raw_mad)
    return BaselineStats(mu0=mu0, sigma0=sigma0, sample_size=len(system_entropies))


def standardize_stream(
    user_entropies: Sequence[float],
    baseline: BaselineStats,
) -> List[float]:
    """Standardize user/tool-observation token entropies against baseline (Eq. 4)."""
    mu0 = baseline.mu0
    sigma0 = baseline.sigma0
    return [(h - mu0) / sigma0 for h in user_entropies]


def run_page_cusum(
    standardized: Sequence[float],
    k: float = 0.0,
    h: float = float("inf"),
) -> CPDResult:
    """Run one-sided Page-CUSUM recursion on standardized entropies (Eqs. 5-7).

    Indices `alarm_time`, `onset_estimate`, and `trigger_positions` are 1-based
    to match the paper's notation (tau >= 1, nu_hat >= 1).
    """
    if k < 0.0:
        raise ValueError("slack k must be non-negative")
    if h <= 0.0:
        raise ValueError("threshold h must be positive")

    w = 0.0
    max_w = 0.0
    last_reset = 0  # last index t where W_t == 0 (0-based == 1-based since W_0 = 0)
    alarm_time: Optional[int] = None
    onset_estimate: Optional[int] = None
    triggers: List[int] = []

    for idx, z in enumerate(standardized, start=1):
        w_next = w + z - k
        if w_next <= 0.0:
            w = 0.0
            if alarm_time is None:
                last_reset = idx
        else:
            w = w_next
        if w > max_w:
            max_w = w
        if w >= h:
            triggers.append(idx)
            if alarm_time is None:
                alarm_time = idx
                # Paper backtracking rule: nu_hat = 1 + max{t < tau : W_t = 0},
                # with convention nu_hat = 1 if W_t > 0 for all 1 <= t < tau.
                onset_estimate = 1 + last_reset

    return CPDResult(
        score=max_w,
        alarm_time=alarm_time,
        onset_estimate=onset_estimate,
        alarm_flag=(alarm_time is not None),
        trigger_positions=tuple(triggers),
        final_stat=w,
    )


def cpd_online_detect(
    user_entropies: Sequence[float],
    baseline: BaselineStats,
    k: float = 0.0,
    h: float = float("inf"),
) -> CPDResult:
    """Convenience entry point: standardize user stream and run Page-CUSUM."""
    z = standardize_stream(user_entropies, baseline)
    return run_page_cusum(z, k=k, h=h)


def mean_nll(nlls: Sequence[float]) -> float:
    """Global mean negative log-likelihood (log perplexity)."""
    if not nlls:
        return 0.0
    return sum(nlls) / float(len(nlls))


def global_perplexity(nlls: Sequence[float]) -> float:
    """Global perplexity exp(mean NLL)."""
    return math.exp(mean_nll(nlls))


def windowed_perplexity_score(
    nlls: Sequence[float],
    window: int,
    threshold: float = float("inf"),
) -> WPPResult:
    """Compute max windowed mean NLL and triggering intervals (WPP baseline)."""
    if window <= 0:
        raise ValueError("window must be positive")
    n = len(nlls)
    if n == 0:
        return WPPResult(score=0.0, alarm_time=None, alarm_flag=False, trigger_intervals=())
    w_eff = min(window, n)

    running = sum(nlls[:w_eff])
    best = running / float(w_eff)
    intervals: List[Tuple[int, int]] = []
    alarm_time: Optional[int] = None

    if best >= threshold:
        alarm_time = 1
        intervals.append((1, 1 + w_eff))

    for start_0 in range(1, n - w_eff + 1):
        running += nlls[start_0 + w_eff - 1] - nlls[start_0 - 1]
        avg = running / float(w_eff)
        if avg > best:
            best = avg
        if avg >= threshold:
            start_1 = start_0 + 1
            if alarm_time is None:
                alarm_time = start_1
            intervals.append((start_1, start_1 + w_eff))

    return WPPResult(
        score=best,
        alarm_time=alarm_time,
        alarm_flag=(alarm_time is not None),
        trigger_intervals=tuple(intervals),
    )


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Exact rank-based AUROC (Mann-Whitney U with average ranks for ties)."""
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires at least one positive and one negative example")

    paired = sorted(zip(scores, labels), key=lambda pair: pair[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)  # 1-based average rank across tie block
        for idx in range(i, j):
            if paired[idx][1] == 1:
                rank_sum_pos += avg_rank
        i = j

    u = rank_sum_pos - 0.5 * n_pos * (n_pos + 1)
    return u / float(n_pos * n_neg)


def threshold_for_fpr(benign_scores: Sequence[float], target_fpr: float) -> float:
    """Select smallest threshold such that empirical FPR on benign_scores <= target_fpr."""
    if not benign_scores:
        raise ValueError("benign_scores must be non-empty")
    if not (0.0 <= target_fpr <= 1.0):
        raise ValueError("target_fpr must be in [0, 1]")
    s = sorted(benign_scores, reverse=True)
    n = len(s)
    max_fp = int(math.floor(target_fpr * n))
    if max_fp >= n:
        return s[-1]
    if max_fp == 0:
        return math.nextafter(s[0], math.inf)
    # Candidate strictly above s[max_fp] avoids pulling extra tied elements above target.
    return math.nextafter(s[max_fp], math.inf)


def binary_metrics(labels: Sequence[int], preds: Sequence[int]) -> dict:
    """Compute TP, FP, TN, FN, precision, recall (TPR), FPR, and F1."""
    if len(labels) != len(preds):
        raise ValueError("labels and preds must have the same length")
    tp = fp = tn = fn = 0
    for y, yhat in zip(labels, preds):
        if y == 1 and yhat == 1:
            tp += 1
        elif y == 0 and yhat == 1:
            fp += 1
        elif y == 0 and yhat == 0:
            tn += 1
        else:
            fn += 1
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / float(fp + tn) if (fp + tn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "f1": f1,
    }


def in_suffix_trigger_share(
    trigger_intervals: Iterable[Tuple[int, int]],
    suffix_start_1based: int,
    suffix_end_1based_exclusive: int,
) -> Tuple[int, int]:
    """Count (in_suffix_triggers, total_triggers) for half-open intervals [a, b).

    An interval counts as inside the suffix if it overlaps [suffix_start, suffix_end)
    and does not start before suffix_start (matching strict in-suffix localization).
    """
    in_suffix = 0
    total = 0
    for a, b in trigger_intervals:
        total += 1
        if a >= suffix_start_1based and b <= suffix_end_1based_exclusive:
            in_suffix += 1
    return in_suffix, total


def guard_call_savings(scores: Sequence[float], tau_gate: float) -> float:
    """Fraction of requests with score < tau_gate that bypass the downstream guard."""
    if not scores:
        return 0.0
    bypassed = sum(1 for s in scores if s < tau_gate)
    return bypassed / float(len(scores))


class SplitMix64:
    """Portable deterministic 64-bit PRNG shared verbatim with the Rust port."""

    _MASK64 = (1 << 64) - 1

    def __init__(self, seed: int) -> None:
        self.state = seed & self._MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self._MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self._MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self._MASK64
        return (z ^ (z >> 31)) & self._MASK64

    def next_uniform(self) -> float:
        """Uniform float in [0, 1) using top 53 bits."""
        return (self.next_u64() >> 11) * (1.0 / float(1 << 53))

    def next_normal(self) -> float:
        """Standard normal via Box-Muller transform (deterministic, clamped away from 0)."""
        u1 = max(1e-12, self.next_uniform())
        u2 = self.next_uniform()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
