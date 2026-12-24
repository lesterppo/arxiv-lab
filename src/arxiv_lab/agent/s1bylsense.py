"""S1bylSense compute-investment grounding gate and calibration-regret theory.

Implements the deterministic CPU-only core of arXiv:2612.39510 ("S1bylSense:
Recursive Verifier Improvement with System 1 as Compute Investor"):
probability calibration and resolution (rather than standalone binary accuracy)
govern expected compute-investment regret across operating prices, and
asymmetric stopping thresholds (theta+, theta-) instantiate the Investment Gate
in Algorithm 1.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Iterable, List, Sequence, Tuple


def expected_improvement(p: float, a: float, b: float) -> float:
    """Single-round expected improvement g(p) = a*(1-p) - b*p = a - (a+b)*p (Eq. 1)."""
    return a - (a + b) * p


def compute_cutoff(a: float, b: float, lam: float) -> float:
    """Investment cutoff c_lambda = (a - lambda) / (a + b) (Eqs. 3-4)."""
    denom = a + b
    if denom <= 0.0:
        raise ValueError("a + b must be strictly positive")
    return (a - lam) / denom


def oracle_invest(p: float, a: float, b: float, lam: float) -> int:
    """Oracle compute-investment policy pi*_lambda(H) = 1[g(p) > lambda] (Eq. 3)."""
    return 1 if expected_improvement(p, a, b) > lam else 0


def estimated_invest(p_hat: float, a: float, b: float, lam: float) -> int:
    """Estimated compute-investment policy pi^_lambda(H) = 1[g(p_hat) > lambda] (Eq. 4)."""
    return 1 if expected_improvement(p_hat, a, b) > lam else 0


def net_return(
    true_probs: Sequence[float],
    policies: Sequence[int],
    a: float,
    b: float,
    lam: float,
) -> float:
    """Compute-penalized net return J_lambda(pi) = E[pi(H)*(g(p) - lambda)] (Eq. 2)."""
    if len(true_probs) != len(policies) or not true_probs:
        raise ValueError("true_probs and policies must be non-empty and equal length")
    total = 0.0
    for p, act in zip(true_probs, policies):
        total += float(act) * (expected_improvement(p, a, b) - lam)
    return total / len(true_probs)


def pointwise_regret(p: float, p_hat: float, a: float, b: float, lam: float) -> float:
    """Pointwise investment regret rho_lambda(H) = (pi* - pi^)*(g(p) - lambda) (App. A.1)."""
    pi_star = oracle_invest(p, a, b, lam)
    pi_hat = estimated_invest(p_hat, a, b, lam)
    return float(pi_star - pi_hat) * (expected_improvement(p, a, b) - lam)


def brier_decomposition_grouped(
    true_p: Sequence[float],
    p_hat: Sequence[float],
) -> dict:
    """Exact population calibration-refinement decomposition (Proposition 2.2, Eq. 6).

    Groups states by exact confidence report p_hat (discrete estimator values),
    computing r(p_hat) = E[p | p_hat] = E[Z | p_hat] and verifying:
      E[(p_hat - Z)^2] = E[p*(1-p)] + E[(p_hat - r(p_hat))^2] + E[(p - r(p_hat))^2]
      E[(p - r(p_hat))^2] = Var(p) - Var(r(p_hat))
    """
    n = len(true_p)
    if n == 0 or len(p_hat) != n:
        raise ValueError("true_p and p_hat must be non-empty and equal length")

    buckets: dict[float, List[float]] = {}
    for p, ph in zip(true_p, p_hat):
        buckets.setdefault(ph, []).append(p)

    mean_p = sum(true_p) / n
    irreducible = 0.0
    calibration_err = 0.0
    resolution_gap = 0.0
    mse_prob = 0.0
    var_r = 0.0
    var_p = 0.0
    mae_prob = 0.0

    for ph, ps in buckets.items():
        r = sum(ps) / len(ps)
        w = len(ps) / n
        calibration_err += w * (ph - r) ** 2
        var_r += w * (r - mean_p) ** 2
        for p in ps:
            irreducible += p * (1.0 - p)
            resolution_gap += (p - r) ** 2
            mse_prob += (p - ph) ** 2
            mae_prob += abs(p - ph)
            var_p += (p - mean_p) ** 2

    irreducible /= n
    resolution_gap /= n
    mse_prob /= n
    mae_prob /= n
    var_p /= n
    expected_brier = irreducible + mse_prob

    return {
        "expected_brier": expected_brier,
        "irreducible_uncertainty": irreducible,
        "calibration_error": calibration_err,
        "resolution_gap": resolution_gap,
        "prob_mse": mse_prob,
        "prob_mae": mae_prob,
        "var_p": var_p,
        "var_r": var_r,
        "decomp_error": abs((irreducible + calibration_err + resolution_gap) - expected_brier),
        "mse_sum_error": abs((calibration_err + resolution_gap) - mse_prob),
        "resolution_var_error": abs((var_p - var_r) - resolution_gap),
    }


def schervish_integrated_regret(
    true_p: Sequence[float],
    p_hat: Sequence[float],
    a: float,
    b: float,
    grid_steps: int = 2000,
) -> dict:
    """Numerical check of Schervish threshold-averaged identity (App. A.1).

    Computes (a+b)^2 * int_0^1 E[1[c between p, p_hat] * |p - c|] dc using
    deterministic midpoint quadrature and compares with ((a+b)^2 / 2) * E[(p - p_hat)^2].
    """
    n = len(true_p)
    if n == 0 or len(p_hat) != n:
        raise ValueError("true_p and p_hat must be non-empty and equal length")
    if grid_steps <= 0:
        raise ValueError("grid_steps must be positive")

    scale = (a + b) ** 2
    mse = sum((p - ph) ** 2 for p, ph in zip(true_p, p_hat)) / n
    exact_rhs = 0.5 * scale * mse

    # Analytical inner integral per pair gives exact check, plus midpoint quadrature
    # over c in [0, 1] directly matching the paper's integral expression.
    dx = 1.0 / grid_steps
    quad_sum = 0.0
    for k in range(grid_steps):
        c = (k + 0.5) * dx
        step_val = 0.0
        for p, ph in zip(true_p, p_hat):
            lo, hi = (p, ph) if p <= ph else (ph, p)
            if lo < c <= hi:
                step_val += abs(p - c)
        quad_sum += step_val / n
    lhs_quad = scale * quad_sum * dx

    rel_err = abs(lhs_quad - exact_rhs) / exact_rhs if exact_rhs > 0.0 else abs(lhs_quad)
    return {
        "lhs_quadrature": lhs_quad,
        "rhs_exact": exact_rhs,
        "abs_error": abs(lhs_quad - exact_rhs),
        "rel_error": rel_err,
    }


def stopping_thresholds(
    a: float,
    b: float,
    alpha_plus: float,
    alpha_minus: float,
    lam: float,
    a_minus: float | None = None,
    b_minus: float | None = None,
) -> Tuple[float, float]:
    """Interpretable stopping thresholds (theta+, theta-) (Proposition 3.1, Eq. 9)."""
    if alpha_plus <= 0.0 or alpha_minus <= 0.0:
        raise ValueError("alpha_plus and alpha_minus must be strictly positive")
    a_m = a if a_minus is None else a_minus
    b_m = b if b_minus is None else b_minus
    d_plus = a * alpha_plus + b * alpha_minus
    d_minus = a_m * alpha_minus + b_m * alpha_plus
    if d_plus <= 0.0 or d_minus <= 0.0:
        raise ValueError("threshold denominators must be strictly positive")
    theta_plus = (a * alpha_plus - lam) / d_plus
    theta_minus = (b_m * alpha_plus + lam) / d_minus
    return (theta_plus, theta_minus)


def expected_loss_reduction(
    v_t: int,
    s: float,
    a: float,
    b: float,
    alpha_plus: float,
    alpha_minus: float,
) -> float:
    """Expected loss reduction from one additional exploration round (App. A.3)."""
    if v_t == 1:
        return a * alpha_plus * (1.0 - s) - b * alpha_minus * s
    if v_t == -1:
        return a * alpha_minus * s - b * alpha_plus * (1.0 - s)
    raise ValueError("v_t must be +1 or -1")


def should_finalize(v_t: int, s_hat: float, theta_plus: float, theta_minus: float) -> bool:
    """Investment Gate finalize predicate (Proposition 3.1, Eq. 8)."""
    if v_t == 1:
        return s_hat >= theta_plus
    if v_t == -1:
        return s_hat <= theta_minus
    raise ValueError("v_t must be +1 or -1")


def asymmetric_regret_bound(
    mean_abs_err: float,
    a_plus: float,
    b_plus: float,
    alpha_plus: float,
    alpha_minus: float,
    a_minus: float | None = None,
    b_minus: float | None = None,
) -> float:
    """Asymmetric investment regret upper bound (App. A.3)."""
    a_m = a_plus if a_minus is None else a_minus
    b_m = b_plus if b_minus is None else b_minus
    lip = max(a_plus * alpha_plus + b_plus * alpha_minus, a_m * alpha_minus + b_m * alpha_plus)
    return lip * mean_abs_err


def gate_step(
    t: int,
    ok_0: bool,
    v_t: int,
    s_hat: float,
    theta_plus: float,
    theta_minus: float,
    cap: int,
) -> str:
    """Single checkpoint decision of Algorithm 1 (lines 11-23).

    Returns one of: 'finalize_accept', 'finalize_reject', 'early_reject', 'invest_s2'.
    """
    if t >= cap:
        return "finalize_accept" if v_t == 1 else "finalize_reject"
    if t == 0 and not ok_0:
        return "invest_s2"
    if t == 0 and s_hat <= theta_minus:
        return "early_reject"
    if should_finalize(v_t, s_hat, theta_plus, theta_minus):
        return "finalize_accept" if v_t == 1 else "finalize_reject"
    return "invest_s2"


@dataclass(frozen=True)
class EpisodeSummary:
    """Aggregated outcome of a synthetic Algorithm 1 grounding run."""

    investor_mode: str
    num_verifiers: int
    mean_s2_rounds: float
    accepted: int
    rejected: int
    correct_decisions: int
    accuracy: float
    soundness_errors: int
    coverage_errors: int
    total_penalty: float
    total_compute_cost: float
    net_utility: float
    pretest_bypasses: int
    early_rejects: int


def _clip01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _clamp_logit_noise(p: float, sigma: float, rng: random.Random) -> float:
    return _clip01(p + rng.gauss(0.0, sigma))


def simulate_grounding_episode(
    num_verifiers: int,
    seed: int,
    investor_mode: str,
    *,
    cap: int = 4,
    a: float = 0.35,
    b: float = 0.08,
    alpha_plus: float = 1.5,
    alpha_minus: float = 1.0,
    lam: float = 0.12,
    s1_sigma: float = 0.08,
) -> EpisodeSummary:
    """Deterministic synthetic simulation of Algorithm 1 across verifier drafts.

    Modes:
      - 's1bylsense': calibrated S1 compute investor using (theta+, theta-) gate
      - 'fixed_min': always finalize at t=0 (0 S2 rounds unless ok_0=False -> 1)
      - 'fixed_max': always invest up to checkpoint cap T
      - 'overconfident_s2': extreme/miscalibrated S2-style self-score (0.05/0.95)
    """
    if investor_mode not in {"s1bylsense", "fixed_min", "fixed_max", "overconfident_s2"}:
        raise ValueError(f"unknown investor_mode: {investor_mode}")

    rng = random.Random(seed)
    theta_plus, theta_minus = stopping_thresholds(a, b, alpha_plus, alpha_minus, lam)

    total_s2 = 0
    accepted = 0
    rejected = 0
    correct = 0
    soundness_err = 0
    coverage_err = 0
    pretest_bypasses = 0
    early_rejects = 0

    for _ in range(num_verifiers):
        # True label: 1 = valid and task-required, 0 = unsound/unnecessary
        y_true = 1 if rng.random() < 0.52 else 0
        # Initial syntactic pre-test fails 15% of the time (more often for unsound drafts)
        fail_prob = 0.08 if y_true == 1 else 0.25
        ok_0 = rng.random() >= fail_prob

        # Hidden latent confidence evolves cleanly toward truth as S2 invests rounds
        # Draft starts with imperfect posterior p_0
        if y_true == 1:
            p_cur = rng.uniform(0.35, 0.96) if ok_0 else rng.uniform(0.15, 0.55)
        else:
            p_cur = rng.uniform(0.04, 0.65) if ok_0 else rng.uniform(0.02, 0.35)

        v_t = 1  # Algorithm 1 line 8: provisional accept at t=0
        s2_used = 0
        final_v = v_t

        for t in range(cap + 1):
            if investor_mode == "fixed_min":
                if t == 0 and not ok_0:
                    action = "invest_s2"
                elif t == 0:
                    action = "finalize_accept"
                else:
                    action = "finalize_accept" if v_t == 1 else "finalize_reject"
            elif investor_mode == "fixed_max":
                if t >= cap:
                    action = "finalize_accept" if v_t == 1 else "finalize_reject"
                else:
                    action = "invest_s2"
            elif investor_mode == "s1bylsense":
                s_hat = _clamp_logit_noise(p_cur, s1_sigma, rng)
                action = gate_step(t, ok_0, v_t, s_hat, theta_plus, theta_minus, cap)
            else:  # overconfident_s2: miscalibrated extreme predictions
                # High binary flip noise toward 0.95/0.05 creates overconfidence
                noisy = _clamp_logit_noise(p_cur, 0.22, rng)
                s_hat = 0.95 if noisy >= 0.5 else 0.05
                action = gate_step(t, ok_0, v_t, s_hat, theta_plus, theta_minus, cap)

            if t == 0 and not ok_0 and action != "invest_s2":
                pretest_bypasses += 1

            if action == "early_reject":
                early_rejects += 1
                final_v = -1
                break
            if action == "finalize_accept":
                final_v = 1
                break
            if action == "finalize_reject":
                final_v = -1
                break

            # Execute one S2 grounding round (Explore, Revise, Decide)
            s2_used += 1
            # S2 repairs/moves p_cur toward truth with improvement rate a, spoilage rate b
            if rng.random() < a:
                p_cur = _clip01(p_cur + (0.28 if y_true == 1 else -0.28))
            elif rng.random() < b:
                p_cur = _clip01(p_cur + (-0.20 if y_true == 1 else 0.20))
            else:
                p_cur = _clip01(p_cur + rng.gauss(0.0, 0.04))
            # S2 updates provisional verdict from new sandbox evidence
            v_t = 1 if (p_cur + rng.gauss(0.0, 0.14)) >= 0.5 else -1
            final_v = v_t

        total_s2 += s2_used
        if final_v == 1:
            accepted += 1
            if y_true == 1:
                correct += 1
            else:
                soundness_err += 1
        else:
            rejected += 1
            if y_true == 0:
                correct += 1
            else:
                coverage_err += 1

    total_penalty = alpha_plus * soundness_err + alpha_minus * coverage_err
    total_cost = lam * total_s2
    net_utility = -(total_penalty + total_cost) / num_verifiers

    return EpisodeSummary(
        investor_mode=investor_mode,
        num_verifiers=num_verifiers,
        mean_s2_rounds=total_s2 / num_verifiers,
        accepted=accepted,
        rejected=rejected,
        correct_decisions=correct,
        accuracy=correct / num_verifiers,
        soundness_errors=soundness_err,
        coverage_errors=coverage_err,
        total_penalty=total_penalty,
        total_compute_cost=total_cost,
        net_utility=net_utility,
        pretest_bypasses=pretest_bypasses,
        early_rejects=early_rejects,
    )


def fnv1a_64_update(h: int, data: bytes) -> int:
    """Update a 64-bit FNV-1a digest."""
    for byte in data:
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def parity_fnv1a_hex(records: Iterable[str]) -> str:
    """Compute a compact 64-bit FNV-1a hex digest over UTF-8 canonical lines."""
    h = 0xCBF29CE484222325
    for line in records:
        h = fnv1a_64_update(h, line.encode("utf-8"))
        h = fnv1a_64_update(h, b"\n")
    return f"{h:016x}"


def canonical_parity_lines(seed: int = 20261224, count: int = 2500) -> List[str]:
    """Generate deterministic Python-vs-Rust parity records using SplitMix64 LCG.

    Using an explicit integer SplitMix64 PRNG guarantees byte-identical random
    inputs across Python and Rust with zero external dependencies.
    """
    state = seed & 0xFFFFFFFFFFFFFFFF
    mask = 0xFFFFFFFFFFFFFFFF

    def next_u64() -> int:
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return (z ^ (z >> 31)) & mask

    def next_unit() -> float:
        # 53-bit exact mantissa uniform in [0, 1)
        return (next_u64() >> 11) * (1.0 / (1 << 53))

    lines: List[str] = []
    for i in range(count):
        p = next_unit()
        p_hat = next_unit()
        a = 0.05 + 0.95 * next_unit()
        b = next_unit()
        lam = 1.4 * a * next_unit()
        alpha_p = 0.2 + 4.8 * next_unit()
        alpha_m = 0.2 + 4.8 * next_unit()
        v_t = 1 if (next_u64() & 1) else -1
        ok_0 = bool(next_u64() & 2)
        t = int(next_u64() % 5)
        cap = 4

        g = expected_improvement(p, a, b)
        reg = pointwise_regret(p, p_hat, a, b, lam)
        tp, tm = stopping_thresholds(a, b, alpha_p, alpha_m, lam)
        act = gate_step(t, ok_0, v_t, p_hat, tp, tm, cap)
        pi_s = oracle_invest(p, a, b, lam)
        pi_h = estimated_invest(p_hat, a, b, lam)

        lines.append(
            f"{i}|{pi_s}|{pi_h}|{act}|{g:.8f}|{reg:.8f}|{tp:.8f}|{tm:.8f}"
        )
    return lines
