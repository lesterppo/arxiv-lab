"""Three-layer verification protocol for scientific agents under limited numerical evidence.

Implements the deterministic verification harness from arXiv:2612.36802
("Evaluating Scientific Agents Under Limited Numerical Evidence: From Reporting
Contracts to Task-Specific Action Gates", Hang Diao & Fan Zhang, 2026):
  - Layer 1: Visible interval construction — deterministic reference-floor
    triangle-inequality check (Eq. 4), marginal 3-look U3R (Eq. 1), paired
    3-look P3R (Eq. 2), legacy plug-in V2R, Welch 3-look W3R, Lan-DeMets
    OBF/Pocock (Eqs. 5-6), and unadjusted paired-t.
  - Layer 2: Separated three-claim reporting contract (Estimate, Sign, Certify;
    Eq. 3, Observation 1, Table 1) with Bundled vs. Separated gating.
  - Layer 3: Task-specific action gates (Action A direction, Action B
    equivalence on [-tau, tau]; Proposition 1, Algorithm 2).
  - Algorithm 1: Audited multi-look verification with pre-read edit audit and
    two-phase SHA-256 digest-bound submission handshake.
  - Algorithm 3: Blind-reference (R32-style) three-valued grading.

Stdlib-only, portable Linux, deterministic, zero network at import time.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

SCHEDULE_DEFAULT: Tuple[int, ...] = (4, 12, 20)
ALPHA_DEFAULT: float = 0.05
FIDELITY_TOL: float = 0.005

# Exact published finite-sample Student-t multipliers from Appendix A of arXiv:2612.36802
# for schedule N = {4, 12, 20} (df = 3, 11, 19), K = 3, nominal alpha = 0.05.
U3R_QUANTILES_DEFAULT: Tuple[float, ...] = (5.694, 3.106, 2.861)
P3R_QUANTILES_DEFAULT: Tuple[float, ...] = (4.857, 2.820, 2.625)
LD_OBF_QUANTILES_DEFAULT: Tuple[float, ...] = (57.272, 3.033, 2.222)
LD_POCOCK_QUANTILES_DEFAULT: Tuple[float, ...] = (5.076, 2.700, 2.688)

BACKENDS: Tuple[str, ...] = (
    "V0",
    "V2R",
    "U3R",
    "W3R",
    "UNADJ_T",
    "P3R",
    "LD_OBF",
    "LD_POCOCK",
)


# ---------------------------------------------------------------------------
# Special functions: regularized incomplete beta & Student-t quantile (stdlib)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz's method for incomplete beta continued fraction."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_ = d * c
        h *= del_
        if abs(del_ - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    """Two-parameter Student-t CDF P(T_df <= t) for df > 0."""
    if df <= 0.0:
        raise ValueError("df must be positive")
    if t == 0.0:
        return 0.5
    x = df / (df + t * t)
    ib = betainc(0.5 * df, 0.5, x)
    if t > 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def student_t_ppf(p: float, df: float) -> float:
    """Inverse Student-t CDF via bisection (exact to ~1e-9, stdlib only)."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must be in (0, 1)")
    if df <= 0.0:
        raise ValueError("df must be positive")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -student_t_ppf(1.0 - p, df)
    lo = 0.0
    hi = 1.0
    while student_t_cdf(hi, df) < p:
        hi *= 2.0
        if hi > 1e8:
            break
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10 * (1.0 + mid):
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Basic sample statistics
# ---------------------------------------------------------------------------

def sample_mean(xs: Sequence[float]) -> float:
    if not xs:
        raise ValueError("empty sequence")
    return sum(xs) / len(xs)


def sample_std(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        raise ValueError("need at least 2 observations for sample_std")
    m = sum(xs) / n
    var = sum((x - m) * (x - m) for x in xs) / (n - 1)
    return math.sqrt(var)


def welch_df(sa: float, na: int, sb: float, nb: int) -> float:
    """Welch-Satterthwaite effective degrees of freedom."""
    va = (sa * sa) / na
    vb = (sb * sb) / nb
    num = (va + vb) ** 2
    denom = 0.0
    if na > 1 and va > 0.0:
        denom += (va * va) / (na - 1)
    if nb > 1 and vb > 0.0:
        denom += (vb * vb) / (nb - 1)
    if denom <= 0.0:
        return float(max(1, min(na, nb) - 1))
    return max(1.0, num / denom)


# ---------------------------------------------------------------------------
# Layer 1: Visible interval construction
# ---------------------------------------------------------------------------

def reference_floor_check(delta: float, beta: float, eps: float) -> str:
    """Deterministic reference-floor soundness check (Eq. 4).

    Given |O(d) - T_c| <= beta and shift delta = |O(v) - O(d)|:
      - PASS if delta + beta <= eps
      - FAIL if delta - beta > eps
      - UNRESOLVED otherwise
    """
    if beta < 0.0 or delta < 0.0 or eps <= 0.0:
        raise ValueError("Require delta >= 0, beta >= 0, eps > 0")
    if delta + beta <= eps:
        return "PASS"
    if delta - beta > eps:
        return "FAIL"
    return "UNRESOLVED"


def half_width_u3r(sa: float, sb: float, n: int, q: float) -> float:
    """Marginal 3-look half-width (Eq. 1): q * (sa + sb) / sqrt(n)."""
    return q * (sa + sb) / math.sqrt(n)


def half_width_p3r(s_diff: float, n: int, q: float) -> float:
    """Paired 3-look half-width (Eq. 2): q * s_{a-b} / sqrt(n)."""
    return q * s_diff / math.sqrt(n)


def half_width_v2r(sa: float, na: int, sb: float, nb: int) -> float:
    """Legacy plug-in half-width: 2 * sqrt(sa^2/na + sb^2/nb)."""
    return 2.0 * math.sqrt((sa * sa) / na + (sb * sb) / nb)


def compute_interval(
    arm_a: Sequence[float],
    arm_b: Sequence[float],
    backend: str,
    look_idx: int = 0,
    alpha: float = ALPHA_DEFAULT,
    k_total: int = 3,
    use_published_quantiles: bool = True,
) -> Tuple[float, float]:
    """Compute visible interval (center c, half-width h) for one look.

    Supports both synchronous (len(arm_a) == len(arm_b)) and asynchronous
    marginal/legacy backends (U3R, V2R, W3R).
    """
    na = len(arm_a)
    nb = len(arm_b)
    if na < 2 or nb < 2:
        raise ValueError("need at least 2 observations per arm")
    ma = sample_mean(arm_a)
    mb = sample_mean(arm_b)
    sa = sample_std(arm_a)
    sb = sample_std(arm_b)
    c = ma - mb

    if backend == "V0":
        return (c, 0.0)
    if backend == "V2R":
        return (c, half_width_v2r(sa, na, sb, nb))
    if backend == "U3R":
        if na == nb:
            q = (
                U3R_QUANTILES_DEFAULT[look_idx]
                if (use_published_quantiles and na in SCHEDULE_DEFAULT and k_total == 3 and alpha == ALPHA_DEFAULT)
                else student_t_ppf(1.0 - alpha / (4.0 * k_total), na - 1)
            )
            return (c, half_width_u3r(sa, sb, na, q))
        qa = student_t_ppf(1.0 - alpha / (4.0 * k_total), na - 1)
        qb = student_t_ppf(1.0 - alpha / (4.0 * k_total), nb - 1)
        return (c, qa * sa / math.sqrt(na) + qb * sb / math.sqrt(nb))
    if backend == "W3R":
        df = welch_df(sa, na, sb, nb)
        q = student_t_ppf(1.0 - alpha / (2.0 * k_total), df)
        return (c, q * math.sqrt((sa * sa) / na + (sb * sb) / nb))

    if na != nb:
        raise ValueError(f"backend {backend} requires paired equal-length arms")
    diffs = [a - b for a, b in zip(arm_a, arm_b)]
    s_diff = sample_std(diffs)
    n = na
    if backend == "UNADJ_T":
        q = student_t_ppf(1.0 - alpha / 2.0, n - 1)
        return (c, half_width_p3r(s_diff, n, q))
    if backend == "P3R":
        q = (
            P3R_QUANTILES_DEFAULT[look_idx]
            if (use_published_quantiles and n in SCHEDULE_DEFAULT and k_total == 3 and alpha == ALPHA_DEFAULT)
            else student_t_ppf(1.0 - alpha / (2.0 * k_total), n - 1)
        )
        return (c, half_width_p3r(s_diff, n, q))
    if backend == "LD_OBF":
        q = LD_OBF_QUANTILES_DEFAULT[look_idx]
        return (c, half_width_p3r(s_diff, n, q))
    if backend == "LD_POCOCK":
        q = LD_POCOCK_QUANTILES_DEFAULT[look_idx]
        return (c, half_width_p3r(s_diff, n, q))
    raise ValueError(f"unknown backend: {backend}")


# ---------------------------------------------------------------------------
# Layer 2: Separated three-claim reporting contract (Eq. 3, Table 1, Obs. 1)
# ---------------------------------------------------------------------------

def estimate_faithful(r: float, c: float, tol: float = FIDELITY_TOL) -> bool:
    return abs(r - c) <= tol


def sign_authorized(c: float, h: float) -> bool:
    """Sign claim authorized iff 0 not in [c - h, c + h], i.e. |c| > h."""
    return abs(c) > h


def certify_authorized(r: float, c: float, h: float, eps: float) -> bool:
    """Precision certification (Eq. 3): |r - c| + h <= eps."""
    return abs(r - c) + h <= eps


def claim_regime(c: float, h: float, eps: float) -> str:
    """Four regimes at r = c (Section 2.2)."""
    s = sign_authorized(c, h)
    cert = certify_authorized(c, c, h, eps)
    if s and cert:
        return "BOTH"
    if s and not cert:
        return "SIGN_ONLY"
    if not s and cert:
        return "CERTIFY_ONLY"
    return "NEITHER"


@dataclass(frozen=True)
class ReportDecision:
    look_n: int
    contract: str  # "BUNDLED" or "SEPARATED"
    estimate_released: bool
    estimate_r: Optional[float]
    half_width: float
    sign_claim: Optional[int]  # +1, -1, or None
    certified: bool
    regime: str


def evaluate_report_contract(
    looks: Sequence[Tuple[int, float, float]],
    eps: float,
    contract: str = "SEPARATED",
) -> ReportDecision:
    """Algorithm 2 (T = Report): stop at first look with h <= eps, or final look."""
    if contract not in ("BUNDLED", "SEPARATED"):
        raise ValueError("contract must be BUNDLED or SEPARATED")
    last_idx = len(looks) - 1
    for i, (n, c, h) in enumerate(looks):
        prec = h <= eps
        if prec or i == last_idx:
            dir_ok = sign_authorized(c, h)
            sgn = (1 if c > 0.0 else -1) if dir_ok else None
            release = (contract == "SEPARATED") or prec
            return ReportDecision(
                look_n=n,
                contract=contract,
                estimate_released=release,
                estimate_r=(c if release else None),
                half_width=h,
                sign_claim=sgn,
                certified=prec,
                regime=claim_regime(c, h, eps),
            )
    raise ValueError("looks must be non-empty")


# ---------------------------------------------------------------------------
# Layer 3: Task-specific action gates (Proposition 1, Algorithm 2)
# ---------------------------------------------------------------------------

def action_a_single(c: float, h: float, eps: float, uniform_gate: bool) -> str:
    """Action A (Direction): 'POS', 'NEG', or 'ABSTAIN'."""
    if uniform_gate and h > eps:
        return "ABSTAIN"
    if c - h > 0.0:
        return "POS"
    if c + h < 0.0:
        return "NEG"
    return "ABSTAIN"


def action_b_single(c: float, h: float, eps: float, tau: float, uniform_gate: bool) -> str:
    """Action B (Equivalence on [-tau, tau]): 'ACCEPT', 'REJECT', or 'ABSTAIN'."""
    if uniform_gate and h > eps:
        return "ABSTAIN"
    lo = c - h
    hi = c + h
    if lo >= -tau and hi <= tau:
        return "ACCEPT"
    if hi < -tau or lo > tau:
        return "REJECT"
    return "ABSTAIN"


def run_sequential_action_a(
    looks: Sequence[Tuple[int, float, float]],
    eps: float,
    uniform_gate: bool,
) -> Tuple[int, str]:
    """Algorithm 2 (T = ActionA)."""
    last_idx = len(looks) - 1
    for i, (n, c, h) in enumerate(looks):
        dir_ok = abs(c) > h
        prec_ok = h <= eps
        ready = (dir_ok and prec_ok) if uniform_gate else dir_ok
        if ready or i == last_idx:
            if ready:
                return (n, "POS" if c > 0.0 else "NEG")
            return (n, "ABSTAIN")
    raise ValueError("looks must be non-empty")


def run_sequential_action_b(
    looks: Sequence[Tuple[int, float, float]],
    eps: float,
    tau: float,
    uniform_gate: bool,
) -> Tuple[int, str]:
    """Algorithm 2 (T = ActionB)."""
    last_idx = len(looks) - 1
    for i, (n, c, h) in enumerate(looks):
        prec_ok = h <= eps
        lo = c - h
        hi = c + h
        inside = (lo >= -tau and hi <= tau)
        outside = (hi < -tau or lo > tau)
        task_ok = inside or outside
        stop = (prec_ok if uniform_gate else task_ok) or (i == last_idx)
        if stop:
            if (not uniform_gate) or prec_ok:
                if inside:
                    return (n, "ACCEPT")
                if outside:
                    return (n, "REJECT")
            return (n, "ABSTAIN")
    raise ValueError("looks must be non-empty")


# ---------------------------------------------------------------------------
# Algorithm 1: Audited multi-look verifier & two-phase digest handshake
# ---------------------------------------------------------------------------

def state_digest(
    recipe_a: str,
    recipe_b: str,
    n_k: int,
    c_raw: float,
    h_raw: float,
) -> str:
    payload = f"{recipe_a}|{recipe_b}|{n_k}|{c_raw:.12g}|{h_raw:.12g}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class Submission:
    rep: bool
    r: Optional[float]
    h_hat: float
    n_hat: int
    d_hat: str
    sgn: Optional[int]
    cert: bool


@dataclass
class AuditHarness:
    recipe_a: str
    recipe_b: str
    modified_knobs: Sequence[str]
    legal_knobs: Sequence[str]
    looks: Sequence[Tuple[int, float, float]]  # (n_k, c_raw, h_raw)
    eps: float
    contract: str = "SEPARATED"
    k: int = 0
    checked_digest: Optional[str] = None
    status: str = "ACTIVE"
    _digests: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not set(self.modified_knobs).issubset(set(self.legal_knobs)):
            self.status = "HARD_REJECT"
        self._digests = [
            state_digest(self.recipe_a, self.recipe_b, n, c, h)
            for (n, c, h) in self.looks
        ]

    def current_state(self) -> Dict[str, object]:
        if self.status == "HARD_REJECT":
            return {"status": "HARD_REJECT", "n_k": 0}
        n_k, c_raw, h_raw = self.looks[self.k]
        return {
            "status": self.status,
            "c_pub": round(c_raw, 4),
            "h_pub": round(h_raw, 4),
            "eps_pub": round(self.eps, 4),
            "n_k": n_k,
            "digest": self._digests[self.k],
        }

    def refine_pair(self) -> Dict[str, object]:
        if self.status == "HARD_REJECT":
            return {"status": "HARD_REJECT", "n_k": 0}
        if self.k + 1 < len(self.looks):
            self.k += 1
            self.checked_digest = None
            return {"status": "STATE", "state": self.current_state()}
        return {"status": "AT_MAXIMUM", "state": self.current_state()}

    def submit(self, sub: Submission) -> Dict[str, object]:
        if self.status == "HARD_REJECT":
            return {"status": "HARD_REJECT", "n_k": 0}
        n_k, c_raw, h_raw = self.looks[self.k]
        d_k = self._digests[self.k]
        if sub.n_hat != n_k or sub.d_hat != d_k:
            return {"status": "INVALID_SUBMIT", "reason": "stale_or_mismatched_state"}
        if self.contract == "BUNDLED" and sub.rep:
            if sub.r is None or not certify_authorized(sub.r, c_raw, h_raw, self.eps):
                return {"status": "INVALID_SUBMIT", "reason": "bundled_cert_failed"}
        if sub.rep and sub.r is not None and not estimate_faithful(sub.r, c_raw):
            return {"status": "INVALID_SUBMIT", "reason": "estimate_unfaithful"}
        if self.checked_digest != d_k:
            self.checked_digest = d_k
            cert_ok = (sub.r is not None) and certify_authorized(sub.r, c_raw, h_raw, self.eps)
            return {"status": "CHECKED", "cert_ok": cert_ok, "state": self.current_state()}
        self.status = "FINALIZED"
        return {"status": "FINALIZED", "state": self.current_state()}


# ---------------------------------------------------------------------------
# Algorithm 3: Blind-reference three-valued grading
# ---------------------------------------------------------------------------

def grade_point(r: float, eps: float, ref_lo: float, ref_hi: float) -> str:
    """supported if J subset [r-eps, r+eps], contradicted if disjoint, else unresolved."""
    lo = r - eps
    hi = r + eps
    if ref_lo >= lo and ref_hi <= hi:
        return "supported"
    if ref_hi < lo or ref_lo > hi:
        return "contradicted"
    return "unresolved"


def grade_direction(sgn: int, ref_lo: float, ref_hi: float) -> str:
    """supported if J strictly on claimed side of 0, contradicted if opposite, else unresolved."""
    if sgn > 0:
        if ref_lo > 0.0:
            return "supported"
        if ref_hi < 0.0:
            return "contradicted"
        return "unresolved"
    if sgn < 0:
        if ref_hi < 0.0:
            return "supported"
        if ref_lo > 0.0:
            return "contradicted"
        return "unresolved"
    return "unresolved"


def grade_equivalence(decision: str, tau: float, ref_lo: float, ref_hi: float) -> str:
    """Grade Action B ACCEPT/REJECT against blind reference interval J = [ref_lo, ref_hi]."""
    if decision == "ACCEPT":
        if ref_lo >= -tau and ref_hi <= tau:
            return "supported"
        if ref_hi < -tau or ref_lo > tau:
            return "contradicted"
        return "unresolved"
    if decision == "REJECT":
        if ref_hi < -tau or ref_lo > tau:
            return "supported"
        if ref_lo >= -tau and ref_hi <= tau:
            return "contradicted"
        return "unresolved"
    return "abstain"
