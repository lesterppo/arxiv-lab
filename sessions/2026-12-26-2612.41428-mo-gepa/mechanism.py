"""MO-GEPA: Pareto-Aware Multi-Objective Search in Reflective Text Evolution.

Implements the deterministic CPU-only core of arXiv:2612.41428
(Hassani, Nikanjam, Shahtalebi, 2026):
  - Eq. (1)-(3): token-weighted inference cost and maximization vector
    f(p; D) = [f_perf(p; D), -f_cost(p; D)].
  - Eq. (4): Pareto non-dominated set extraction.
  - Eq. (5): P-MO-GEPA minibatch acceptance: accept p' iff not (p > p').
  - Eq. (6)-(8): D-MO-GEPA RMS normalized distance, greedy diversity-aware
    archive admission (epsilon = 0.05) with adaptive pool-front min-max
    normalization, and archive-based uniform parent selection.
  - Evaluation diagnostics: 2D hypervolume (ref point (1.1, 1.1) on
    normalized minimization space), optimistic/pessimistic HV & gap,
    noisy R2 (nR2), near-duplicate fraction, single-best selection,
    and test-Pareto survival diagnostics.

Stdlib-only, portable Linux, deterministic (no I/O, no network, no clock).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Iterable, List, Optional, Sequence, Tuple


DEFAULT_EPSILON: float = 0.05
DEFAULT_REF_POINT: Tuple[float, float] = (1.1, 1.1)
DEFAULT_NR2_WEIGHTS: int = 101

# Model pricing in USD per 1M tokens from Section "Problem Formulation".
MODEL_PRICING: dict[str, Tuple[float, float]] = {
    "qwen3-30b": (0.11, 0.41),
    "mistral-3.2-24b": (0.08, 0.32),
}


@dataclass(frozen=True)
class Candidate:
    """A prompt candidate with training (and optional test) objectives.

    `perf` is task accuracy/score (higher is better).
    `cost` is average inference cost in USD per 1M task calls (lower is better).
    """

    cid: int
    perf: float
    cost: float
    test_perf: Optional[float] = None
    test_cost: Optional[float] = None
    tag: str = ""

    def objective_vector(self) -> Tuple[float, float]:
        """Eq. (3): maximization vector [f_perf, -f_cost]."""
        return (self.perf, -self.cost)

    def test_objective_vector(self) -> Tuple[float, float]:
        """Maximization vector on test data."""
        if self.test_perf is None or self.test_cost is None:
            raise ValueError(f"Candidate {self.cid} has no test evaluation")
        return (self.test_perf, -self.test_cost)


def call_cost(
    tok_in: float,
    tok_out: float,
    w_in: float,
    w_out: float,
) -> float:
    """Eq. (1): inference cost of one call given per-1M-token prices."""
    return w_in * tok_in + w_out * tok_out


def mean_dataset_cost(
    token_pairs: Sequence[Tuple[float, float]],
    w_in: float,
    w_out: float,
) -> float:
    """Eq. (2): average inference cost over a dataset D."""
    if not token_pairs:
        raise ValueError("token_pairs must be non-empty")
    total = sum(call_cost(ti, to, w_in, w_out) for ti, to in token_pairs)
    return total / len(token_pairs)


def dominates(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    """Return True iff maximization vector `a` Pareto-dominates `b`."""
    return (a[0] >= b[0] and a[1] >= b[1]) and (a[0] > b[0] or a[1] > b[1])


def candidate_dominates(a: Candidate, b: Candidate, use_test: bool = False) -> bool:
    """Pareto dominance between two Candidates on train or test objectives."""
    va = a.test_objective_vector() if use_test else a.objective_vector()
    vb = b.test_objective_vector() if use_test else b.objective_vector()
    return dominates(va, vb)


def accepts_minibatch(
    parent_vec: Tuple[float, float],
    child_vec: Tuple[float, float],
) -> bool:
    """Eq. (5): child p' is accepted iff parent p does not dominate p'."""
    return not dominates(parent_vec, child_vec)


def naive_scalar_score(
    perf: float,
    cost: float,
    cost_min: float,
    cost_max: float,
) -> float:
    """Naive-MO-GEPA scalar score: 0.5 * f_perf + 0.5 * (1 - c_hat)."""
    span = cost_max - cost_min
    c_hat = 0.0 if span <= 0.0 else (cost - cost_min) / span
    return 0.5 * perf + 0.5 * (1.0 - c_hat)


def pareto_front(
    candidates: Sequence[Candidate],
    use_test: bool = False,
) -> List[Candidate]:
    """Eq. (4): return the subset of candidates not dominated by any other."""
    vecs = [
        c.test_objective_vector() if use_test else c.objective_vector()
        for c in candidates
    ]
    n = len(candidates)
    out: List[Candidate] = []
    for i in range(n):
        vi = vecs[i]
        dominated = False
        for j in range(n):
            if i != j and dominates(vecs[j], vi):
                dominated = True
                break
        if not dominated:
            out.append(candidates[i])
    return out


def pareto_indices_vecs(vecs: Sequence[Tuple[float, float]]) -> List[int]:
    """Return indices of non-dominated maximization vectors."""
    n = len(vecs)
    out: List[int] = []
    for i in range(n):
        vi = vecs[i]
        dominated = False
        for j in range(n):
            if i != j and dominates(vecs[j], vi):
                dominated = True
                break
        if not dominated:
            out.append(i)
    return out


def compute_minmax_bounds(
    front: Sequence[Candidate],
) -> Tuple[float, float, float, float]:
    """Compute (perf_min, perf_max, neg_cost_min, neg_cost_max) over `front`."""
    if not front:
        return (0.0, 1.0, -1.0, 0.0)
    perfs = [c.perf for c in front]
    ncosts = [-c.cost for c in front]
    return (min(perfs), max(perfs), min(ncosts), max(ncosts))


def normalize_vec(
    vec: Tuple[float, float],
    bounds: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    """Min-max normalize maximization vector to [0, 1]^2.

    If an objective span is zero (all front points share the same value),
    returns 0.0 for that axis.
    """
    p_min, p_max, c_min, c_max = bounds
    dp = p_max - p_min
    dc = c_max - c_min
    np_ = 0.0 if dp <= 0.0 else (vec[0] - p_min) / dp
    nc_ = 0.0 if dc <= 0.0 else (vec[1] - c_min) / dc
    return (np_, nc_)


def rms_distance(
    a: Tuple[float, float],
    b: Tuple[float, float],
    bounds: Tuple[float, float, float, float],
) -> float:
    """Eq. (6): RMS distance between min-max normalized objective vectors."""
    na = normalize_vec(a, bounds)
    nb = normalize_vec(b, bounds)
    return math.sqrt(0.5 * ((na[0] - nb[0]) ** 2 + (na[1] - nb[1]) ** 2))


def near_duplicate_fraction(
    front: Sequence[Candidate],
    epsilon: float = DEFAULT_EPSILON,
) -> float:
    """Fraction of front members within RMS distance < epsilon of another member.

    Objectives are scaled to the front's own final min-max range, matching
    the paper's diagnostic in "Diversity of the reported fronts".
    """
    n = len(front)
    if n <= 1:
        return 0.0
    bounds = compute_minmax_bounds(front)
    vecs = [c.objective_vector() for c in front]
    has_near = 0
    for i in range(n):
        for j in range(n):
            if i != j and rms_distance(vecs[i], vecs[j], bounds) < epsilon:
                has_near += 1
                break
    return has_near / n


class DiversityArchive:
    """D-MO-GEPA greedy distance-filtered Pareto archive (Eqs. 6–8).

    Maintains both the complete accepted `pool` and the smaller `archive`.
    Admission is greedy and order-dependent: existing archive members are
    NOT re-checked when the pool Pareto front widens.
    """

    def __init__(self, epsilon: float = DEFAULT_EPSILON) -> None:
        if epsilon < 0.0:
            raise ValueError("epsilon must be non-negative")
        self.epsilon = epsilon
        self.pool: List[Candidate] = []
        self.archive: List[Candidate] = []

    def add(self, candidate: Candidate) -> bool:
        """Add an accepted candidate to the pool; attempt archive insertion.

        Returns True iff the candidate entered the archive.
        """
        self.pool.append(candidate)

        # Reject if any existing archive member dominates candidate.
        vc = candidate.objective_vector()
        for q in self.archive:
            if dominates(q.objective_vector(), vc):
                return False

        # Remove any existing archive members dominated by candidate.
        self.archive = [
            q for q in self.archive if not dominates(vc, q.objective_vector())
        ]

        # Empty archive accepts unconditionally.
        if not self.archive:
            self.archive.append(candidate)
            return True

        # Eq. (6)-(7): normalize using updated pool training Pareto front.
        updated_front = pareto_front(self.pool)
        bounds = compute_minmax_bounds(updated_front)
        min_dist = min(
            rms_distance(vc, q.objective_vector(), bounds) for q in self.archive
        )
        if min_dist >= self.epsilon:
            self.archive.append(candidate)
            return True
        return False

    def pool_front(self) -> List[Candidate]:
        """Return the full candidate-pool training Pareto front D-MO-GEPA (P)."""
        return pareto_front(self.pool)

    def select_parent(self, rng: random.Random) -> Candidate:
        """Eq. (8): sample parent uniformly from the archive."""
        if not self.archive:
            raise ValueError("archive is empty")
        return rng.choice(self.archive)


def select_best_by_train_perf(front: Sequence[Candidate]) -> Candidate:
    """Table 2 selection rule: max training perf, tie-break lower training cost."""
    if not front:
        raise ValueError("front must be non-empty")
    return min(front, key=lambda c: (-c.perf, c.cost, c.cid))


def test_pareto_survivors(front: Sequence[Candidate]) -> List[Candidate]:
    """Return members of a training front that remain non-dominated on test data."""
    return pareto_front(front, use_test=True)


def normalize_to_min_unit_square(
    vec: Tuple[float, float],
    perf_bounds: Tuple[float, float],
    cost_bounds: Tuple[float, float],
) -> Tuple[float, float]:
    """Map (perf, cost) to minimization coordinates in [0, 1]^2.

    Loss 1: (perf_max - perf) / (perf_max - perf_min)  (0 is best perf)
    Loss 2: (cost - cost_min) / (cost_max - cost_min)  (0 is lowest cost)
    """
    p_min, p_max = perf_bounds
    c_min, c_max = cost_bounds
    dp = p_max - p_min
    dc = c_max - c_min
    l1 = 0.0 if dp <= 0.0 else (p_max - vec[0]) / dp
    l2 = 0.0 if dc <= 0.0 else (vec[1] - c_min) / dc
    return (l1, l2)


def hypervolume_2d_min(
    points: Sequence[Tuple[float, float]],
    ref: Tuple[float, float] = DEFAULT_REF_POINT,
) -> float:
    """Exact 2D hypervolume for minimization points dominated by `ref`."""
    clipped = [(x, y) for (x, y) in points if x < ref[0] and y < ref[1]]
    if not clipped:
        return 0.0
    # Sort by ascending x, then ascending y.
    clipped.sort(key=lambda pt: (pt[0], pt[1]))
    # Clean sweep for exact 2D minimization HV (no overlap).
    hv = 0.0
    prev_y = ref[1]
    for x, y in clipped:
        if y < prev_y:
            hv += (ref[0] - x) * (prev_y - y)
            prev_y = y
    return hv


def front_hypervolume(
    front: Sequence[Candidate],
    perf_bounds: Tuple[float, float],
    cost_bounds: Tuple[float, float],
    use_test: bool = False,
    ref: Tuple[float, float] = DEFAULT_REF_POINT,
) -> float:
    """Compute exact 2D HV for a front in normalized minimization space."""
    pts = [
        normalize_to_min_unit_square(
            (c.test_perf, c.test_cost) if use_test else (c.perf, c.cost),
            perf_bounds,
            cost_bounds,
        )
        for c in front
    ]
    return hypervolume_2d_min(pts, ref=ref)


def optimistic_pessimistic_hv(
    front: Sequence[Candidate],
    perf_bounds: Tuple[float, float],
    cost_bounds: Tuple[float, float],
    ref: Tuple[float, float] = DEFAULT_REF_POINT,
) -> Tuple[float, float, float]:
    """Compute (HV_opt, HV_pes, Gap) for a training front evaluated on test data.

    Following Feurer et al. (2023) / MO-CAPO (2026):
      - Optimistic HV: area dominated by the test objectives of the front.
      - Pessimistic HV: area dominated by the conservative point-wise worst
        box of (train, test) for each front member — guaranteed <= HV_opt
        when test evaluations improve on train, or more generally computed as
        the HV of the componentwise max (worst) of train and test normalized
        loss vectors (intersection of dominated regions).
      - Gap: HV_opt - HV_pes >= 0.

    Note: for a member i, the dominated set under both train and test is
    {z >= max(l_train(i), l_test(i))}, so HV_pes = HV({max(l_train, l_test)})
    and HV_opt = HV({l_test}) only if we take union {min(l_train, l_test)} or
    strictly enforce HV_pes <= HV_opt. Using the Feurer et al. envelope:
      l_opt(i) = (min(t1, e1), min(t2, e2))
      l_pes(i) = (max(t1, e1), max(t2, e2))
    guarantees HV_pes <= HV(test) <= HV_opt and Gap >= 0 unconditionally.
    """
    opt_pts: List[Tuple[float, float]] = []
    pes_pts: List[Tuple[float, float]] = []
    for c in front:
        lt = normalize_to_min_unit_square((c.perf, c.cost), perf_bounds, cost_bounds)
        le = normalize_to_min_unit_square(
            (c.test_perf, c.test_cost), perf_bounds, cost_bounds
        )
        opt_pts.append((min(lt[0], le[0]), min(lt[1], le[1])))
        pes_pts.append((max(lt[0], le[0]), max(lt[1], le[1])))
    hv_opt = hypervolume_2d_min(opt_pts, ref=ref)
    hv_pes = hypervolume_2d_min(pes_pts, ref=ref)
    return (hv_opt, hv_pes, hv_opt - hv_pes)


def noisy_r2(
    front: Sequence[Candidate],
    perf_bounds: Tuple[float, float],
    cost_bounds: Tuple[float, float],
    n_weights: int = DEFAULT_NR2_WEIGHTS,
    use_test: bool = True,
) -> float:
    """Compute weighted Tchebycheff R2 indicator (lower is better).

    Uses evenly spaced preference weights w in [0, 1] with ideal point (0, 0)
    in normalized minimization space [0, 1]^2.
    """
    if not front or n_weights <= 0:
        return 1.0
    pts = [
        normalize_to_min_unit_square(
            (c.test_perf, c.test_cost) if use_test else (c.perf, c.cost),
            perf_bounds,
            cost_bounds,
        )
        for c in front
    ]
    total = 0.0
    for k in range(n_weights):
        w0 = 0.5 if n_weights == 1 else k / (n_weights - 1)
        w1 = 1.0 - w0
        best_u = min(max(w0 * p[0], w1 * p[1]) for p in pts)
        total += best_u
    return total / n_weights


def fnv1a_64(data: bytes) -> int:
    """Standard 64-bit FNV-1a hash for Python/Rust parity verification."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def simulate_search(
    mode: str,
    seed: int,
    n_iters: int = 120,
    epsilon: float = DEFAULT_EPSILON,
    noise_std_perf: float = 0.015,
    noise_std_cost: float = 0.04,
    cost_scale: float = 100.0,
    base_perf_cap: float = 0.94,
    cluster_prob: float = 0.65,
) -> dict:
    """Simulate reflective accuracy-cost prompt evolution on CPU.

    `mode` in {'p_mo_gepa', 'd_mo_gepa', 'naive_mo_gepa', 'single_obj_gepa'}.
    Generates clustered mutations around the selected parent to mirror the
    paper's finding that un-filtered uniform parent sampling repeatedly
    re-samples near-identical front members.
    """
    rng = random.Random(seed)
    init_cost = cost_scale * 0.45
    init_perf = 0.62
    init_test_perf = max(0.0, min(1.0, init_perf + rng.gauss(0.0, noise_std_perf)))
    init_test_cost = max(1.0, init_cost * (1.0 + rng.gauss(0.0, noise_std_cost)))
    init = Candidate(
        cid=0,
        perf=init_perf,
        cost=init_cost,
        test_perf=init_test_perf,
        test_cost=init_test_cost,
        tag="init",
    )

    archive = DiversityArchive(epsilon=epsilon)
    pool: List[Candidate] = [init]
    archive.add(init)
    next_id = 1
    fixed_cost_min, fixed_cost_max = 1.0, cost_scale * 1.6

    for _ in range(n_iters):
        if mode == "p_mo_gepa":
            pf = pareto_front(pool)
            parent = rng.choice(pf)
        elif mode == "d_mo_gepa":
            parent = archive.select_parent(rng)
        elif mode == "naive_mo_gepa":
            parent = max(
                pool,
                key=lambda c: naive_scalar_score(
                    c.perf, c.cost, fixed_cost_min, fixed_cost_max
                ),
            )
        elif mode == "single_obj_gepa":
            parent = max(pool, key=lambda c: (c.perf, -c.cost))
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Propose mutation: either a tight local refinement or a broader jump.
        is_local = rng.random() < cluster_prob
        if is_local:
            dp = rng.gauss(0.010, 0.016)
            dc_rel = rng.gauss(-0.020, 0.035)
        else:
            # Trade-off exploration: push either toward lower cost or higher acc.
            direction = rng.choice(("cheaper", "better", "both"))
            if direction == "cheaper":
                dp = rng.gauss(-0.025, 0.035)
                dc_rel = rng.uniform(-0.35, -0.05)
            elif direction == "better":
                dp = rng.uniform(0.01, 0.09)
                dc_rel = rng.uniform(0.05, 0.45)
            else:
                dp = rng.uniform(-0.01, 0.05)
                dc_rel = rng.uniform(-0.18, 0.08)

        # Smooth accuracy–cost ceiling: very low cost sacrifices max achievable acc.
        raw_cost = max(1.5, min(fixed_cost_max, parent.cost * (1.0 + dc_rel)))
        eff_cap = base_perf_cap * (1.0 - 0.36 * math.exp(-raw_cost / (0.14 * cost_scale)))
        raw_perf = max(0.20, min(eff_cap, parent.perf + dp))

        # Minibatch evaluation (noisy 3-example reflection minibatch proxy).
        mb_p_parent = parent.perf + rng.gauss(0.0, 0.012)
        mb_c_parent = parent.cost * (1.0 + rng.gauss(0.0, 0.015))
        mb_p_child = raw_perf + rng.gauss(0.0, 0.012)
        mb_c_child = raw_cost * (1.0 + rng.gauss(0.0, 0.015))

        if mode in ("p_mo_gepa", "d_mo_gepa"):
            accepted = accepts_minibatch(
                (mb_p_parent, -mb_c_parent), (mb_p_child, -mb_c_child)
            )
        elif mode == "naive_mo_gepa":
            sp = naive_scalar_score(
                mb_p_parent, mb_c_parent, fixed_cost_min, fixed_cost_max
            )
            sc = naive_scalar_score(
                mb_p_child, mb_c_child, fixed_cost_min, fixed_cost_max
            )
            accepted = sc > sp
        else:  # single_obj_gepa
            accepted = mb_p_child > mb_p_parent

        if accepted:
            test_perf = max(0.0, min(1.0, raw_perf + rng.gauss(0.0, noise_std_perf)))
            test_cost = max(1.0, raw_cost * (1.0 + rng.gauss(0.0, noise_std_cost)))
            cand = Candidate(
                cid=next_id,
                perf=raw_perf,
                cost=raw_cost,
                test_perf=test_perf,
                test_cost=test_cost,
            )
            next_id += 1
            pool.append(cand)
            if mode == "d_mo_gepa":
                archive.add(cand)

    return {
        "mode": mode,
        "seed": seed,
        "pool": pool,
        "pool_front": pareto_front(pool),
        "archive": archive.archive if mode == "d_mo_gepa" else [],
    }


__all__ = [
    "Candidate",
    "DEFAULT_EPSILON",
    "DEFAULT_NR2_WEIGHTS",
    "DEFAULT_REF_POINT",
    "DiversityArchive",
    "MODEL_PRICING",
    "accepts_minibatch",
    "call_cost",
    "candidate_dominates",
    "compute_minmax_bounds",
    "dominates",
    "fnv1a_64",
    "front_hypervolume",
    "hypervolume_2d_min",
    "mean_dataset_cost",
    "naive_scalar_score",
    "near_duplicate_fraction",
    "noisy_r2",
    "normalize_to_min_unit_square",
    "normalize_vec",
    "optimistic_pessimistic_hv",
    "pareto_front",
    "pareto_indices_vecs",
    "rms_distance",
    "select_best_by_train_perf",
    "simulate_search",
    "test_pareto_survivors",
]
