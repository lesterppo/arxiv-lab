"""Verification-loop dynamics, composition guarantees, and placement rules.

Implements core deterministic mechanisms from:
  arXiv:2612.35337 — "Verification Loops in Agentic Workflows: When They Help,
  When They Hurt, and Where to Place Them" (Nhan Pham, Harikrishna Sivvala,
  Manisha Verma, Biswa Sengupta, 2026).

One-line claim: Under binary correctness and stated dependence assumptions,
isolated local non-harm checks suffice for joint baseline-relative accuracy
preservation in chains with nonnegative downstream slopes and no-oscillation
loops (while general DAGs require per-parent-configuration non-harm), and
accept-stop vs fixed-round dynamics diverge because accepted answers leave
the active population.

Pure Python stdlib only; deterministic, no network, no LLM in the loop.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


MASK64 = (1 << 64) - 1


class SplitMix64:
    """Deterministic 64-bit PRNG matching the Rust port bit-for-bit."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def uniform(self) -> float:
        """Uniform float in [0, 1) using top 53 bits."""
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def uniform_range(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.uniform()

    def rand_int(self, lo: int, hi_exclusive: int) -> int:
        span = hi_exclusive - lo
        if span <= 0:
            raise ValueError("hi_exclusive must be > lo")
        return lo + (self.next_u64() % span)


@dataclass(frozen=True)
class LoopParams:
    """Parameters of one round of a gated verification loop.

    Candidate-gating convention:
      p = P(C_hat=1 | C=0),  q = P(C_hat=0 | C=1)
      a = P(V=1 | C=0, C_hat=1),  b = P(V=1 | C=1, C_hat=0)

    Verify-then-regenerate convention (for stopping at first acceptance):
      a = P(V=0 | C=0),  b = P(V=0 | C=1)
      p = P(C_hat=1 | C=0, V=0),  q = P(C_hat=0 | C=1, V=0)
    """

    p: float
    q: float
    a: float
    b: float

    def __post_init__(self) -> None:
        for name, val in (("p", self.p), ("q", self.q), ("a", self.a), ("b", self.b)):
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name}={val} must be in [0, 1]")

    @property
    def pa(self) -> float:
        return self.p * self.a

    @property
    def qb(self) -> float:
        return self.q * self.b

    @property
    def lam(self) -> float:
        """Round contraction factor lambda = 1 - pa - qb."""
        return 1.0 - self.pa - self.qb

    @property
    def is_identity(self) -> bool:
        return (self.pa + self.qb) == 0.0

    @property
    def is_no_oscillation(self) -> bool:
        """Assumption A3: pa + qb <= 1 (so lambda in [0, 1])."""
        return (self.pa + self.qb) <= 1.0

    @property
    def x_star(self) -> Optional[float]:
        """Fixed-point accuracy pa / (pa + qb), or None if pa + qb == 0."""
        denom = self.pa + self.qb
        if denom == 0.0:
            return None
        return self.pa / denom


def fixed_round_step(x: float, lp: LoopParams) -> float:
    """One round of fixed-round loop dynamics: x_{k+1} = lambda * x_k + pa."""
    return lp.lam * x + lp.pa


def fixed_round_accuracy(x0: float, lp: LoopParams, k: int) -> float:
    """Theorem 1: closed-form accuracy after k fixed rounds."""
    if k < 0:
        raise ValueError("k must be >= 0")
    if k == 0 or lp.is_identity:
        return x0
    xs = lp.x_star
    assert xs is not None
    return xs + (x0 - xs) * (lp.lam ** k)


def fixed_round_kernel(lp: LoopParams, k: int) -> Tuple[float, float]:
    """Remark 3: effective binary kernel (h^L(0), h^L(1)) for k fixed rounds."""
    return fixed_round_accuracy(0.0, lp, k), fixed_round_accuracy(1.0, lp, k)


def fixed_round_optimal_k(x0: float, lp: LoopParams, cost_per_round: float) -> int:
    """Proposition 1: integer K* maximizing x_K - c*K under A2, x0 < x*, 0 < lambda < 1."""
    if cost_per_round <= 0.0:
        raise ValueError("cost_per_round must be > 0")
    if lp.is_identity:
        return 0
    xs = lp.x_star
    assert xs is not None
    if x0 >= xs:
        return 0
    lam = lp.lam
    if lam <= 0.0 or lam >= 1.0:
        # Handle boundary lambda=0 cleanly: single round achieves x*
        if lam == 0.0:
            return 1 if (xs - x0) > cost_per_round else 0
        return 0
    gap = (xs - x0) * (1.0 - lam)
    if gap <= cost_per_round:
        return 0
    r = cost_per_round / gap
    # ceil(ln(r) / ln(lam))
    k_val = math.ceil(math.log(r) / math.log(lam))
    return max(0, int(k_val))


def accept_stop_step_state(u: float, w: float, acc: float, lp: LoopParams) -> Tuple[float, float, float]:
    """One round of verify-then-regenerate stopping at first acceptance.

    Tracks active correct mass (u), active wrong mass (w), and accepted correct mass (acc).
    """
    # Accepted this round leave active pool permanently.
    acc_next = acc + (1.0 - lp.b) * u
    # Rejected correct answers are regenerated: stay correct with (1-q), flip wrong with q.
    rej_c = lp.b * u
    # Rejected wrong answers are regenerated: flip correct with p, stay wrong with (1-p).
    rej_w = lp.a * w
    u_next = (1.0 - lp.q) * rej_c + lp.p * rej_w
    w_next = lp.q * rej_c + (1.0 - lp.p) * rej_w
    return u_next, w_next, acc_next


def accept_stop_accuracy(x0: float, lp: LoopParams, k: int) -> float:
    """Proposition 2: exact returned accuracy after at most k rounds with stop-at-acceptance.

    After k rounds, any still-active answers are returned as-is, so total
    returned accuracy is acc_k + u_k.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    u = x0
    w = 1.0 - x0
    acc = 0.0
    for _ in range(k):
        u, w, acc = accept_stop_step_state(u, w, acc, lp)
    return acc + u


def accept_stop_limit(x0: float, lp: LoopParams) -> Optional[float]:
    """Proposition 2(b): limiting accuracy A_infty = (1-b)[x0(1-a) + pa] / D."""
    d = (1.0 - lp.b) * (1.0 - lp.a + lp.pa) + lp.qb * (1.0 - lp.a)
    if d == 0.0:
        return None
    return (1.0 - lp.b) * (x0 * (1.0 - lp.a) + lp.pa) / d


def accept_stop_break_even_holds(x0: float, lp: LoopParams) -> bool:
    """Proposition 2(d): A_infty >= x0 iff x0*qb*(1-a) <= (1-x0)*pa*(1-b)."""
    lhs = x0 * lp.qb * (1.0 - lp.a)
    rhs = (1.0 - x0) * lp.pa * (1.0 - lp.b)
    return lhs <= rhs + 1e-15


@dataclass(frozen=True)
class ChainNode:
    """Single-parent node kernel h(0) = P(C=1|C_pa=0), h(1) = P(C=1|C_pa=1)."""

    h0: float
    h1: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.h0 <= 1.0) or not (0.0 <= self.h1 <= 1.0):
            raise ValueError("kernel entries must be in [0, 1]")

    @property
    def slope(self) -> float:
        return self.h1 - self.h0

    def apply(self, x: float) -> float:
        return self.h0 + self.slope * x


def chain_plain_accuracies(x1: float, nodes: Sequence[ChainNode]) -> List[float]:
    """Baseline (no-loop) marginal accuracy at every node 1..n.

    `nodes` contains nodes 2..n (length n-1), so returned list has length n.
    """
    accs = [x1]
    x = x1
    for node in nodes:
        x = node.apply(x)
        accs.append(x)
    return accs


def eval_chain(
    x1: float,
    nodes: Sequence[ChainNode],
    loops: Dict[int, Tuple[LoopParams, int]],
) -> float:
    """Theorem 2(a): final accuracy of chain 1..n with fixed-round loops.

    Node indices are 0-based: node 0 is step 1 (accuracy x1), node j >= 1 is
    `nodes[j - 1]`. `loops` maps node index -> (LoopParams, k_rounds).
    """
    x = x1
    if 0 in loops:
        lp, k = loops[0]
        x = fixed_round_accuracy(x, lp, k)
    for j, node in enumerate(nodes, start=1):
        x = node.apply(x)
        if j in loops:
            lp, k = loops[j]
            x = fixed_round_accuracy(x, lp, k)
    return x


def chain_importance(
    nodes: Sequence[ChainNode],
    loops: Dict[int, Tuple[LoopParams, int]],
    node_idx: int,
) -> float:
    """Proposition 5: downstream importance I_v = prod_{m>v} s_m * prod_{m>v, m in S} lam_m^{k_m}."""
    n = len(nodes) + 1
    if not (0 <= node_idx < n):
        raise ValueError(f"node_idx={node_idx} out of range [0, {n - 1}]")
    imp = 1.0
    for m in range(node_idx + 1, n):
        imp *= nodes[m - 1].slope
        if m in loops:
            lp, k = loops[m]
            imp *= lp.lam ** k
    return imp


def best_single_loop(
    x1: float,
    nodes: Sequence[ChainNode],
    loop_candidates: Dict[int, Tuple[LoopParams, int]],
) -> Tuple[int, float]:
    """Corollary 4: node maximizing (prod_{m>v} s_m) * (L_v(x_v^0) - x_v^0)."""
    plain = chain_plain_accuracies(x1, nodes)
    base_final = plain[-1]
    best_v = -1
    best_gain = -math.inf
    for v in sorted(loop_candidates.keys()):
        lp, k = loop_candidates[v]
        local_gain = fixed_round_accuracy(plain[v], lp, k) - plain[v]
        downstream = 1.0
        for m in range(v + 1, len(plain)):
            downstream *= nodes[m - 1].slope
        total_gain = downstream * local_gain
        if total_gain > best_gain:
            best_gain = total_gain
            best_v = v
    return best_v, base_final + best_gain


def greedy_allocate_rounds(
    x1: float,
    nodes: Sequence[ChainNode],
    available_loops: Dict[int, LoopParams],
    budget: int,
) -> Tuple[Dict[int, int], float]:
    """Corollary 5: unit-cost greedy allocation of B rounds on a chain.

    Returns (round_counts_by_node, final_accuracy).
    """
    counts = {v: 0 for v in sorted(available_loops.keys())}
    def eval_counts(c: Dict[int, int]) -> float:
        lmap = {v: (available_loops[v], k) for v, k in c.items() if k > 0}
        return eval_chain(x1, nodes, lmap)

    cur_acc = eval_counts(counts)
    for _ in range(budget):
        best_v: Optional[int] = None
        best_acc = cur_acc
        for v in sorted(counts.keys()):
            counts[v] += 1
            cand_acc = eval_counts(counts)
            counts[v] -= 1
            if cand_acc > best_acc + 0.0:
                best_acc = cand_acc
                best_v = v
        if best_v is None:
            break
        counts[best_v] += 1
        cur_acc = best_acc
    return counts, cur_acc


@dataclass(frozen=True)
class DagNode:
    """DAG node with parents in topological order and binary correctness kernel.

    `kernel` is indexed by bitmask of parent correctness: bit i corresponds to
    `parents[i]`. Length must be `1 << len(parents)`.
    """

    parents: Tuple[int, ...]
    kernel: Tuple[float, ...]

    def __post_init__(self) -> None:
        expected = 1 << len(self.parents)
        if len(self.kernel) != expected:
            raise ValueError(f"kernel length {len(self.kernel)} != {expected}")
        for val in self.kernel:
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"kernel entry {val} must be in [0, 1]")

    def is_monotone(self) -> bool:
        """Assumption A4: kernel is nondecreasing in every parent coordinate."""
        num_p = len(self.parents)
        for mask in range(len(self.kernel)):
            for i in range(num_p):
                if (mask & (1 << i)) == 0:
                    up = mask | (1 << i)
                    if self.kernel[up] + 1e-15 < self.kernel[mask]:
                        return False
        return True


def _apply_dag_loops(
    nodes: Sequence[DagNode],
    loops: Dict[int, Tuple[LoopParams, int]],
) -> List[DagNode]:
    eff: List[DagNode] = []
    for v, node in enumerate(nodes):
        if v in loops:
            lp, k = loops[v]
            k_new = tuple(fixed_round_accuracy(h, lp, k) for h in node.kernel)
            eff.append(DagNode(parents=node.parents, kernel=k_new))
        else:
            eff.append(node)
    return eff


def eval_dag_exact(
    nodes: Sequence[DagNode],
    loops: Optional[Dict[int, Tuple[LoopParams, int]]] = None,
    reward_fn: Optional[Callable[[int], float]] = None,
) -> Tuple[float, List[float]]:
    """Exact Bayesian-network expectation over all 2^n binary assignments.

    Returns (expected_reward, node_marginals). Default reward is C_{n-1}.
    """
    n = len(nodes)
    if n > 12:
        raise ValueError("eval_dag_exact bounded to n <= 12")
    eff = _apply_dag_loops(nodes, loops or {})
    if reward_fn is None:
        out_bit = 1 << (n - 1)
        def default_reward(mask: int) -> float:
            return 1.0 if (mask & out_bit) else 0.0
        reward = default_reward
    else:
        reward = reward_fn

    marginals = [0.0] * n
    exp_reward = 0.0
    for assign in range(1 << n):
        prob = 1.0
        for v, node in enumerate(eff):
            pmask = 0
            for i, p in enumerate(node.parents):
                if assign & (1 << p):
                    pmask |= (1 << i)
            p1 = node.kernel[pmask]
            prob *= p1 if (assign & (1 << v)) else (1.0 - p1)
            if prob == 0.0:
                break
        if prob > 0.0:
            exp_reward += prob * reward(assign)
            for v in range(n):
                if assign & (1 << v):
                    marginals[v] += prob
    return exp_reward, marginals


def check_dag_conditional_non_harm(
    nodes: Sequence[DagNode],
    loops: Dict[int, Tuple[LoopParams, int]],
) -> bool:
    """Theorem 3 condition: for every looped node v and parent config c, h_v(c) <= x_v*."""
    for v, (lp, _k) in loops.items():
        if lp.is_identity:
            continue
        if not lp.is_no_oscillation:
            return False
        xs = lp.x_star
        assert xs is not None
        for h in nodes[v].kernel:
            if h > xs + 1e-15:
                return False
    return True


def _weighted_mean(w: Sequence[float], x: Sequence[float]) -> float:
    return sum(wi * xi for wi, xi in zip(w, x))


def _weighted_cov(w: Sequence[float], x: Sequence[float], y: Sequence[float]) -> float:
    mx = _weighted_mean(w, x)
    my = _weighted_mean(w, y)
    return sum(wi * (xi - mx) * (yi - my) for wi, xi, yi in zip(w, x, y))


def pooled_prediction_audit(
    weights: Sequence[float],
    z: Sequence[float],
    c: Sequence[float],
    importance: Sequence[float],
    delta: Sequence[float],
) -> Dict[str, float]:
    """Theorem 5: compare true mixture gain, pooled-product, and observational pooled slope.

    Args:
      weights: type probabilities summing to 1.
      z: P(C_v=1 | type=j), baseline accuracy at node v.
      c: P(C_n=1 | C_v=0, type=j), baseline final accuracy when node v is wrong.
      importance: I_j = P(C_n=1 | C_v=1, type=j) - c_j, true downstream slope for type j.
      delta: local loop gain at node v for type j.
    """
    z_bar = _weighted_mean(weights, z)
    i_bar = _weighted_mean(weights, importance)
    d_bar = _weighted_mean(weights, delta)
    cov_i_d = _weighted_cov(weights, importance, delta)
    cov_z_i = _weighted_cov(weights, z, importance)
    cov_z_c = _weighted_cov(weights, z, c)
    true_gain = i_bar * d_bar + cov_i_d
    pooled_product = i_bar * d_bar
    i_hat = i_bar + (cov_z_i / z_bar) + (cov_z_c / (z_bar * (1.0 - z_bar)))
    obs_pooled_pred = i_hat * d_bar
    return {
        "z_bar": z_bar,
        "i_bar": i_bar,
        "delta_bar": d_bar,
        "cov_i_delta": cov_i_d,
        "cov_z_i": cov_z_i,
        "cov_z_c": cov_z_c,
        "true_gain": true_gain,
        "pooled_product": pooled_product,
        "i_hat": i_hat,
        "obs_pooled_pred": obs_pooled_pred,
    }


def make_loop_from_target(x_star: float, lam: float) -> LoopParams:
    """Construct LoopParams realizing fixed point x_star and contraction lam in [0, 1)."""
    s = 1.0 - lam
    pa = x_star * s
    qb = (1.0 - x_star) * s
    return LoopParams(p=pa, q=qb, a=1.0, b=1.0)


def make_example_1() -> Tuple[float, List[ChainNode], Dict[int, Tuple[LoopParams, int]]]:
    """Paper Example 1: local improvement reversed by negative downstream slope."""
    x1 = 0.7
    nodes = [ChainNode(h0=0.8, h1=0.6)]  # slope = -0.2
    loops = {0: (make_loop_from_target(0.95, 0.7), 3)}
    return x1, nodes, loops


def make_example_2() -> Tuple[float, List[ChainNode], Dict[int, Tuple[LoopParams, int]]]:
    """Paper Example 2: two individually helpful loops where both < first alone."""
    x1 = 0.7
    nodes = [ChainNode(h0=0.1, h1=0.95)]  # slope = 0.85
    loops = {
        0: (make_loop_from_target(0.95, 0.7), 3),
        1: (make_loop_from_target(0.80, 0.7), 3),
    }
    return x1, nodes, loops


def make_example_3() -> Tuple[List[DagNode], Dict[int, Tuple[LoopParams, int]]]:
    """Paper Example 3: diamond 1 -> {2, 3} -> 4 where marginal check fails."""
    nodes = [
        DagNode(parents=(), kernel=(0.3,)),                # node 0 (paper node 1)
        DagNode(parents=(0,), kernel=(0.0, 0.7)),          # node 1 (paper node 2)
        DagNode(parents=(0,), kernel=(0.0, 0.9)),          # node 2 (paper node 3)
        DagNode(parents=(1, 2), kernel=(0.0, 0.0, 0.0, 0.9)),  # node 3 (paper node 4)
    ]
    lam = 0.5 ** (1.0 / 1.0)
    loops = {1: (make_loop_from_target(0.3, lam), 1)}
    return nodes, loops
