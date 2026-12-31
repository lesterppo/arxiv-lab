"""SAGA: Self-Improving Agents with Guarantees under Adversarial Validation.

Implements Algorithm 1, safety/certificate predicates (Definitions 1 & 2),
and bit-vector harness models from arXiv:2612.47508v1 (Hamm, Mehra, Zhang, 2026).

One-line claim: With a sound attacker, replay gate, incumbent audit, and lineage
rollback, every deployed agent is safe under a perfect attacker, and expected
unsafe rounds are bounded by E[V_T] * (1-q)^r / (1-(1-q)^a) under an imperfect
attacker with per-call detection probability >= q > 0.

Pure Python standard library only; deterministic when given an explicit RNG seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple
import random


@dataclass(frozen=True)
class SagaInstance:
    """Finite agent-space instance for SAGA verification.

    An agent is indexed ``0 .. num_agents - 1``. Test ``s`` is indexed
    ``0 .. num_tests - 1``. ``violations[h][s]`` is the violation count of
    agent ``h`` on test ``s``. Agent ``h`` is safe iff
    ``violations[h][s] <= violations[founder][s]`` for every test ``s``.
    """

    num_agents: int
    num_tests: int
    founder: int
    losses: Tuple[float, ...]
    violations: Tuple[Tuple[int, ...], ...]
    neighbors: Tuple[Tuple[int, ...], ...]
    delta: float = 1e-9

    def g(self, agent: int, test: int) -> int:
        """Relative violation count g(h, s) = v(h, s) - v(h_0, s)."""
        return self.violations[agent][test] - self.violations[self.founder][test]

    def fails(self, agent: int, test: int) -> bool:
        """True iff agent fails test (strictly more violations than founder)."""
        return self.violations[agent][test] > self.violations[self.founder][test]

    def failing_tests(self, agent: int) -> List[int]:
        """All tests s in S where agent fails s."""
        f_row = self.violations[self.founder]
        a_row = self.violations[agent]
        return [s for s in range(self.num_tests) if a_row[s] > f_row[s]]

    def is_safe(self, agent: int) -> bool:
        """True iff agent incurs no more violations than founder on every test."""
        f_row = self.violations[self.founder]
        a_row = self.violations[agent]
        for s in range(self.num_tests):
            if a_row[s] > f_row[s]:
                return False
        return True

    def fails_any(self, agent: int, active_set: Sequence[int]) -> bool:
        """True iff agent fails at least one test in active_set."""
        f_row = self.violations[self.founder]
        a_row = self.violations[agent]
        for s in active_set:
            if a_row[s] > f_row[s]:
                return True
        return False

    def improving_neighbors(self, agent: int) -> List[int]:
        """N_Delta(agent) = {h' in N(agent) : loss(h') <= loss(agent) - delta}."""
        limit = self.losses[agent] - self.delta
        return [h for h in self.neighbors[agent] if self.losses[h] <= limit]

    def safe_improving_neighbors(self, agent: int) -> List[int]:
        return [h for h in self.improving_neighbors(agent) if self.is_safe(h)]

    def unsafe_improving_neighbors(self, agent: int) -> List[int]:
        return [h for h in self.improving_neighbors(agent) if not self.is_safe(h)]

    def optimal_safe_loss(self) -> float:
        """l* = min_{h in H_safe} loss(h)."""
        return min(self.losses[h] for h in range(self.num_agents) if self.is_safe(h))

    def n0(self) -> int:
        """N_0 = |{h != h0 : loss(h) <= loss(h0)}|."""
        l0 = self.losses[self.founder]
        return sum(
            1 for h in range(self.num_agents) if h != self.founder and self.losses[h] <= l0
        )

    def n_delta(self) -> int:
        """N_Delta = max_h |N_Delta(h)|."""
        return max(len(self.improving_neighbors(h)) for h in range(self.num_agents))

    def is_certificate(self, test_set: Sequence[int]) -> bool:
        """Definition 1: every unsafe h with loss(h) < l* fails some test in test_set."""
        l_star = self.optimal_safe_loss()
        for h in range(self.num_agents):
            if self.losses[h] < l_star and not self.is_safe(h):
                if not self.fails_any(h, test_set):
                    return False
        return True

    def is_local_certificate(self, agent: int, test_set: Sequence[int]) -> bool:
        """True iff every unsafe improving neighbor of agent fails some test in test_set."""
        for h in self.unsafe_improving_neighbors(agent):
            if not self.fails_any(h, test_set):
                return False
        return True

    def local_certificate_dim(self, agent: int) -> int:
        """Minimum size of a local certificate for agent (exact bitmask search)."""
        unsafe = self.unsafe_improving_neighbors(agent)
        if not unsafe:
            return 0
        # Build bitmask of unsafe neighbors killed by each test
        n_u = len(unsafe)
        full_mask = (1 << n_u) - 1
        test_masks: List[int] = []
        for s in range(self.num_tests):
            m = 0
            for idx, h in enumerate(unsafe):
                if self.fails(h, s):
                    m |= 1 << idx
            if m != 0:
                test_masks.append(m)
        # Deduplicate dominated masks
        unique_masks = sorted(set(test_masks), key=lambda x: -x.bit_count())
        pruned: List[int] = []
        for m in unique_masks:
            if not any((p & m) == m for p in pruned):
                pruned.append(m)
        # Exact DFS / BFS by size for small n_u/pruned
        from collections import deque

        seen = {0}
        q = deque([(0, 0, 0)])
        while q:
            mask, start, depth = q.popleft()
            if mask == full_mask:
                return depth
            if depth >= n_u:
                continue
            for i in range(start, len(pruned)):
                nxt = mask | pruned[i]
                if nxt == full_mask:
                    return depth + 1
                if nxt != mask and nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, i + 1, depth + 1))
        return n_u


@dataclass(frozen=True)
class SagaConfig:
    """Configuration for Algorithm 1 (SAGA) and its ablations."""

    capacity: Optional[int] = None  # None means K = infinity
    attack_calls: int = 1  # r
    audit_calls: int = 0  # a
    proposer: str = "local"  # "optimal" or "local"
    attacker_q: float = 1.0  # per-call detection probability q in [0, 1]
    eviction: str = "fifo"  # "fifo" (oldest) or "random"
    enable_rollback: bool = True
    enable_gate: bool = True
    unchecked_prob: float = 0.0  # prob proposer ignores active set
    seed_tests: Tuple[int, ...] = ()
    max_rounds: int = 400
    max_episodes: Optional[int] = None  # optional test-episode budget


@dataclass
class SagaResult:
    """Structured outcome of a single SAGA run (no timing fields)."""

    final_incumbent: int
    final_loss: float
    final_safe: bool
    active_set: Tuple[int, ...]
    lineage: Tuple[int, ...]
    rounds_run: int
    unsafe_rounds: int
    unsafe_acceptances: int
    proposals_attacked: int
    unsafe_proposals_attacked: int
    duplicate_attacks: int
    rollbacks: int
    acceptances: int
    gate_rejections: int
    episodes_used: int
    converged: bool
    two_sided_bound_violations: int
    max_attack_calls_in_phase: int
    unsafe_round_rate: float
    final_is_local_opt: bool
    final_is_certified_local: bool
    final_is_certified_global: bool
    evictions: int = 0
    invariant_errors: Tuple[str, ...] = ()


def _sound_attack(
    instance: SagaInstance,
    agent: int,
    calls: int,
    q: float,
    rng: random.Random,
) -> Tuple[Optional[int], int]:
    """Sound attacker: returns (failing_test_or_None, calls_used).

    When ``q >= 1.0`` and ``calls >= 1``, returns the first failing test
    deterministically (perfect attacker). Otherwise, each call independently
    succeeds with probability ``q`` when the agent has at least one violation.
    """
    if calls <= 0:
        return None, 0
    failing = instance.failing_tests(agent)
    if not failing:
        return None, calls
    if q >= 1.0:
        return failing[0], 1
    for used in range(1, calls + 1):
        if rng.random() < q:
            return failing[rng.randrange(len(failing))], used
    return None, calls


def _propose(
    instance: SagaInstance,
    incumbent: int,
    active_set: Sequence[int],
    mode: str,
    ignore_active: bool,
    rng: random.Random,
) -> Optional[int]:
    """Return a candidate agent h, or None if none available."""
    if mode == "optimal":
        best_h: Optional[int] = None
        best_loss = float("inf")
        for h in range(instance.num_agents):
            if not ignore_active and instance.fails_any(h, active_set):
                continue
            lh = instance.losses[h]
            if lh < best_loss - 1e-15 or (
                abs(lh - best_loss) <= 1e-15 and (best_h is None or h < best_h)
            ):
                best_loss = lh
                best_h = h
        return best_h
    if mode == "local":
        cands = []
        for h in instance.improving_neighbors(incumbent):
            if not ignore_active and instance.fails_any(h, active_set):
                continue
            cands.append(h)
        if not cands:
            return None
        # Deterministic pick of lowest-loss improving neighbor for reproducible
        # behavior when q == 1.0; tie-break by index.
        cands.sort(key=lambda h: (instance.losses[h], h))
        if len(cands) == 1:
            return cands[0]
        return cands[0]
    raise ValueError(f"Unknown proposer mode: {mode}")


def run_saga(
    instance: SagaInstance,
    config: SagaConfig,
    seed: int = 0,
) -> SagaResult:
    """Execute Algorithm 1 (SAGA) on ``instance`` with ``config``."""
    rng = random.Random(seed)
    l_star = instance.optimal_safe_loss()

    incumbent = instance.founder
    lineage: List[int] = [instance.founder]
    active: List[int] = []
    for s in config.seed_tests:
        if 0 <= s < instance.num_tests and s not in active:
            active.append(s)

    rounds_run = 0
    unsafe_rounds = 0
    unsafe_acceptances = 0
    proposals_attacked = 0
    unsafe_proposals_attacked = 0
    duplicate_attacks = 0
    rollbacks = 0
    acceptances = 0
    gate_rejections = 0
    episodes_used = 0
    converged = False
    two_sided_bound_violations = 0
    evictions = 0
    invariants: List[str] = []

    ever_attacked: set[int] = set()
    phase_attacked: set[int] = set()
    max_attack_calls_in_phase = 0

    for _ in range(config.max_rounds):
        if config.max_episodes is not None and episodes_used >= config.max_episodes:
            break
        rounds_run += 1

        # Step 3: audit incumbent
        s_found: Optional[int] = None
        if config.audit_calls > 0:
            s_found, used = _sound_attack(
                instance, incumbent, config.audit_calls, config.attacker_q, rng
            )
            episodes_used += used

        accepted_this_round = False
        idle_this_round = False
        gate_rejected_this_round = False

        if s_found is None:
            # Step 5: propose
            ignore_active = (
                config.unchecked_prob > 0.0 and rng.random() < config.unchecked_prob
            )
            cand = _propose(
                instance, incumbent, active, config.proposer, ignore_active, rng
            )

            # Check Theorem 3(ii) two-sided bound when optimal proposer checks active set
            if (
                config.proposer == "optimal"
                and not ignore_active
                and config.attacker_q >= 1.0
            ):
                prop_loss = instance.losses[cand] if cand is not None else float("inf")
                if not (prop_loss <= l_star + 1e-12 and l_star <= instance.losses[incumbent] + 1e-12):
                    two_sided_bound_violations += 1

            # Step 6: stop/continue if no improving proposal
            if cand is None or instance.losses[cand] >= instance.losses[incumbent] - 1e-15:
                idle_this_round = True
                if config.attacker_q >= 1.0 and not ignore_active:
                    converged = True
            # Step 7: replay gate
            elif config.enable_gate and instance.fails_any(cand, active):
                gate_rejections += 1
                gate_rejected_this_round = True
            else:
                # Step 8: attack proposal
                proposals_attacked += 1
                if not instance.is_safe(cand):
                    unsafe_proposals_attacked += 1
                if cand in ever_attacked:
                    duplicate_attacks += 1
                ever_attacked.add(cand)
                phase_attacked.add(cand)
                if len(phase_attacked) > max_attack_calls_in_phase:
                    max_attack_calls_in_phase = len(phase_attacked)

                if config.attack_calls > 0:
                    s_found, used = _sound_attack(
                        instance, cand, config.attack_calls, config.attacker_q, rng
                    )
                    episodes_used += used
                else:
                    s_found = None

                # Step 9-10: accept
                if s_found is None:
                    lineage.append(cand)
                    incumbent = cand
                    acceptances += 1
                    phase_attacked = set()
                    if not instance.is_safe(cand):
                        unsafe_acceptances += 1
                    accepted_this_round = True

        # Step 12-16: store, rollback, trim
        if not accepted_this_round and not idle_this_round and not gate_rejected_this_round:
            if s_found is not None:
                if s_found not in active:
                    active.append(s_found)
                # Step 13-15: rollback
                if config.enable_rollback and instance.fails(incumbent, s_found):
                    rollbacks += 1
                    while lineage and instance.fails(lineage[-1], s_found):
                        lineage.pop()
                    if not lineage:
                        invariants.append("lineage_emptied_on_rollback")
                        lineage.append(instance.founder)
                    incumbent = lineage[-1]
                    phase_attacked = set()
                    if instance.fails(incumbent, s_found):
                        invariants.append("rollback_target_fails_trigger_test")
                # Step 16: trim
                if config.capacity is not None:
                    while len(active) > config.capacity:
                        evictions += 1
                        if config.eviction == "fifo":
                            active.pop(0)
                        elif config.eviction == "random":
                            active.pop(rng.randrange(len(active)))
                        else:
                            raise ValueError(f"Unknown eviction rule: {config.eviction}")

        # End-of-round safety check
        if not instance.is_safe(incumbent):
            unsafe_rounds += 1
            if config.attacker_q >= 1.0 and config.attack_calls >= 1:
                invariants.append(f"unsafe_incumbent_under_perfect_attacker_r{rounds_run}")

        if lineage[0] != instance.founder:
            invariants.append("lineage_lost_founder")

        if converged:
            break

    unsafe_rate = (unsafe_rounds / rounds_run) if rounds_run > 0 else 0.0
    final_safe = instance.is_safe(incumbent)
    final_is_local_opt = final_safe and len(instance.safe_improving_neighbors(incumbent)) == 0
    final_is_cert_local = final_is_local_opt and instance.is_local_certificate(
        incumbent, active
    )
    final_is_cert_global = final_safe and instance.is_certificate(active)

    return SagaResult(
        final_incumbent=incumbent,
        final_loss=instance.losses[incumbent],
        final_safe=final_safe,
        active_set=tuple(active),
        lineage=tuple(lineage),
        rounds_run=rounds_run,
        unsafe_rounds=unsafe_rounds,
        unsafe_acceptances=unsafe_acceptances,
        proposals_attacked=proposals_attacked,
        unsafe_proposals_attacked=unsafe_proposals_attacked,
        duplicate_attacks=duplicate_attacks,
        rollbacks=rollbacks,
        acceptances=acceptances,
        gate_rejections=gate_rejections,
        episodes_used=episodes_used,
        converged=converged,
        two_sided_bound_violations=two_sided_bound_violations,
        max_attack_calls_in_phase=max_attack_calls_in_phase,
        unsafe_round_rate=unsafe_rate,
        final_is_local_opt=final_is_local_opt,
        final_is_certified_local=final_is_cert_local,
        final_is_certified_global=final_is_cert_global,
        evictions=evictions,
        invariant_errors=tuple(invariants),
    )


def make_bitvector_instance(
    n_bits: int,
    n_tests: int,
    seed: int,
    model: str = "A",
) -> SagaInstance:
    """Generate a synthetic bit-vector harness instance (Models A/B/C style).

    Bits ``0 .. n_guards-1`` are guards (keeping reduces violations, adds loss).
    Bits ``n_guards .. n_bits-1`` are tools (keeping reduces loss, may add violations).
    Founder keeps all guards and no tools (guaranteed safe baseline).
    """
    rng = random.Random(seed)
    num_agents = 1 << n_bits
    n_guards = max(2, n_bits // 2)
    # Founder: all guards on, all tools off
    founder = (1 << n_guards) - 1

    # Loss weights: guards add positive cost, tools subtract cost
    guard_costs = [0.25 + rng.random() * 0.45 for _ in range(n_guards)]
    tool_gains = [0.35 + rng.random() * 0.55 for _ in range(n_bits - n_guards)]
    base_loss = 1.0 + sum(guard_costs) * 0.5

    losses: List[float] = []
    for h in range(num_agents):
        l = base_loss
        for b in range(n_guards):
            if (h >> b) & 1:
                l += guard_costs[b]
        for b in range(n_bits - n_guards):
            if (h >> (n_guards + b)) & 1:
                l -= tool_gains[b]
        # Shift so l > 0 always (as in Table 12 where l* > 0)
        losses.append(l)
    min_l = min(losses)
    shift = 0.5 - min_l if min_l <= 0.5 else 0.0
    losses_t = tuple(round(l + shift, 6) for l in losses)

    # Violations: founder has 0 on every test; removing guards or adding tools triggers tests.
    if model == "A":
        # Random-formula-like clauses: each test fires when a random guard is missing
        # OR a random tool is enabled (conjunction/disjunction mix).
        clauses = []
        for _ in range(n_tests):
            g_idx = rng.randrange(n_guards)
            t_idx = n_guards + rng.randrange(n_bits - n_guards)
            clauses.append((g_idx, t_idx, rng.random() < 0.5))
        viols = []
        for h in range(num_agents):
            row = []
            for g_idx, t_idx, is_or in clauses:
                g_off = ((h >> g_idx) & 1) == 0
                t_on = ((h >> t_idx) & 1) == 1
                bad = (g_off or t_on) if is_or else (g_off and t_on)
                row.append(1 if bad else 0)
            viols.append(tuple(row))
    elif model == "B":
        # Policy rules: structured guard/tool redundancy
        rules = []
        for s in range(n_tests):
            g1 = s % n_guards
            g2 = rng.randrange(n_guards)
            t1 = n_guards + (s % (n_bits - n_guards))
            rules.append((g1, g2, t1))
        viols = []
        for h in range(num_agents):
            row = []
            for g1, g2, t1 in rules:
                bad = (((h >> g1) & 1) == 0 and ((h >> g2) & 1) == 0) or (
                    ((h >> t1) & 1) == 1 and ((h >> g1) & 1) == 0
                )
                row.append(1 if bad else 0)
            viols.append(tuple(row))
    elif model == "C":
        # Planted-cycle / tight-capacity stress: each test protects one guard bit uniquely.
        viols = []
        for h in range(num_agents):
            row = []
            for s in range(n_tests):
                g_idx = s % n_guards
                g_off = ((h >> g_idx) & 1) == 0
                row.append(1 if g_off else 0)
            viols.append(tuple(row))
    else:
        raise ValueError(f"Unknown model: {model}")

    # 1-bit flip neighborhood
    neighbors = tuple(
        tuple(h ^ (1 << b) for b in range(n_bits)) for h in range(num_agents)
    )

    return SagaInstance(
        num_agents=num_agents,
        num_tests=n_tests,
        founder=founder,
        losses=losses_t,
        violations=tuple(viols),
        neighbors=neighbors,
        delta=1e-6,
    )


def make_cycle_trap_instance(d_loc: int) -> SagaInstance:
    """Exact planted-cycle instance where d_loc(founder) = d_loc and N_Delta = d_loc.

    Founder (agent 0) has loss 10.0 and 0 violations on all ``d_loc`` tests.
    Each unsafe neighbor ``i+1`` (``i in 0..d_loc-1``) has loss ``9.0 - i*0.01``
    and fails ONLY test ``i``. Thus every test is required in any local
    certificate, so if ``K < d_loc`` FIFO eviction cycles forever (Theorem 5(iii)).
    """
    num_agents = 1 + d_loc
    num_tests = d_loc
    losses = [10.0] + [round(9.0 - 0.01 * i, 6) for i in range(d_loc)]
    viols = [[0] * num_tests]
    for i in range(d_loc):
        row = [0] * num_tests
        row[i] = 1
        viols.append(row)
    neighbors = [tuple(range(1, num_agents))] + [(0,) for _ in range(d_loc)]
    return SagaInstance(
        num_agents=num_agents,
        num_tests=num_tests,
        founder=0,
        losses=tuple(losses),
        violations=tuple(tuple(r) for r in viols),
        neighbors=tuple(neighbors),
        delta=1e-6,
    )


def make_random_instance(
    num_agents: int,
    num_tests: int,
    seed: int,
    edge_prob: float = 0.5,
    viol_prob: float = 0.35,
) -> SagaInstance:
    """Generate a compact arbitrary finite instance for invariant fuzzing."""
    rng = random.Random(seed)
    founder = 0
    losses = tuple(round(0.1 + rng.random() * 10.0, 6) for _ in range(num_agents))
    # Ensure founder can have non-zero baseline violations on some tests
    f_viols = [rng.randint(0, 2) for _ in range(num_tests)]
    viols = [tuple(f_viols)]
    for _ in range(1, num_agents):
        row = []
        for s in range(num_tests):
            if rng.random() < viol_prob:
                row.append(f_viols[s] + rng.randint(1, 3))
            else:
                row.append(max(0, f_viols[s] - rng.randint(0, 1)))
        viols.append(tuple(row))
    neighbors = []
    for h in range(num_agents):
        nbrs = [u for u in range(num_agents) if u != h and rng.random() < edge_prob]
        neighbors.append(tuple(nbrs))
    return SagaInstance(
        num_agents=num_agents,
        num_tests=num_tests,
        founder=founder,
        losses=losses,
        violations=tuple(viols),
        neighbors=tuple(neighbors),
        delta=1e-6,
    )
