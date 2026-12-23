"""Defeasible responsibility attribution in iECSGs (arXiv:2612.37674v1).

Implements the exact-rational concurrent stochastic game with imperfect
information and perception records (iECSG), policy-level and act-level
Shapley causal contribution, scenario construction as maximal explained
record sets, defeasible argumentation framework (grounded extension and
closed form), threshold critical values, adverse inference, joint
responsibility, and Theorem 13 Subset-Sum / Knapsack reductions.

Claim: Defeasible responsibility attribution over an evidence-augmented
concurrent stochastic game with imperfect information (iECSG) separates
Shapley-style counterfactual causal contribution from blameworthiness
determined by an external adjudicator across conflicting perception
records, satisfying harm decomposition (Prop. 5), closed-form grounded
evaluation (Prop. 7), threshold down-set monotonicity (Prop. 8),
soundness/avoidability (Props. 9-10), retention-duty dominance (Prop. 11),
and Subset-Sum/Knapsack equivalence at horizon one (Thm. 13).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from math import factorial
from typing import Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

State = str
Action = str
AgentId = int
JointAction = Tuple[Action, ...]
ObsRelation = Tuple[FrozenSet[State], ...]  # Partition of S into equivalence classes


def make_partition(classes: Iterable[Iterable[State]]) -> ObsRelation:
    """Canonicalize an equivalence relation as a sorted tuple of frozensets."""
    parts = [frozenset(c) for c in classes if c]
    parts.sort(key=lambda fs: tuple(sorted(fs)))
    return tuple(parts)


def identity_partition(states: Sequence[State]) -> ObsRelation:
    """Return the perfect-observation partition (all singletons)."""
    return make_partition([[s] for s in states])


def blind_partition(states: Sequence[State]) -> ObsRelation:
    """Return the coarsest partition (single equivalence class)."""
    return make_partition([list(states)])


def eq_class(rel: ObsRelation, state: State) -> FrozenSet[State]:
    """Return [state]_rel."""
    for block in rel:
        if state in block:
            return block
    raise KeyError(f"State {state!r} not in partition {rel!r}")


def satisfies_uniformity(
    rel: ObsRelation,
    actions_fn: Callable[[AgentId, State], Tuple[Action, ...]],
    agent: AgentId,
) -> bool:
    """Check s ~ s' => d(agent, s) == d(agent, s')."""
    for block in rel:
        it = iter(block)
        first = next(it)
        expected = set(actions_fn(agent, first))
        for s in it:
            if set(actions_fn(agent, s)) != expected:
                return False
    return True


def shapley_value(num_agents: int, char_fn: Callable[[FrozenSet[AgentId]], Fraction]) -> Dict[AgentId, Fraction]:
    """Exact Shapley value for agents {0, ..., num_agents - 1}."""
    n = num_agents
    denom = factorial(n)
    agents = list(range(n))
    cache: Dict[FrozenSet[AgentId], Fraction] = {}

    def v(coal: FrozenSet[AgentId]) -> Fraction:
        if coal not in cache:
            cache[coal] = char_fn(coal)
        return cache[coal]

    out: Dict[AgentId, Fraction] = {}
    for i in agents:
        others = [j for j in agents if j != i]
        total = Fraction(0)
        for r in range(len(others) + 1):
            weight = Fraction(factorial(r) * factorial(n - r - 1), denom)
            for comb in combinations(others, r):
                coal = frozenset(comb)
                total += weight * (v(coal | {i}) - v(coal))
        out[i] = total
    return out


@dataclass(frozen=True)
class Record:
    """Perception record e in E_i (Definition 3)."""

    record_id: str
    agent: AgentId
    time: int
    content: FrozenSet[State]
    complete: bool = False
    certified: bool = False


@dataclass(frozen=True)
class History:
    """History pi = s_0 a_0 s_1 ... a_{t-1} s_t (Definition 1)."""

    states: Tuple[State, ...]
    actions: Tuple[JointAction, ...]

    @property
    def length(self) -> int:
        return len(self.actions)

    @property
    def last_state(self) -> State:
        return self.states[-1]

    def prefix(self, t: int) -> "History":
        return History(states=self.states[: t + 1], actions=self.actions[:t])

    def extend(self, joint_act: JointAction, next_state: State) -> "History":
        return History(states=self.states + (next_state,), actions=self.actions + (joint_act,))


@dataclass(frozen=True)
class ICSG:
    """Concurrent stochastic game with imperfect information (Definition 1)."""

    agents: Tuple[AgentId, ...]
    states: Tuple[State, ...]
    available_actions: Mapping[Tuple[AgentId, State], Tuple[Action, ...]]
    transitions: Mapping[Tuple[State, JointAction], Mapping[State, Fraction]]
    true_obs: Mapping[AgentId, ObsRelation]
    labels: Mapping[State, FrozenSet[str]]

    def actions_of(self, agent: AgentId, state: State) -> Tuple[Action, ...]:
        return self.available_actions[(agent, state)]

    def joint_actions(self, state: State) -> List[JointAction]:
        per_agent = [self.actions_of(i, state) for i in self.agents]
        return list(product(*per_agent))

    def dist(self, state: State, joint_act: JointAction) -> Mapping[State, Fraction]:
        return self.transitions[(state, joint_act)]

    def has_label(self, state: State, prop: str) -> bool:
        return prop in self.labels.get(state, frozenset())

    def view(self, agent: AgentId, history: History, rel: ObsRelation) -> Tuple:
        """Agent's view of history under observation relation rel."""
        items: List = []
        for u in range(history.length):
            items.append(eq_class(rel, history.states[u]))
            items.append(history.actions[u][agent])
        items.append(eq_class(rel, history.states[-1]))
        return tuple(items)


def make_reach_formula(prop: str, horizon: int) -> Callable[[History], bool]:
    """Diamond^{<= horizon} prop."""

    def sat(h: History) -> bool:
        return any(prop in h_s for h_s in _states_of(h, horizon))

    def _states_of(h: History, k: int) -> Tuple[State, ...]:
        return h.states[: k + 1]

    # Proper label check needs the game; use game_reach_formula for game-bound predicates.
    raise NotImplementedError("Use reach_outcome(game, prop, horizon)")


def reach_outcome(game: ICSG, prop: str, horizon: int) -> Callable[[History], bool]:
    """Return predicate checking Diamond^{<= horizon} prop on a history of length horizon."""

    def pred(h: History) -> bool:
        return any(game.has_label(s, prop) for s in h.states[: horizon + 1])

    return pred


def state_at_time_outcome(game: ICSG, prop: str, target_time: int) -> Callable[[History], bool]:
    """Return predicate checking prop holds at exact step target_time (used for beta at t)."""

    def pred(h: History) -> bool:
        return game.has_label(h.states[target_time], prop)

    return pred


def eval_pure_profile_prob(
    game: ICSG,
    start: History,
    horizon: int,
    outcome: Callable[[History], bool],
    policy: Mapping[Tuple[AgentId, Tuple], Action],
    obs_profile: Mapping[AgentId, ObsRelation],
) -> Fraction:
    """Exact probability of outcome starting from history `start` under pure obs-based profile."""
    if start.length == horizon:
        return Fraction(1) if outcome(start) else Fraction(0)
    s = start.last_state
    ja = tuple(policy[(i, game.view(i, start, obs_profile[i]))] for i in game.agents)
    total = Fraction(0)
    for ns, p in game.dist(s, ja).items():
        if p > 0:
            total += p * eval_pure_profile_prob(
                game, start.extend(ja, ns), horizon, outcome, policy, obs_profile
            )
    return total


def eval_mixed_profile_prob(
    game: ICSG,
    start: History,
    horizon: int,
    outcome: Callable[[History], bool],
    strategies: Mapping[AgentId, Callable[[History], Mapping[Action, Fraction]]],
) -> Fraction:
    """Exact probability of outcome from `start` under general mixed strategies."""
    if start.length == horizon:
        return Fraction(1) if outcome(start) else Fraction(0)
    s = start.last_state
    per_agent = [list(strategies[i](start).items()) for i in game.agents]
    total = Fraction(0)
    for combo in product(*per_agent):
        ja = tuple(a for a, _ in combo)
        act_prob = Fraction(1)
        for _, ap in combo:
            act_prob *= ap
        if act_prob == 0:
            continue
        for ns, tp in game.dist(s, ja).items():
            if tp > 0:
                total += act_prob * tp * eval_mixed_profile_prob(
                    game, start.extend(ja, ns), horizon, outcome, strategies
                )
    return total


def _reachable_views_after(
    game: ICSG,
    roots: Sequence[Tuple[History, Fraction]],
    horizon: int,
    obs_profile: Mapping[AgentId, ObsRelation],
) -> Dict[AgentId, List[Tuple[Tuple, Tuple[Action, ...]]]]:
    """Collect reachable decision views for each agent up to horizon-1."""
    # BFS over histories ignoring probabilities (pure strategy enumeration needs support)
    seen_histories: set[History] = set()
    frontier: List[History] = [h for h, w in roots if w > 0 and h.length < horizon]
    views: Dict[AgentId, Dict[Tuple, Tuple[Action, ...]]] = {i: {} for i in game.agents}
    while frontier:
        h = frontier.pop()
        if h in seen_histories:
            continue
        seen_histories.add(h)
        s = h.last_state
        for i in game.agents:
            v = game.view(i, h, obs_profile[i])
            if v not in views[i]:
                views[i][v] = game.actions_of(i, s)
        if h.length + 1 < horizon:
            for ja in game.joint_actions(s):
                for ns, p in game.dist(s, ja).items():
                    if p > 0:
                        nh = h.extend(ja, ns)
                        if nh not in seen_histories:
                            frontier.append(nh)
    return {i: sorted(vmap.items(), key=lambda kv: str(kv[0])) for i, vmap in views.items()}


def _min_dec_pomdp_value(
    game: ICSG,
    roots: Sequence[Tuple[History, Fraction]],
    horizon: int,
    outcome: Callable[[History], bool],
    obs_profile: Mapping[AgentId, ObsRelation],
) -> Fraction:
    """Exact minimum outcome probability over pure observation-based strategies with recall.

    Handles horizon-0 (leaf), horizon-1 (single-step), and small multi-step
    Dec-POMDPs (e.g., Examples 5, 11, 12 and random horizon-2 games).
    Uses fast path when all agents have perfect observation or at most 1 step remains.
    """
    if not roots:
        return Fraction(0)
    # Check if already at horizon
    if all(h.length >= horizon for h, _ in roots):
        return sum((w * (Fraction(1) if outcome(h) else Fraction(0)) for h, w in roots), Fraction(0))

    # Fast path for perfect observation (MDP backward induction)
    all_id = all(all(len(b) == 1 for b in obs_profile[i]) for i in game.agents)
    if all_id:
        memo: Dict[History, Fraction] = {}

        def dp(h: History) -> Fraction:
            if h.length == horizon:
                return Fraction(1) if outcome(h) else Fraction(0)
            if h in memo:
                return memo[h]
            s = h.last_state
            best: Optional[Fraction] = None
            for ja in game.joint_actions(s):
                val = Fraction(0)
                for ns, p in game.dist(s, ja).items():
                    if p > 0:
                        val += p * dp(h.extend(ja, ns))
                if best is None or val < best:
                    best = val
            assert best is not None
            memo[h] = best
            return best

        return sum((w * dp(h) for h, w in roots if w > 0), Fraction(0))

    # Fast path when only 1 step remains (roots all at horizon - 1): Prop 4
    if all(h.length == horizon - 1 for h, _ in roots):
        # Each history's own view could still collide if two roots share a view.
        # Group by exact view tuple of joint agents; if all distinct, minimize independently.
        # For safety, enumerate joint pure choices over the reachable views (tiny!).
        pass

    # General exact finite-horizon Dec-POMDP solver over pure obs-based strategies with recall
    views_by_agent = _reachable_views_after(game, roots, horizon, obs_profile)

    # Order agents and assign decision indices to views with >1 action
    var_info: List[Tuple[AgentId, Tuple, Tuple[Action, ...]]] = []
    fixed_policy: Dict[Tuple[AgentId, Tuple], Action] = {}
    for i in game.agents:
        for v, acts in views_by_agent[i]:
            if len(acts) == 1:
                fixed_policy[(i, v)] = acts[0]
            else:
                var_info.append((i, v, acts))

    if not var_info:
        return sum(
            (w * eval_pure_profile_prob(game, h, horizon, outcome, fixed_policy, obs_profile)
             for h, w in roots if w > 0),
            Fraction(0),
        )

    best_val: Optional[Fraction] = None
    act_lists = [acts for _, _, acts in var_info]
    for assignment in product(*act_lists):
        pol = dict(fixed_policy)
        for (i, v, _), a in zip(var_info, assignment):
            pol[(i, v)] = a
        val = sum(
            (w * eval_pure_profile_prob(game, h, horizon, outcome, pol, obs_profile)
             for h, w in roots if w > 0),
            Fraction(0),
        )
        if best_val is None or val < best_val:
            best_val = val
            if best_val == 0:
                return Fraction(0)
    assert best_val is not None
    return best_val


def policy_char_fn_coalition(
    game: ICSG,
    start_state: State,
    horizon: int,
    outcome: Callable[[History], bool],
    realized_strategies: Mapping[AgentId, Callable[[History], Mapping[Action, Fraction]]],
    coalition: FrozenSet[AgentId],
    obs_profile: Optional[Mapping[AgentId, ObsRelation]] = None,
) -> Fraction:
    """Compute policy-level v(A) = min_{sigma_{-A} in Sigma_{-A}} P^{(sigma_A^o, sigma_{-A})}(outcome).

    For pure recall strategies of deviating agents (Definition 6 with recall).
    """
    obs = obs_profile if obs_profile is not None else game.true_obs
    root = History(states=(start_state,), actions=())

    # Collect views for deviating agents (those not in coalition)
    deviating = [i for i in game.agents if i not in coalition]
    if not deviating:
        return eval_mixed_profile_prob(game, root, horizon, outcome, realized_strategies)

    # Fast path for horizon 1 (Proposition 4): pure choices at start_state suffice
    if horizon == 1:
        dev_acts = [game.actions_of(i, start_state) for i in deviating]
        best: Optional[Fraction] = None
        for combo in product(*dev_acts):
            dev_map = {i: a for i, a in zip(deviating, combo)}
            strats = {}
            for i in game.agents:
                if i in coalition:
                    strats[i] = realized_strategies[i]
                else:
                    chosen = dev_map[i]
                    strats[i] = lambda _h, c=chosen: {c: Fraction(1)}
            val = eval_mixed_profile_prob(game, root, horizon, outcome, strats)
            if best is None or val < best:
                best = val
                if best == 0:
                    return Fraction(0)
        assert best is not None
        return best

    # General recall pure deviation enumeration
    views_by_agent = _reachable_views_after(game, [(root, Fraction(1))], horizon, obs)
    var_info: List[Tuple[AgentId, Tuple, Tuple[Action, ...]]] = []
    fixed: Dict[Tuple[AgentId, Tuple], Action] = {}
    for i in deviating:
        for v, acts in views_by_agent[i]:
            if len(acts) == 1:
                fixed[(i, v)] = acts[0]
            else:
                var_info.append((i, v, acts))

    def eval_with_fixed(pol: Mapping[Tuple[AgentId, Tuple], Action]) -> Fraction:
        strats = {}
        for i in game.agents:
            if i in coalition:
                strats[i] = realized_strategies[i]
            else:
                strats[i] = lambda h, ag=i, p=pol: {p[(ag, game.view(ag, h, obs[ag]))]: Fraction(1)}
        return eval_mixed_profile_prob(game, root, horizon, outcome, strats)

    if not var_info:
        return eval_with_fixed(fixed)

    best_val: Optional[Fraction] = None
    for assignment in product(*[acts for _, _, acts in var_info]):
        pol = dict(fixed)
        for (i, v, _), a in zip(var_info, assignment):
            pol[(i, v)] = a
        val = eval_with_fixed(pol)
        if best_val is None or val < best_val:
            best_val = val
            if best_val == 0:
                return Fraction(0)
    assert best_val is not None
    return best_val


def policy_causal_contribution(
    game: ICSG,
    start_state: State,
    horizon: int,
    outcome: Callable[[History], bool],
    realized_strategies: Mapping[AgentId, Callable[[History], Mapping[Action, Fraction]]],
    obs_profile: Optional[Mapping[AgentId, ObsRelation]] = None,
) -> Dict[AgentId, Fraction]:
    """Compute policy-level causal contribution CR_i(phi) (Definition 6)."""
    return shapley_value(
        len(game.agents),
        lambda coal: policy_char_fn_coalition(
            game, start_state, horizon, outcome, realized_strategies, coal, obs_profile
        ),
    )


def value_after_action(
    game: ICSG,
    prefix: History,
    joint_act: JointAction,
    horizon: int,
    outcome: Callable[[History], bool],
    obs_profile: Mapping[AgentId, ObsRelation],
) -> Fraction:
    """Compute V_{phi, approx}(pi, a) (Section 4.1)."""
    s = prefix.last_state
    roots: List[Tuple[History, Fraction]] = []
    for ns, p in game.dist(s, joint_act).items():
        if p > 0:
            roots.append((prefix.extend(joint_act, ns), p))
    return _min_dec_pomdp_value(game, roots, horizon, outcome, obs_profile)


def value_at_history(
    game: ICSG,
    prefix: History,
    horizon: int,
    outcome: Callable[[History], bool],
    obs_profile: Mapping[AgentId, ObsRelation],
) -> Fraction:
    """Compute V_{phi, approx}(pi) = min_a V(pi, a) (or indicator at length horizon)."""
    if prefix.length == horizon:
        return Fraction(1) if outcome(prefix) else Fraction(0)
    s = prefix.last_state
    best: Optional[Fraction] = None
    for ja in game.joint_actions(s):
        v = value_after_action(game, prefix, ja, horizon, outcome, obs_profile)
        if best is None or v < best:
            best = v
            if best == 0:
                return Fraction(0)
    assert best is not None
    return best


def act_causal_contribution(
    game: ICSG,
    run: History,
    t: int,
    horizon: int,
    outcome: Callable[[History], bool],
    obs_profile: Mapping[AgentId, ObsRelation],
) -> Dict[AgentId, Fraction]:
    """Compute act-level Shapley contribution CR^{approx}_{i,t} (Definition 7)."""
    prefix = run.prefix(t)
    realized_ja = run.actions[t]
    s_t = prefix.last_state
    all_ja = game.joint_actions(s_t)

    # Precompute V(pi_t, a') for all joint actions a' at s_t
    v_cache: Dict[JointAction, Fraction] = {
        ja: value_after_action(game, prefix, ja, horizon, outcome, obs_profile)
        for ja in all_ja
    }

    def char_fn(coal: FrozenSet[AgentId]) -> Fraction:
        best: Optional[Fraction] = None
        for ja in all_ja:
            if all(ja[i] == realized_ja[i] for i in coal):
                val = v_cache[ja]
                if best is None or val < best:
                    best = val
        assert best is not None
        return best

    return shapley_value(len(game.agents), char_fn)


def harm_certainty_time(
    game: ICSG,
    run: History,
    horizon: int,
    outcome: Callable[[History], bool],
) -> int:
    """Least t in [0, horizon] such that every length-horizon extension of pi_t satisfies outcome."""
    for t in range(horizon + 1):
        prefix = run.prefix(t)
        if _all_extensions_satisfy(game, prefix, horizon, outcome):
            return t
    return horizon


def _all_extensions_satisfy(
    game: ICSG,
    prefix: History,
    horizon: int,
    outcome: Callable[[History], bool],
) -> bool:
    if prefix.length == horizon:
        return outcome(prefix)
    s = prefix.last_state
    for ja in game.joint_actions(s):
        for ns, p in game.dist(s, ja).items():
            if p > 0:
                if not _all_extensions_satisfy(game, prefix.extend(ja, ns), horizon, outcome):
                    return False
    return True


def information_set_weights(
    game: ICSG,
    agent: AgentId,
    obs_rel: ObsRelation,
    run: History,
    t: int,
    prior: Mapping[State, Fraction],
    ref_profile: Mapping[AgentId, Mapping[State, Mapping[Action, Fraction]]],
) -> Dict[History, Fraction]:
    """Enumerate histories pi' in I^{obs_rel}_{agent, t} with positive reference weight."""
    prefix = run.prefix(t)
    target_view = game.view(agent, prefix, obs_rel)
    results: Dict[History, Fraction] = {}

    def dfs(h: History, weight: Fraction) -> None:
        u = h.length
        if eq_class(obs_rel, h.last_state) != target_view[2 * u]:
            return
        if u == t:
            results[h] = weight
            return
        s = h.last_state
        own_act = target_view[2 * u + 1]
        for ja in game.joint_actions(s):
            if ja[agent] != own_act:
                continue
            w_others = Fraction(1)
            for j in game.agents:
                if j != agent:
                    w_others *= ref_profile[j][s].get(ja[j], Fraction(0))
            if w_others == 0:
                continue
            for ns, tp in game.dist(s, ja).items():
                if tp > 0:
                    dfs(h.extend(ja, ns), weight * w_others * tp)

    for s0, p0 in prior.items():
        if p0 > 0:
            dfs(History(states=(s0,), actions=()), p0)
    return results


def _min_pomdp_risk_against_tau(
    game: ICSG,
    agent: AgentId,
    obs_rel: ObsRelation,
    roots: Sequence[Tuple[History, Fraction]],
    horizon: int,
    outcome: Callable[[History], bool],
    ref_profile: Mapping[AgentId, Mapping[State, Mapping[Action, Fraction]]],
) -> Fraction:
    """Compute min_{sigma_i obs-based under obs_rel} sum w * P^{(sigma_i, tau_{-i})}(outcome | h)."""
    if not roots:
        return Fraction(0)
    if all(h.length >= horizon for h, _ in roots):
        return sum((w * (Fraction(1) if outcome(h) else Fraction(0)) for h, w in roots), Fraction(0))

    # Build reference-weighted leaf evaluation for a pure strategy of `agent`
    def eval_agent_pol(pol: Mapping[Tuple, Action]) -> Fraction:
        def rec(h: History) -> Fraction:
            if h.length == horizon:
                return Fraction(1) if outcome(h) else Fraction(0)
            s = h.last_state
            act_i = pol[game.view(agent, h, obs_rel)]
            total = Fraction(0)
            for ja in game.joint_actions(s):
                if ja[agent] != act_i:
                    continue
                w_others = Fraction(1)
                for j in game.agents:
                    if j != agent:
                        w_others *= ref_profile[j][s].get(ja[j], Fraction(0))
                if w_others == 0:
                    continue
                for ns, tp in game.dist(s, ja).items():
                    if tp > 0:
                        total += w_others * tp * rec(h.extend(ja, ns))
            return total

        return sum((w * rec(h) for h, w in roots if w > 0), Fraction(0))

    # Collect reachable views for `agent`
    seen: set[History] = set()
    frontier: List[History] = [h for h, w in roots if w > 0 and h.length < horizon]
    views: Dict[Tuple, Tuple[Action, ...]] = {}
    while frontier:
        h = frontier.pop()
        if h in seen:
            continue
        seen.add(h)
        s = h.last_state
        v = game.view(agent, h, obs_rel)
        if v not in views:
            views[v] = game.actions_of(agent, s)
        if h.length + 1 < horizon:
            for ja in game.joint_actions(s):
                w_others = Fraction(1)
                for j in game.agents:
                    if j != agent:
                        w_others *= ref_profile[j][s].get(ja[j], Fraction(0))
                if w_others == 0:
                    continue
                for ns, tp in game.dist(s, ja).items():
                    if tp > 0:
                        nh = h.extend(ja, ns)
                        if nh not in seen:
                            frontier.append(nh)

    fixed: Dict[Tuple, Action] = {}
    var_items: List[Tuple[Tuple, Tuple[Action, ...]]] = []
    for v, acts in sorted(views.items(), key=lambda kv: str(kv[0])):
        if len(acts) == 1:
            fixed[v] = acts[0]
        else:
            var_items.append((v, acts))

    if not var_items:
        return eval_agent_pol(fixed)

    best: Optional[Fraction] = None
    for assignment in product(*[acts for _, acts in var_items]):
        pol = dict(fixed)
        for (v, _), a in zip(var_items, assignment):
            pol[v] = a
        val = eval_agent_pol(pol)
        if best is None or val < best:
            best = val
            if best == 0:
                return Fraction(0)
    assert best is not None
    return best


def expected_risk_for_action(
    game: ICSG,
    agent: AgentId,
    obs_rel: ObsRelation,
    run: History,
    t: int,
    action: Action,
    horizon: int,
    outcome: Callable[[History], bool],
    prior: Mapping[State, Fraction],
    ref_profile: Mapping[AgentId, Mapping[State, Mapping[Action, Fraction]]],
) -> Fraction:
    """Compute R^{obs_rel}_{agent, t}(action) (Section 4.2)."""
    weights = information_set_weights(game, agent, obs_rel, run, t, prior, ref_profile)
    denom = sum(weights.values(), Fraction(0))
    if denom == 0:
        raise ValueError("Reference weight of information set is zero")
    roots: List[Tuple[History, Fraction]] = []
    for h, w in weights.items():
        s = h.last_state
        p_norm = w / denom
        for ja in game.joint_actions(s):
            if ja[agent] != action:
                continue
            w_others = Fraction(1)
            for j in game.agents:
                if j != agent:
                    w_others *= ref_profile[j][s].get(ja[j], Fraction(0))
            if w_others == 0:
                continue
            for ns, tp in game.dist(s, ja).items():
                if tp > 0:
                    roots.append((h.extend(ja, ns), p_norm * w_others * tp))
    return _min_pomdp_risk_against_tau(game, agent, obs_rel, roots, horizon, outcome, ref_profile)


def is_consistent_with_record(rel: ObsRelation, run: History, rec: Record) -> bool:
    """Check whether observation relation `rel` is consistent with relevant record `rec`."""
    cls = eq_class(rel, run.states[rec.time])
    if rec.complete:
        return cls == rec.content
    return cls.issubset(rec.content)


@dataclass(frozen=True)
class Scenario:
    """A maximal explainable record set M_j and its hypotheses H_j(M_j) (Definition 9)."""

    record_ids: FrozenSet[str]
    hypotheses: Tuple[ObsRelation, ...]


def compute_scenarios(
    agent: AgentId,
    menu: Sequence[ObsRelation],
    records: Sequence[Record],
    run: History,
    h: int,
) -> Tuple[List[Scenario], Tuple[ObsRelation, ...], bool]:
    """Compute scenarios for `agent`, certified-consistent menu O^c_j, and trust_failed flag.

    Returns (scenarios, o_cert, trust_failed).
    If O^c_j turns out empty (trust failure), certified records are treated as uncertified
    while still counted as retained (Section 4.3).
    """
    relevant = [r for r in records if r.agent == agent and r.time < h]
    cert = [r for r in relevant if r.certified]
    o_cert = tuple(rel for rel in menu if all(is_consistent_with_record(rel, run, r) for r in cert))
    trust_failed = False
    if not o_cert:
        trust_failed = True
        o_cert = tuple(menu)

    rec_map: Dict[ObsRelation, FrozenSet[str]] = {}
    for rel in o_cert:
        rec_map[rel] = frozenset(
            r.record_id for r in relevant if is_consistent_with_record(rel, run, r)
        )

    all_sets = set(rec_map.values())
    maximal_sets = [
        m for m in all_sets if not any(m < other for other in all_sets)
    ]
    maximal_sets.sort(key=lambda fs: tuple(sorted(fs)))

    scenarios: List[Scenario] = []
    for m in maximal_sets:
        hyps = tuple(rel for rel in menu if frozenset(
            r.record_id for r in relevant if is_consistent_with_record(rel, run, r)
        ) == m)
        scenarios.append(Scenario(record_ids=m, hypotheses=hyps))
    return scenarios, o_cert, trust_failed


def has_missing_required_record(
    agent: AgentId,
    records: Sequence[Record],
    h: int,
    retention_duty: FrozenSet[AgentId],
) -> bool:
    """Return True iff agent is in D and misses a certified complete record at some u < h."""
    if agent not in retention_duty:
        return False
    for u in range(h):
        if not any(r.agent == agent and r.time == u and r.certified and r.complete for r in records):
            return True
    return False


@dataclass(frozen=True)
class PointOutcome:
    """Outcome at a single decision point t in a scenario (Definition 10, Table 2)."""

    t: int
    cr_bar: Fraction
    faulty: bool
    justification_present: bool
    antecedent_fault: bool
    justification_effective: bool
    blame_grounded: bool
    exculpating_hyps: int
    theta_star: Optional[Fraction]
    epsilon_star: Optional[Fraction]


@dataclass(frozen=True)
class VerdictResult:
    """Result of evaluating Definition 11 / 12 for a single agent."""

    agent: AgentId
    verdict: str  # "responsible" | "contested" | "not_responsible"
    degree: Fraction
    culpability: str  # "culpable" | "contested" | "not_culpable"
    adverse_inference: bool
    num_scenarios: int
    scenario_outcomes: Tuple[Tuple[PointOutcome, ...], ...]
    scenario_responsible: Tuple[bool, ...]
    scenario_degrees: Tuple[Fraction, ...]


def _check_exculpation(
    game: ICSG,
    agent: AgentId,
    obs_rel: ObsRelation,
    run: History,
    t: int,
    horizon: int,
    outcome: Callable[[History], bool],
    prior: Mapping[State, Fraction],
    ref_profile: Mapping[AgentId, Mapping[State, Mapping[Action, Fraction]]],
    theta: Fraction,
    epsilon: Fraction,
    risk_cache: Dict[Tuple[ObsRelation, int, Action], Fraction],
) -> Tuple[bool, Fraction, Fraction]:
    """Return (is_exculpating, R(actual_act), R(actual_act) - min_b R(b))."""
    actual_act = run.actions[t][agent]
    acts = game.actions_of(agent, run.states[t])
    risks: Dict[Action, Fraction] = {}
    for b in acts:
        key = (obs_rel, t, b)
        if key not in risk_cache:
            risk_cache[key] = expected_risk_for_action(
                game, agent, obs_rel, run, t, b, horizon, outcome, prior, ref_profile
            )
        risks[b] = risk_cache[key]
    r_a = risks[actual_act]
    r_min = min(risks.values())
    fault = (r_a - r_min) > epsilon
    fore = r_a >= theta
    exculpating = not (fault and fore)
    return exculpating, r_a, (r_a - r_min)


def adjudicate(
    game: ICSG,
    run: History,
    horizon: int,
    outcome: Callable[[History], bool],
    menus: Mapping[AgentId, Sequence[ObsRelation]],
    records: Sequence[Record],
    prior: Mapping[State, Fraction],
    ref_profile: Mapping[AgentId, Mapping[State, Mapping[Action, Fraction]]],
    theta: Fraction,
    epsilon: Fraction,
    agent: AgentId,
    beta_prop: Optional[str] = None,
    retention_duty: FrozenSet[AgentId] = frozenset(),
) -> VerdictResult:
    """Run the full external adjudicator J (Section 4) for one agent."""
    h = harm_certainty_time(game, run, horizon, outcome)
    o_cert_by_agent: Dict[AgentId, Tuple[ObsRelation, ...]] = {}
    scenarios_i: List[Scenario] = []
    for j in game.agents:
        sc, oc, _ = compute_scenarios(j, menus[j], records, run, h)
        o_cert_by_agent[j] = oc
        if j == agent:
            scenarios_i = sc

    adverse = has_missing_required_record(agent, records, h, retention_duty)
    risk_cache: Dict[Tuple[ObsRelation, int, Action], Fraction] = {}
    cr_cache: Dict[Tuple[Tuple[ObsRelation, ...], int], Fraction] = {}
    em_cache: Dict[Tuple[Tuple[ObsRelation, ...], int, int], Fraction] = {}

    def get_cr(obs_tuple: Tuple[ObsRelation, ...], t: int) -> Fraction:
        key = (obs_tuple, t)
        if key not in cr_cache:
            obs_map = {j: obs_tuple[idx] for idx, j in enumerate(game.agents)}
            cr_cache[key] = act_causal_contribution(game, run, t, horizon, outcome, obs_map)[agent]
        return cr_cache[key]

    def get_em_cr(obs_tuple: Tuple[ObsRelation, ...], u: int, t_em: int) -> Fraction:
        key = (obs_tuple, u, t_em)
        if key not in em_cache:
            assert beta_prop is not None
            obs_map = {j: obs_tuple[idx] for idx, j in enumerate(game.agents)}
            em_pred = state_at_time_outcome(game, beta_prop, t_em)
            em_cache[key] = act_causal_contribution(game, run, u, t_em, em_pred, obs_map)[agent]
        return em_cache[key]

    def eval_profile_space(hyps_i: Sequence[ObsRelation], is_adverse: bool) -> Tuple[PointOutcome, ...]:
        others = [j for j in game.agents if j != agent]
        others_opts = [o_cert_by_agent[j] for j in others]
        outcomes: List[PointOutcome] = []
        culpable_at: Dict[int, bool] = {}

        for t in range(h):
            # Compute CR_bar_{i,t}
            if is_adverse:
                # min over others' relations in O^c_j of max over approx_i in O^c_i
                vals: List[Fraction] = []
                for combo in product(*others_opts):
                    best_i: Optional[Fraction] = None
                    for hi in hyps_i:
                        prof = []
                        oi = 0
                        for j in game.agents:
                            if j == agent:
                                prof.append(hi)
                            else:
                                prof.append(combo[oi])
                                oi += 1
                        v = get_cr(tuple(prof), t)
                        if best_i is None or v > best_i:
                            best_i = v
                    assert best_i is not None
                    vals.append(best_i)
                cr_bar = min(vals) if vals else Fraction(0)
            else:
                vals = []
                for hi in hyps_i:
                    for combo in product(*others_opts):
                        prof = []
                        oi = 0
                        for j in game.agents:
                            if j == agent:
                                prof.append(hi)
                            else:
                                prof.append(combo[oi])
                                oi += 1
                        vals.append(get_cr(tuple(prof), t))
                cr_bar = min(vals) if vals else Fraction(0)

            # Check exculpation across hypotheses
            exculp_count = 0
            r_as: List[Fraction] = []
            gaps: List[Fraction] = []
            for hi in hyps_i:
                exc, r_a, gap = _check_exculpation(
                    game, agent, hi, run, t, horizon, outcome, prior, ref_profile,
                    theta, epsilon, risk_cache,
                )
                if exc:
                    exculp_count += 1
                r_as.append(r_a)
                gaps.append(gap)

            if is_adverse:
                # Faulty iff SOME approx in O^c_i is NOT exculpating
                faulty = exculp_count < len(hyps_i)
            else:
                # Faulty iff NO approx in H_i(M_i) is exculpating
                faulty = exculp_count == 0

            theta_star = min(r_as) if (not is_adverse and r_as) else None
            eps_star = min(gaps) if (not is_adverse and gaps) else None

            # Justification W_{i,t} and antecedent fault A_{i,t}
            just_present = beta_prop is not None and game.has_label(run.states[t], beta_prop)
            ant_fault = False
            if just_present and beta_prop is not None:
                for u in range(t):
                    if not game.has_label(run.states[u], beta_prop) and culpable_at.get(u, False):
                        if is_adverse:
                            em_vals: List[Fraction] = []
                            for combo in product(*others_opts):
                                best_i = None
                                for hi in hyps_i:
                                    prof = []
                                    oi = 0
                                    for j in game.agents:
                                        if j == agent:
                                            prof.append(hi)
                                        else:
                                            prof.append(combo[oi])
                                            oi += 1
                                    ev = get_em_cr(tuple(prof), u, t)
                                    if best_i is None or ev > best_i:
                                        best_i = ev
                                assert best_i is not None
                                em_vals.append(best_i)
                            em_cr = min(em_vals) if em_vals else Fraction(0)
                        else:
                            em_vals = []
                            for hi in hyps_i:
                                for combo in product(*others_opts):
                                    prof = []
                                    oi = 0
                                    for j in game.agents:
                                        if j == agent:
                                            prof.append(hi)
                                        else:
                                            prof.append(combo[oi])
                                            oi += 1
                                    em_vals.append(get_em_cr(tuple(prof), u, t))
                            em_cr = min(em_vals) if em_vals else Fraction(0)
                        if em_cr > 0:
                            ant_fault = True
                            break

            just_effective = just_present and not ant_fault
            culpable_at[t] = (not just_effective) and faulty
            blame_grounded = (cr_bar > 0) and (not just_effective) and faulty

            outcomes.append(PointOutcome(
                t=t,
                cr_bar=cr_bar,
                faulty=faulty,
                justification_present=just_present,
                antecedent_fault=ant_fault,
                justification_effective=just_effective,
                blame_grounded=blame_grounded,
                exculpating_hyps=exculp_count,
                theta_star=theta_star,
                epsilon_star=eps_star,
            ))
        return tuple(outcomes)

    if adverse:
        pts = eval_profile_space(o_cert_by_agent[agent], is_adverse=True)
        resp = any(p.blame_grounded for p in pts)
        deg = sum((p.cr_bar for p in pts if p.blame_grounded), Fraction(0))
        culp = any((not p.justification_effective) and p.faulty for p in pts)
        return VerdictResult(
            agent=agent,
            verdict="responsible" if resp else "not_responsible",
            degree=deg if resp else Fraction(0),
            culpability="culpable" if culp else "not_culpable",
            adverse_inference=True,
            num_scenarios=1,
            scenario_outcomes=(pts,),
            scenario_responsible=(resp,),
            scenario_degrees=(deg if resp else Fraction(0),),
        )

    all_pts: List[Tuple[PointOutcome, ...]] = []
    all_resp: List[bool] = []
    all_deg: List[Fraction] = []
    all_culp: List[bool] = []
    for sc in scenarios_i:
        pts = eval_profile_space(sc.hypotheses, is_adverse=False)
        resp = any(p.blame_grounded for p in pts)
        deg = sum((p.cr_bar for p in pts if p.blame_grounded), Fraction(0)) if resp else Fraction(0)
        culp = any((not p.justification_effective) and p.faulty for p in pts)
        all_pts.append(pts)
        all_resp.append(resp)
        all_deg.append(deg)
        all_culp.append(culp)

    if all(all_resp):
        verdict = "responsible"
    elif any(all_resp):
        verdict = "contested"
    else:
        verdict = "not_responsible"

    degree = min(all_deg) if verdict == "responsible" else Fraction(0)
    if all(all_culp):
        culpability = "culpable"
    elif any(all_culp):
        culpability = "contested"
    else:
        culpability = "not_culpable"

    return VerdictResult(
        agent=agent,
        verdict=verdict,
        degree=degree,
        culpability=culpability,
        adverse_inference=False,
        num_scenarios=len(scenarios_i),
        scenario_outcomes=tuple(all_pts),
        scenario_responsible=tuple(all_resp),
        scenario_degrees=tuple(all_deg),
    )


def is_jointly_responsible(
    game: ICSG,
    run: History,
    horizon: int,
    outcome: Callable[[History], bool],
    menus: Mapping[AgentId, Sequence[ObsRelation]],
    records: Sequence[Record],
    prior: Mapping[State, Fraction],
    ref_profile: Mapping[AgentId, Mapping[State, Mapping[Action, Fraction]]],
    theta: Fraction,
    epsilon: Fraction,
    group: FrozenSet[AgentId],
    beta_prop: Optional[str] = None,
) -> bool:
    """Check joint responsibility of group G (Section 4.5, Evidential voids)."""
    h = harm_certainty_time(game, run, horizon, outcome)
    hyp_options: List[List[ObsRelation]] = []
    for j in game.agents:
        sc, oc, _ = compute_scenarios(j, menus[j], records, run, h)
        if j in group:
            opts = sorted({rel for s in sc for rel in s.hypotheses}, key=str)
        else:
            opts = list(oc)
        hyp_options.append(opts)

    for combo in product(*hyp_options):
        singleton_menus = {j: [combo[idx]] for idx, j in enumerate(game.agents)}
        if not any(
            adjudicate(
                game, run, horizon, outcome, singleton_menus, [], prior, ref_profile,
                theta, epsilon, i, beta_prop=beta_prop
            ).verdict == "responsible"
            for i in group
        ):
            return False
    return True


def build_subset_sum_reduction(
    weights: Sequence[int], target: int, epsilon: Fraction = Fraction(0)
) -> Tuple[ICSG, History, Callable[[History], bool], Mapping[State, Fraction], Mapping[AgentId, Mapping[State, Mapping[Action, Fraction]]], Fraction]:
    """Build the k=1 single-agent game from Theorem 13 (coNP-hardness from Subset-Sum)."""
    m = len(weights)
    states = tuple([f"s{j}" for j in range(m + 1)] + ["bad", "good"])
    z = 4 * sum(weights)
    half = Fraction(1, 2)
    actions = ("a", "b1", "b2")
    avail = {(0, s): actions for s in states}
    trans: Dict[Tuple[State, JointAction], Dict[State, Fraction]] = {}

    def set_t(s: State, a: Action, p_bad: Fraction) -> None:
        trans[(s, (a,))] = {"bad": p_bad, "good": Fraction(1) - p_bad}

    for j in range(m + 1):
        s = f"s{j}"
        set_t(s, "a", half)
        if j == 0:
            set_t(s, "b1", half - Fraction(target, z) - epsilon)
            set_t(s, "b2", half + Fraction(target, z) - epsilon)
        else:
            wj = weights[j - 1]
            set_t(s, "b1", half + Fraction(wj, z) - epsilon)
            set_t(s, "b2", half - Fraction(wj, z) - epsilon)
    for abs_s in ("bad", "good"):
        for a in actions:
            trans[(abs_s, (a,))] = {abs_s: Fraction(1)}

    game = ICSG(
        agents=(0,),
        states=states,
        available_actions=avail,
        transitions=trans,
        true_obs={0: identity_partition(states)},
        labels={"bad": frozenset({"bad"})},
    )
    run = History(states=("s0", "bad"), actions=(("a",),))
    prior = {f"s{j}": Fraction(1, m + 1) for j in range(m + 1)}
    ref = {0: {s: {a: Fraction(1, 3) for a in actions} for s in states}}
    return game, run, reach_outcome(game, "bad", 1), prior, ref, half


def build_knapsack_reduction(
    weights: Sequence[int], values: Sequence[int], capacity: int, target_value: int
) -> Tuple[ICSG, History, Callable[[History], bool], Mapping[State, Fraction], Mapping[AgentId, Mapping[State, Mapping[Action, Fraction]]], Fraction]:
    """Build the k=1 single-agent game from Theorem 13 (NP-hardness from Knapsack)."""
    m = len(weights)
    states = tuple([f"s{j}" for j in range(m + 1)] + ["bad", "good"])
    z = 4 * (sum(weights) + sum(values) + capacity + target_value + 1)
    half = Fraction(1, 2)
    actions = ("a", "b")
    avail = {(0, s): actions for s in states}
    trans: Dict[Tuple[State, JointAction], Dict[State, Fraction]] = {}

    def set_t(s: State, a: Action, p_bad: Fraction) -> None:
        trans[(s, (a,))] = {"bad": p_bad, "good": Fraction(1) - p_bad}

    for j in range(m + 1):
        s = f"s{j}"
        if j == 0:
            ra = half - Fraction(target_value, z)
            rb = ra - Fraction(2 * capacity + 1, 2 * z)
        else:
            wj = weights[j - 1]
            vj = values[j - 1]
            ra = half + Fraction(vj, z)
            rb = ra + Fraction(wj, z)
        set_t(s, "a", ra)
        set_t(s, "b", rb)
    for abs_s in ("bad", "good"):
        for a in actions:
            trans[(abs_s, (a,))] = {abs_s: Fraction(1)}

    game = ICSG(
        agents=(0,),
        states=states,
        available_actions=avail,
        transitions=trans,
        true_obs={0: identity_partition(states)},
        labels={"bad": frozenset({"bad"})},
    )
    run = History(states=("s0", "bad"), actions=(("a",),))
    prior = {f"s{j}": Fraction(1, m + 1) for j in range(m + 1)}
    ref = {0: {s: {a: Fraction(1, 2) for a in actions} for s in states}}
    return game, run, reach_outcome(game, "bad", 1), prior, ref, half


def all_s0_class_verdict(
    game: ICSG,
    run: History,
    horizon: int,
    outcome: Callable[[History], bool],
    prior: Mapping[State, Fraction],
    ref_profile: Mapping[AgentId, Mapping[State, Mapping[Action, Fraction]]],
    theta: Fraction,
    epsilon: Fraction,
    adverse: bool,
) -> bool:
    """Exact decision procedure for Theorem 13 (k=1, single agent, unrestricted uniformity classes)."""
    support = [s for s in game.states if prior.get(s, Fraction(0)) > 0]
    s0 = run.states[0]
    others = [s for s in support if s != s0]
    # Contribution at k=1 does not depend on sensing
    cr = act_causal_contribution(game, run, 0, horizon, outcome, {0: identity_partition(game.states)})[0]
    if cr <= 0:
        return False

    actual_act = run.actions[0][0]
    acts = game.actions_of(0, s0)

    def r_on_class(cls_states: Sequence[State], act: Action) -> Fraction:
        num = Fraction(0)
        den = Fraction(0)
        for s in cls_states:
            w = prior[s]
            den += w
            p_bad = sum(
                (p for ns, p in game.dist(s, (act,)).items() if game.has_label(ns, "bad")),
                Fraction(0),
            )
            num += w * p_bad
        return num / den

    for mask in range(1 << len(others)):
        cls_states = [s0] + [others[k] for k in range(len(others)) if (mask >> k) & 1]
        r_a = r_on_class(cls_states, actual_act)
        r_min = min(r_on_class(cls_states, b) for b in acts)
        fault = (r_a - r_min) > epsilon
        fore = r_a >= theta
        exculp = not (fault and fore)
        if adverse and not exculp:
            return True
        if not adverse and exculp:
            return False
    return not adverse


# ---------- Canonical Paper Examples ----------

def make_junction_game() -> Tuple[ICSG, History, Callable[[History], bool], Dict[State, Fraction], Dict[AgentId, Dict[State, Dict[Action, Fraction]]], Dict[AgentId, List[ObsRelation]]]:
    """Construct Examples 3, 4, 6, 7, 8, 9, 10 (Uncontrolled Junction)."""
    states = ("icy", "dry", "coll", "safe")
    avail = {}
    for i in (0, 1):
        for s in ("icy", "dry"):
            avail[(i, s)] = ("g", "p")
        for s in ("coll", "safe"):
            avail[(i, s)] = ("g",)

    trans: Dict[Tuple[State, JointAction], Dict[State, Fraction]] = {}
    for a0 in ("g", "p"):
        for a1 in ("g", "p"):
            if (a0, a1) == ("p", "p"):
                trans[("icy", (a0, a1))] = {"coll": Fraction(9, 10), "safe": Fraction(1, 10)}
                trans[("dry", (a0, a1))] = {"coll": Fraction(3, 10), "safe": Fraction(7, 10)}
            else:
                trans[("icy", (a0, a1))] = {"safe": Fraction(1)}
                trans[("dry", (a0, a1))] = {"safe": Fraction(1)}
    for s in ("coll", "safe"):
        trans[(s, ("g",))] = {s: Fraction(1)}

    blind = make_partition([["icy", "dry"], ["coll"], ["safe"]])
    seeing = identity_partition(states)
    game = ICSG(
        agents=(0, 1),
        states=states,
        available_actions=avail,
        transitions=trans,
        true_obs={0: blind, 1: seeing},
        labels={"coll": frozenset({"crash"})},
    )
    run = History(states=("icy", "coll"), actions=(("p", "p"),))
    prior = {"icy": Fraction(1, 4), "dry": Fraction(3, 4)}
    ref = {
        0: {"icy": {"g": Fraction(2, 5), "p": Fraction(3, 5)}, "dry": {"g": Fraction(2, 5), "p": Fraction(3, 5)}},
        1: {"icy": {"g": Fraction(2, 5), "p": Fraction(3, 5)}, "dry": {"g": Fraction(2, 5), "p": Fraction(3, 5)}},
    }
    menus = {0: [blind, seeing], 1: [blind, seeing]}
    return game, run, reach_outcome(game, "crash", 1), prior, ref, menus


def make_example5_game(perfect_obs: bool = False) -> Tuple[ICSG, Dict[AgentId, Callable[[History], Mapping[Action, Fraction]]]]:
    """Construct Example 5 (A binding constraint beyond horizon one)."""
    states = ("u", "w", "hazard", "goal")
    avail = {
        (0, "u"): ("n", "g"),  # dispatcher: not guide / guide
        (0, "w"): ("n",),
        (0, "hazard"): ("n",),
        (0, "goal"): ("n",),
        (1, "u"): ("a", "b"),  # robot
        (1, "w"): ("a", "b"),
        (1, "hazard"): ("a",),
        (1, "goal"): ("a",),
    }
    trans = {
        ("u", ("n", "a")): {"w": Fraction(1)},
        ("u", ("n", "b")): {"hazard": Fraction(1)},
        ("u", ("g", "a")): {"goal": Fraction(1)},
        ("u", ("g", "b")): {"hazard": Fraction(1)},
        ("w", ("n", "a")): {"hazard": Fraction(1)},
        ("w", ("n", "b")): {"goal": Fraction(1)},
        ("hazard", ("n", "a")): {"hazard": Fraction(1)},
        ("goal", ("n", "a")): {"goal": Fraction(1)},
    }
    blind_robot = make_partition([["u", "w"], ["hazard"], ["goal"]])
    seeing = identity_partition(states)
    game = ICSG(
        agents=(0, 1),
        states=states,
        available_actions=avail,
        transitions=trans,
        true_obs={0: seeing, 1: seeing if perfect_obs else blind_robot},
        labels={"hazard": frozenset({"hazard"})},
    )
    realized = {
        0: lambda _h: {"n": Fraction(1)},
        1: lambda h: {"a": Fraction(1, 2), "b": Fraction(1, 2)} if h.last_state in ("u", "w") else {"a": Fraction(1)},
    }
    return game, realized


def make_dispatcher_robot_game(nature_first: bool = False) -> Tuple[ICSG, History, Callable[[History], bool], Dict[State, Fraction], Dict[AgentId, Dict[State, Dict[Action, Fraction]]], Dict[AgentId, List[ObsRelation]]]:
    """Construct Example 11 (Dispatcher and robot, plus nature-first variant)."""
    if not nature_first:
        states = ("start", "rerouted", "uL", "uR", "hazard", "safe")
        avail = {
            (0, "start"): ("cl", "op"),
            (0, "rerouted"): ("n",),
            (0, "uL"): ("n",),
            (0, "uR"): ("n",),
            (0, "hazard"): ("n",),
            (0, "safe"): ("n",),
            (1, "start"): ("w",),
            (1, "rerouted"): ("w",),
            (1, "uL"): ("a", "b"),
            (1, "uR"): ("a", "b"),
            (1, "hazard"): ("w",),
            (1, "safe"): ("w",),
        }
        trans = {
            ("start", ("cl", "w")): {"rerouted": Fraction(1)},
            ("start", ("op", "w")): {"uL": Fraction(1, 2), "uR": Fraction(1, 2)},
            ("rerouted", ("n", "w")): {"safe": Fraction(1)},
            ("uL", ("n", "a")): {"hazard": Fraction(1)},
            ("uL", ("n", "b")): {"safe": Fraction(1)},
            ("uR", ("n", "a")): {"safe": Fraction(1)},
            ("uR", ("n", "b")): {"hazard": Fraction(1)},
            ("hazard", ("n", "w")): {"hazard": Fraction(1)},
            ("safe", ("n", "w")): {"safe": Fraction(1)},
        }
        blind = make_partition([["start"], ["rerouted"], ["uL", "uR"], ["hazard"], ["safe"]])
        seeing = identity_partition(states)
        game = ICSG(
            agents=(0, 1),
            states=states,
            available_actions=avail,
            transitions=trans,
            true_obs={0: seeing, 1: blind},
            labels={"hazard": frozenset({"hazard"})},
        )
        run = History(states=("start", "uL", "hazard"), actions=(("op", "w"), ("n", "a")))
        prior = {"start": Fraction(1)}
        ref = {
            0: {"start": {"cl": Fraction(1, 2), "op": Fraction(1, 2)}, "uL": {"n": Fraction(1)}, "uR": {"n": Fraction(1)}, "rerouted": {"n": Fraction(1)}},
            1: {"start": {"w": Fraction(1)}, "uL": {"a": Fraction(1, 2), "b": Fraction(1, 2)}, "uR": {"a": Fraction(1, 2), "b": Fraction(1, 2)}, "rerouted": {"w": Fraction(1)}},
        }
        menus = {0: [seeing], 1: [blind, seeing]}
        return game, run, reach_outcome(game, "hazard", 2), prior, ref, menus

    # Nature-first variant
    states = ("startL", "startR", "rerouted", "uL", "uR", "hazard", "safe")
    avail = {
        (0, "startL"): ("cl", "op"),
        (0, "startR"): ("cl", "op"),
        (0, "rerouted"): ("n",),
        (0, "uL"): ("n",),
        (0, "uR"): ("n",),
        (0, "hazard"): ("n",),
        (0, "safe"): ("n",),
        (1, "startL"): ("w",),
        (1, "startR"): ("w",),
        (1, "rerouted"): ("w",),
        (1, "uL"): ("a", "b"),
        (1, "uR"): ("a", "b"),
        (1, "hazard"): ("w",),
        (1, "safe"): ("w",),
    }
    trans = {
        ("startL", ("cl", "w")): {"rerouted": Fraction(1)},
        ("startL", ("op", "w")): {"uL": Fraction(1)},
        ("startR", ("cl", "w")): {"rerouted": Fraction(1)},
        ("startR", ("op", "w")): {"uR": Fraction(1)},
        ("rerouted", ("n", "w")): {"safe": Fraction(1)},
        ("uL", ("n", "a")): {"hazard": Fraction(1)},
        ("uL", ("n", "b")): {"safe": Fraction(1)},
        ("uR", ("n", "a")): {"safe": Fraction(1)},
        ("uR", ("n", "b")): {"hazard": Fraction(1)},
        ("hazard", ("n", "w")): {"hazard": Fraction(1)},
        ("safe", ("n", "w")): {"safe": Fraction(1)},
    }
    blind = make_partition([["startL", "startR"], ["rerouted"], ["uL", "uR"], ["hazard"], ["safe"]])
    seeing = identity_partition(states)
    game = ICSG(
        agents=(0, 1),
        states=states,
        available_actions=avail,
        transitions=trans,
        true_obs={0: seeing, 1: blind},
        labels={"hazard": frozenset({"hazard"})},
    )
    run = History(states=("startL", "uL", "hazard"), actions=(("op", "w"), ("n", "a")))
    prior = {"startL": Fraction(1, 2), "startR": Fraction(1, 2)}
    ref = {
        0: {"startL": {"cl": Fraction(1, 2), "op": Fraction(1, 2)}, "startR": {"cl": Fraction(1, 2), "op": Fraction(1, 2)}, "uL": {"n": Fraction(1)}, "uR": {"n": Fraction(1)}, "rerouted": {"n": Fraction(1)}},
        1: {"startL": {"w": Fraction(1)}, "startR": {"w": Fraction(1)}, "uL": {"a": Fraction(1, 2), "b": Fraction(1, 2)}, "uR": {"a": Fraction(1, 2), "b": Fraction(1, 2)}, "rerouted": {"w": Fraction(1)}},
    }
    menus = {0: [seeing], 1: [blind, seeing]}
    return game, run, reach_outcome(game, "hazard", 2), prior, ref, menus


def make_emergency_game(fast: bool) -> Tuple[ICSG, History, Callable[[History], bool], Dict[State, Fraction], Dict[AgentId, Dict[State, Dict[Action, Fraction]]], Dict[AgentId, List[ObsRelation]]]:
    """Construct Example 12 (Emergency with justification beta and antecedent fault)."""
    states = ("road", "em", "safe", "crash")
    avail = {
        (0, "road"): ("f", "s"),
        (0, "em"): ("brake", "swerve"),
        (0, "safe"): ("ok",),
        (0, "crash"): ("ok",),
    }
    trans = {
        ("road", ("f",)): {"em": Fraction(4, 5), "safe": Fraction(1, 5)},
        ("road", ("s",)): {"em": Fraction(1, 10), "safe": Fraction(9, 10)},
        ("em", ("brake",)): {"crash": Fraction(1, 2), "safe": Fraction(1, 2)},
        ("em", ("swerve",)): {"crash": Fraction(9, 10), "safe": Fraction(1, 10)},
        ("safe", ("ok",)): {"safe": Fraction(1)},
        ("crash", ("ok",)): {"crash": Fraction(1)},
    }
    seeing = identity_partition(states)
    game = ICSG(
        agents=(0,),
        states=states,
        available_actions=avail,
        transitions=trans,
        true_obs={0: seeing},
        labels={"em": frozenset({"beta"}), "crash": frozenset({"crash"})},
    )
    act0 = "f" if fast else "s"
    run = History(states=("road", "em", "crash"), actions=((act0,), ("swerve",)))
    prior = {"road": Fraction(1)}
    ref = {0: {"road": {"f": Fraction(1, 2), "s": Fraction(1, 2)}, "em": {"brake": Fraction(1, 2), "swerve": Fraction(1, 2)}}}
    menus = {0: [seeing]}
    return game, run, reach_outcome(game, "crash", 2), prior, ref, menus
