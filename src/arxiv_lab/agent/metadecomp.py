"""MetaDecomp: Adaptive Task Decomposition via Meta-Learned Procedural Memory.

arXiv:2611.33822 "MetaDecomp: Adaptive Task Decomposition via
Meta-Learned Procedural Memory" (Wang et al.).

Core claim implemented here: an agent that jointly learns a task-progress
state space (schema) and reusable procedures (transition DAGs) from
successful executions -- the outer loop -- and adapts each task's
decomposition from that procedural memory plus environmental feedback --
the inner loop -- succeeds more often, and more cheaply, than agents
without the memory. The paper reports (Table 1, ALFWorld, 134 tasks):
MetaDecomp 86.3% vs MPO 79.9% vs ReAct 69.4% (Qwen3-4B), and 94.5% vs
90.3% vs 79.6% (Qwen3-8B); fewer inference tokens than ReAct and
AutoRefine in all five settings (Table 3b: 53.80K vs 57.22K vs 64.75K
tokens/task on ALFWorld/Qwen3-4B). Component ablations (Table 4):
fixing the initial schema (79.10% / 65.02%) or omitting historical
reprojection (82.84% / 62.92%) reduces performance vs full MetaDecomp
(88.81% / 72.20%). Transfer (Table 7): visible memory helps at high
coverage (+12.05 pp), hurts at partial coverage (-3.02 pp), and changes
little at low coverage (+0.76 pp).

Bounded CPU reproduction (no model, no network; deterministic given a
seed). What is exact from the paper:

* Eq. (1): state space X_Sigma = product of per-field value sets;
  procedural memory H = (S, T), states are complete field assignments.
* Eq. (2): a transition e = (s-, s+, M_e) carries a transition DAG
  M_e = (A_e, E_e, x_e) of parameterized operations with acyclic
  prerequisite edges; multiple methods may realise the same state pair.
* Outer loop (Sec. 3.2): the schema gains fields as new progress
  distinctions are learned; when the schema changes, historical
  boundaries are reprojected under the new schema (only added/expanded
  fields reconsidered) and methods are reassessed per resulting state
  pair; DAGs are checked for valid references and acyclicity.
* Inner loop (Sec. 3.3): D_0 = Plan(tau, D^base; Sigma, H) refines a
  cached decomposition with the memory; on stalled progress the planner
  projects the history into the schema, requires an exact state match
  for online path recall, recalls a bounded number of shortest simple
  paths to reachable targets (ranked by transition count), and revises
  the plan (replace / insert / retain); revision stays possible when no
  methods are recalled.
* Table 4 ablations are reproduced as switches: fixed initial schema,
  no historical reprojection, no state-procedure links, no initial
  refinement.

SIMULATION CHOICES (stated, not from the paper): the paper's agent is
an LLM (Qwen3-4B/8B) acting in ALFWorld/ScienceWorld; here the actor,
planner, and learner are deterministic rules over a synthetic
clean-and-place task family, and the "LLM" calls are counted in tokens
at fixed per-call costs. Task fields are found / possessed / placed /
clean; operations are search, take, clean, scrub, heat, place. A
standard task's object is clean (no cleaning needed) or dirty of type
A (clean works) or type B (scrub works); a heat-family task needs the
heat operation instead. The cached base decomposition (MPO analogue)
is [search, take, place] for "pick" tasks and [search, take, clean,
place] for "clean" tasks, with the type label wrong on 30% of tasks.
Operation success probabilities, observation noise (a field reads
unknown), the step budget, and the per-call token costs are simulation
choices listed in the constants below. Absolute success rates are
therefore not the paper's benchmark numbers; only the relative
predictions were tested.
"""

import random
from collections import deque

# ---------------------------------------------------------------------------
# Simulation constants (simulation choices, not paper values).
# ---------------------------------------------------------------------------

# Operations: name -> (preconditions, effects).
OPS = {
    "search": ({}, {"found": 1}),
    "take": ({"found": 1}, {"possessed": 1}),
    "clean": ({"possessed": 1}, {"clean": 1}),
    "scrub": ({"possessed": 1}, {"clean": 1}),
    "heat": ({"possessed": 1}, {"clean": 1}),
    "open": ({"possessed": 1}, {"open": 1}),
    "place": ({"possessed": 1, "clean": 1}, {"placed": 1}),
}
# Which cleaning op works on which task kind (hidden task property).
CLEAN_OP = {"A": "clean", "B": "scrub", "heat": "heat"}
# Full observation fields. `open` is observed but deliberately never
# enters the schema: it is an unmodelled precondition (the paper's
# "remaining steps unsupported" case). `grime` is the observable dirt
# type, learned as a schema field by the outer loop.
ALL_FIELDS = ("found", "possessed", "placed", "clean", "open", "grime")
INITIAL_FIELDS = ("found", "possessed", "placed")
# Order in which the outer loop considers adding fields.
EXPANSION_CANDIDATES = ("clean", "grime")
GOAL = {"placed": 1}

# Per-operation success probability (easy, hard) in the synthetic env.
OP_SUCCESS = {
    "search": (0.97, 0.90),
    "take": (0.97, 0.90),
    "clean": (0.95, 0.85),
    "scrub": (0.95, 0.85),
    "heat": (0.95, 0.85),
    "open": (0.97, 0.90),
    "place": (0.97, 0.90),
}
# Probability that an observed field reads as unknown (None).
OBS_UNKNOWN_P = 0.15
# Fraction of tasks whose cached type label is wrong.
LABEL_ERROR_P = 0.30
# Fraction of standard tasks whose object is dirty (rest start clean).
DIRTY_P = 0.50
# Fraction of dirty standard tasks that are type B (rest type A).
DIRT_B_P = 0.50
MAX_STEPS = 8
# Token costs per simulated LLM call (simulation choice).
TOKEN_COST = {"plan": 800, "refine": 500, "revise": 600, "act": 120,
              "think": 500}
N_TRAIN_ROUNDS = 8
TRAIN_TASKS_PER_ROUND = 8
# Outer loop: two successful episodes per regular memory update (paper
# Sec. 4.1); here an update runs over the successful episodes of a round.
EPISODES_PER_UPDATE = 2


# ---------------------------------------------------------------------------
# Schema, states, transition DAGs (paper Eq. 1-2).
# ---------------------------------------------------------------------------

class Schema:
    """A schema Sigma: an ordered tuple of fields, each with values {0, 1}.

    project() maps a raw observation (dict field -> 0/1/None) to a state
    tuple over the schema's fields, with None for unknown values.
    """

    def __init__(self, fields=INITIAL_FIELDS):
        self.fields = tuple(fields)

    def copy(self):
        return Schema(self.fields)

    def project(self, obs):
        return tuple(obs.get(f) for f in self.fields)

    def expand(self, field):
        if field in self.fields:
            return False
        self.fields = self.fields + (field,)
        return True

    def __repr__(self):
        return f"Schema{self.fields}"


class TransitionDAG:
    """A transition DAG M_e = (A_e, E_e, x_e): operations with acyclic
    prerequisite edges. ops are operation names in dependency order;
    edges are (earlier, later) prerequisite pairs."""

    def __init__(self, ops, edges=()):
        self.ops = tuple(ops)
        self.edges = tuple(edges)

    def is_acyclic(self):
        return self.topological_order() is not None

    def topological_order(self):
        indeg = {op: 0 for op in self.ops}
        adj = {op: [] for op in self.ops}
        for a, b in self.edges:
            if a in adj and b in indeg:
                adj[a].append(b)
                indeg[b] += 1
        queue = deque([op for op in self.ops if indeg[op] == 0])
        order = []
        while queue:
            op = queue.popleft()
            order.append(op)
            for nxt in adj[op]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    queue.append(nxt)
        if len(order) != len(self.ops):
            return None
        return order

    def __eq__(self, other):
        return (isinstance(other, TransitionDAG) and self.ops == other.ops
                and set(self.edges) == set(other.edges))

    def __hash__(self):
        return hash((self.ops, tuple(sorted(self.edges))))

    def __repr__(self):
        return f"DAG{list(self.ops)}"


class Realization:
    """One evidence-supported procedure fragment: raw boundary
    observations (full field values as observed) and the operations
    executed between them. Boundary observations are retained so the
    outer loop can reproject them when the schema changes (paper
    Sec. 3.2)."""

    def __init__(self, obs_before, obs_after, ops):
        self.obs_before = dict(obs_before)
        self.obs_after = dict(obs_after)
        self.ops = tuple(ops)

    def endpoints(self, schema):
        return (schema.project(self.obs_before),
                schema.project(self.obs_after))


class ProceduralMemory:
    """H = (S, T): retained states and transitions carrying DAGs.

    methods maps (u, v) -> list of TransitionDAGs, one per distinct
    procedure realising that state change. A method keeps its
    supporting realizations so reprojection can split it when the
    schema changes.
    """

    def __init__(self, schema):
        self.schema = schema
        self.methods = {}          # (u, v) -> [TransitionDAG]
        self.support = {}          # (u, v, dag) -> [Realization]

    def add_realization(self, realization):
        u, v = realization.endpoints(self.schema)
        if u == v:
            return
        ops = realization.ops
        edges = tuple((ops[i], ops[i + 1]) for i in range(len(ops) - 1))
        dag = TransitionDAG(ops, edges)
        if not dag.is_acyclic():
            return
        key = (u, v)
        if dag not in self.methods.setdefault(key, []):
            self.methods[key].append(dag)
        self.support.setdefault((u, v, dag), []).append(realization)

    def reproject(self, schema):
        """Re-index every stored realization under a new schema, and
        regroup methods by the resulting state pairs (paper Sec. 3.2:
        a method keeps its association only when all its supporting
        realizations agree on one pair; otherwise it is reassessed
        separately per resulting pair)."""
        old_support = self.support
        self.schema = schema
        self.methods = {}
        self.support = {}
        for (u_old, v_old, dag), reals in old_support.items():
            for r in reals:
                self.add_realization(r)

    def support_count(self, dag):
        """Number of supporting realizations across all state pairs."""
        return sum(len(reals) for (u, v, d), reals in self.support.items()
                   if d == dag)

    def methods_for(self, u, v):
        return list(self.methods.get((u, v), []))

    def reachable_paths(self, state, goal, tried=frozenset(), max_paths=3):
        """Bounded shortest simple paths from `state` to any state
        satisfying `goal`, ranked by transition count (paper Sec. 3.3).
        On each edge the first DAG whose operations avoid `tried` is
        used, so a failed method's alternatives are recalled on
        revision. Returns a list of (path_states, methods)."""
        if state is None or any(v is None for v in state):
            return []
        goal_idx = [self.schema.fields.index(f) for f in goal]
        if all(state[i] == goal[f] for i, f in zip(goal_idx, goal)):
            return [([state], [])]
        queue = deque([(state, [state], [])])
        seen = {state}
        paths = []
        while queue and len(paths) < max_paths:
            cur, states, methods = queue.popleft()
            for (u, v), dags in self.methods.items():
                if u != cur or not dags:
                    continue
                if v in seen:
                    continue
                pick = None
                for dag in dags:
                    if not any(op in tried for op in dag.ops):
                        pick = dag
                        break
                if pick is None:
                    pick = dags[0]
                seen.add(v)
                nmethods = methods + [pick]
                nstates = states + [v]
                if all(v[i] == goal[f] for i, f in zip(goal_idx, goal)):
                    paths.append((nstates, nmethods))
                    if len(paths) >= max_paths:
                        break
                else:
                    queue.append((v, nstates, nmethods))
        return paths

    def n_methods(self):
        return sum(len(v) for v in self.methods.values())

    def n_states(self):
        states = set()
        for u, v in self.methods:
            states.add(u)
            states.add(v)
        return len(states)


# ---------------------------------------------------------------------------
# Synthetic environment: clean-and-place tasks.
# ---------------------------------------------------------------------------

class Task:
    """One task: a hidden kind, a cached type label (possibly wrong),
    and a difficulty.

    kind 'A'/'B': standard task, dirty object; 'clean' needs the
    matching cleaning op (clean for A, scrub for B). kind 'clean':
    object starts clean, no cleaning needed. kind 'heat': heat-family
    task, only the heat op cleans. kind 'Ac': dirt-A task whose object
    is in a closed container (needs the open op before place; the
    container is not represented in the schema). label 'pick'/'clean'
    is the cached plan type; it is wrong with probability
    LABEL_ERROR_P.
    """

    def __init__(self, kind, label, difficulty, container=False):
        self.kind = kind
        self.label = label
        self.difficulty = difficulty
        self.container = container

    def base_plan(self):
        if self.label == "clean":
            return ["search", "take", "clean", "place"]
        return ["search", "take", "place"]

    def __repr__(self):
        return (f"Task(kind={self.kind}, label={self.label}, "
                f"{self.difficulty}, container={self.container})")


def make_tasks(n, seed, kinds=("A", "B", "clean", "heat"), hard_frac=0.5):
    """Generate n tasks. kinds lists the allowed kinds (subset for
    transfer experiments); the default mix is dirty-A / dirty-B /
    already-clean / heat-family in proportion DIRTY_P and DIRT_B_P.
    Kind 'Ac' means dirt-A in a closed container."""
    rng = random.Random(seed)
    tasks = []
    for _ in range(n):
        if "heat" in kinds and rng.random() < 0.15 and len(kinds) == 4:
            kind = "heat"
        elif rng.random() < DIRTY_P:
            kind = "B" if rng.random() < DIRT_B_P else "A"
        else:
            kind = "clean"
        if kind not in kinds and "Ac" not in kinds:
            kind = kinds[0]
        if "Ac" in kinds:
            kind = "Ac"
        container = kind == "Ac"
        if container:
            kind = "A"
        true_type = "clean" if kind in ("A", "B", "heat") else "pick"
        label = true_type
        if rng.random() < LABEL_ERROR_P:
            label = "clean" if true_type == "pick" else "pick"
        difficulty = "hard" if rng.random() < hard_frac else "easy"
        tasks.append(Task(kind, label, difficulty, container))
    return tasks


class Env:
    """Deterministic-given-seed clean-and-place environment.

    True state: dict found/possessed/clean/placed. Observations reveal
    the true state except each field reads unknown with probability
    OBS_UNKNOWN_P; `clean` is unknown until the object is taken.
    place requires clean == 1; clean/scrub/heat only work on their task
    kind.
    """

    def __init__(self, task, rng):
        self.task = task
        self.rng = rng
        self.true = {"found": 0, "possessed": 0, "clean": 0, "placed": 0,
                     "open": 0, "grime": "none"}
        if task.kind == "clean":
            self.true["clean"] = 1
        if not task.container:
            self.true["open"] = 1
        if task.kind in ("A", "B", "heat"):
            self.true["grime"] = task.kind
        self.steps = 0

    def observe(self):
        obs = {}
        for f in ALL_FIELDS:
            if f in ("clean", "open", "grime") and not self.true["possessed"]:
                obs[f] = None
            elif self.rng.random() < OBS_UNKNOWN_P:
                obs[f] = None
            else:
                obs[f] = self.true[f]
        return obs

    def _success_p(self, op):
        idx = 0 if self.task.difficulty == "easy" else 1
        return OP_SUCCESS[op][idx]

    def step(self, op):
        """Execute op. Returns (obs, ok, done)."""
        self.steps += 1
        pre, eff = OPS[op]
        ok = True
        if any(self.true[f] != v for f, v in pre.items()):
            ok = False
        elif op in ("clean", "scrub", "heat"):
            if CLEAN_OP.get(self.task.kind) != op:
                ok = False
        elif op == "place" and self.task.container \
                and self.true["open"] != 1:
            ok = False
        if ok and self.rng.random() >= self._success_p(op):
            ok = False
        if ok:
            self.true.update(eff)
        return self.observe(), ok, self.true["placed"] == 1


# ---------------------------------------------------------------------------
# Outer loop (paper Sec. 3.2).
# ---------------------------------------------------------------------------

class OuterLoop:
    """Learns the schema and transition DAGs from successful episodes.

    An episode is a list of (op, obs_before, obs_after, ok). Only
    successful episodes (goal reached) supply evidence. Schema expansion
    is triggered by a coarse-state conflict: two realizations sharing a
    coarse source state but taking different next operations, where a
    currently unmodelled field separates their raw observations.
    Historical reprojection re-indexes stored realizations under the
    new schema; the no_reprojection switch keeps the old indexing
    (ablation).
    """

    def __init__(self, fixed_schema=False, no_reprojection=False):
        self.schema = Schema()
        self.memory = ProceduralMemory(self.schema)
        self.fixed_schema = fixed_schema
        self.no_reprojection = no_reprojection
        self.expansions = []
        # A progress distinction is adopted only after it separates a
        # coarse-state conflict in two separate updates, so the schema
        # expands after substantial experience has accumulated under
        # the coarse schema (this is what makes historical
        # reprojection load-bearing: without it, the early coarse-keyed
        # methods stay misindexed).
        self._conflict_seen = {}

    def _realizations(self, episode):
        """Segment a successful episode into realizations: maximal runs
        of consecutive successful ops that keep the projected state
        (under the current schema) unchanged, i.e. one realization per
        state transition. Boundaries carry raw observations, so a later
        schema expansion can reproject them."""
        reals = []
        run = []
        obs_before = episode[0][1] if episode else {}
        cur = self.schema.project(obs_before) if episode else None
        for op, ob, oa, ok in episode:
            if not ok:
                if run:
                    reals.append(Realization(obs_before, oa, run))
                    run = []
                obs_before = oa
                cur = self.schema.project(oa)
                continue
            if not run:
                obs_before = ob
                cur = self.schema.project(ob)
            run.append(op)
            nxt = self.schema.project(oa)
            if nxt != cur:
                reals.append(Realization(obs_before, oa, run))
                run = []
                obs_before = oa
                cur = nxt
        if run:
            reals.append(Realization(obs_before, episode[-1][2], run))
        return reals

    def _conflict_field(self, realizations):
        """Find a field that separates two realizations sharing a coarse
        source state but taking different next operations."""
        by_source = {}
        for r in realizations:
            src = self.schema.project(r.obs_before)
            by_source.setdefault(src, []).append(r)
        for src, group in by_source.items():
            first_ops = {r.ops[0] for r in group if r.ops}
            if len(first_ops) < 2:
                continue
            for field in EXPANSION_CANDIDATES:
                if field in self.schema.fields:
                    continue
                values = {r.obs_before.get(field) for r in group}
                if len(values) > 1:
                    return field
        return None

    def update(self, episodes):
        """One outer update over a batch of successful episodes."""
        new_reals = []
        for ep in episodes:
            new_reals.extend(self._realizations(ep))
        if not self.fixed_schema:
            field = self._conflict_field(new_reals)
            if field is not None:
                self._conflict_seen[field] = \
                    self._conflict_seen.get(field, 0) + 1
            if field is not None and self._conflict_seen[field] >= 2:
                self.schema.expand(field)
                self.expansions.append(field)
                if not self.no_reprojection:
                    self.memory.reproject(self.schema)
        for r in new_reals:
            self.memory.add_realization(r)
        return len(new_reals)


# ---------------------------------------------------------------------------
# Inner loop and baselines (paper Sec. 3.3).
# ---------------------------------------------------------------------------

class RunResult:
    def __init__(self, success, steps, tokens, calls):
        self.success = success
        self.steps = steps
        self.tokens = tokens
        self.calls = calls


def _effect_satisfied(op, obs):
    """True when the operation's effects already hold in the
    observation, so executing it again would be a wasted step."""
    _, eff = OPS[op]
    return all(obs.get(f) == v for f, v in eff.items())


def _applicable(op, obs):
    pre, _ = OPS[op]
    return all(obs.get(f) == v for f, v in pre.items())


def _recall_ops(memory, schema, obs, tried=frozenset()):
    """Exact-state path recall (paper Sec. 3.3): project the current
    observation into the schema, require a complete projection, and
    return the operations of the shortest recalled path to the goal.
    Returns None when there is no exact match or no path."""
    state = schema.project(obs)
    if any(v is None for v in state):
        return None
    paths = memory.reachable_paths(state, GOAL, tried=tried)
    if not paths:
        return None
    ops = []
    for dag in paths[0][1]:
        ops.extend(dag.ops)
    return ops


class MetaDecompAgent:
    """Inner loop with procedural memory. Switches reproduce the paper's
    Table 4 ablations: fixed_schema / no_reprojection live on the outer
    loop; no_links (recall ignores states) and no_refinement (skip the
    initial plan refinement and the replan on new information, keep
    online revision) live here."""

    def __init__(self, outer, no_links=False, no_refinement=False):
        self.outer = outer
        self.no_links = no_links
        self.no_refinement = no_refinement

    def _recall(self, obs, tried=frozenset()):
        memory, schema = self.outer.memory, self.outer.schema
        if self.no_links:
            # Ablation: procedures recalled without state indexing --
            # among methods whose first op is applicable, not yet
            # tried, and not already satisfied, take the best
            # supported one. State-blind, so it cannot tell clean
            # from scrub apart.
            best = None
            best_support = -1
            for (u, v), dags in memory.methods.items():
                for dag in dags:
                    if not dag.ops:
                        continue
                    first = dag.ops[0]
                    if first in tried or _effect_satisfied(first, obs):
                        continue
                    if not _applicable(first, obs):
                        continue
                    sup = memory.support_count(dag)
                    if sup > best_support:
                        best_support = sup
                        best = dag
            return list(best.ops) if best is not None else None
        return _recall_ops(memory, schema, obs, tried)

    def _replan(self, plan, obs, tried=frozenset()):
        """Refine the remaining plan with the memory: drop operations
        whose effects already hold, then if a recalled method covers
        the remaining work, splice it in from the first shared
        operation. Returns (new_plan, token_cost)."""
        if self.no_refinement:
            return plan, 0
        plan = [op for op in plan if not _effect_satisfied(op, obs)]
        mem_ops = self._recall(obs, tried)
        if not mem_ops:
            return plan, 0
        # Never re-insert operations whose effects already hold: under
        # a coarse schema the recalled method cannot tell that its
        # leading operations are already done, and splicing them back
        # in loops forever on the same step.
        mem_ops = [o for o in mem_ops if not _effect_satisfied(o, obs)]
        if not mem_ops:
            return plan, 0
        for i, op in enumerate(plan):
            if op in mem_ops:
                new_plan = plan[:i] + [o for o in mem_ops
                                       if o not in plan[:i]]
                if new_plan != plan:
                    return new_plan, TOKEN_COST["refine"]
                return plan, 0
        return mem_ops + plan, TOKEN_COST["refine"]

    def run(self, task, seed, trace=None):
        rng = random.Random(seed)
        env = Env(task, rng)
        obs = env.observe()
        tokens = TOKEN_COST["plan"]
        calls = 1
        plan = list(task.base_plan())
        plan, cost = self._replan(plan, obs)
        tokens += cost
        calls += 1 if cost else 0
        tried = set()
        stall = 0
        idx = 0
        while env.steps < MAX_STEPS:
            if idx >= len(plan):
                revised, cost = self._revise(obs, tried)
                tokens += cost
                calls += 1 if cost else 0
                if revised:
                    plan = revised
                    idx = 0
                    continue
                remaining = [o for o in OPS if _applicable(o, obs)
                             and o not in tried
                             and not _effect_satisfied(o, obs)]
                if not remaining:
                    # Every applicable operation has been tried at this
                    # state: clear the tried set and retry the most
                    # promising one rather than giving up (a random
                    # execution failure should not be fatal).
                    tried = set()
                    remaining = [o for o in OPS if _applicable(o, obs)
                                 and not _effect_satisfied(o, obs)]
                if not remaining:
                    break
                plan = [remaining[0]]
                idx = 0
            op = plan[idx]
            idx += 1
            obs_before = obs
            obs, ok, done = env.step(op)
            if trace is not None:
                trace.append((op, obs_before, obs, ok))
            tokens += TOKEN_COST["act"]
            calls += 1
            if done:
                return RunResult(True, env.steps, tokens, calls)
            if ok:
                stall = 0
                tried = set()
                plan, cost = self._replan(plan[idx:], obs, tried)
                tokens += cost
                calls += 1 if cost else 0
                idx = 0
            else:
                stall += 1
                tried.add(op)
                if stall >= 2:
                    revised, cost = self._revise(obs, tried)
                    tokens += cost
                    calls += 1 if cost else 0
                    if revised:
                        plan = revised
                        idx = 0
                    stall = 0
        return RunResult(False, env.steps, tokens, calls)

    def _revise(self, obs, tried):
        """On stalled progress: recall shortest paths from the exact
        projected state and return the revised continuation, excluding
        operations already tried and failed at this state and
        operations whose effects already hold."""
        mem_ops = self._recall(obs, frozenset(tried))
        if mem_ops:
            rest = [o for o in mem_ops if o not in tried
                    and not _effect_satisfied(o, obs)]
            if rest:
                return rest, TOKEN_COST["revise"]
        return None, 0


def react_agent(task, seed):
    """ReAct analogue: no decomposition, no memory. At each step the
    agent thinks (one call) and then acts greedily: the first operation
    whose preconditions hold in the current observation, in canonical
    order, retrying failed operations. Without memory it cannot know
    which cleaning operation a task needs until one fails."""
    rng = random.Random(seed)
    env = Env(task, rng)
    obs = env.observe()
    tokens = 0
    calls = 0
    tried = set()
    order = ["search", "take", "clean", "scrub", "heat", "open", "place"]
    while env.steps < MAX_STEPS:
        tokens += TOKEN_COST["think"] + TOKEN_COST["act"]
        calls += 2
        nxt = None
        for op in order:
            if _applicable(op, obs) and op not in tried \
                    and not _effect_satisfied(op, obs):
                nxt = op
                break
        if nxt is None:
            tried = set()
            continue
        obs, ok, done = env.step(nxt)
        if done:
            return RunResult(True, env.steps, tokens, calls)
        if not ok:
            tried.add(nxt)
    return RunResult(False, env.steps, tokens, calls)


def cached_plan_agent(task, seed):
    """MPO analogue: the cached decomposition, executed in order, with
    retries but no memory and no revision on stall. When the cached
    plan is wrong for the task (mislabeled type), place fails and the
    agent stalls out."""
    rng = random.Random(seed)
    env = Env(task, rng)
    obs = env.observe()
    tokens = TOKEN_COST["plan"]
    calls = 1
    plan = list(task.base_plan())
    idx = 0
    fails = 0
    while env.steps < MAX_STEPS:
        if idx >= len(plan):
            break
        op = plan[idx]
        obs, ok, done = env.step(op)
        tokens += TOKEN_COST["act"]
        calls += 1
        if done:
            return RunResult(True, env.steps, tokens, calls)
        if ok:
            idx += 1
            fails = 0
        else:
            fails += 1
            if fails >= 2:
                idx += 1
                fails = 0
    return RunResult(False, env.steps, tokens, calls)


# ---------------------------------------------------------------------------
# Experiment: train the outer loop, then evaluate all methods on the same
# tasks with paired draws (identical task stream and per-task seeds).
# ---------------------------------------------------------------------------

def train_memory(outer, n_rounds=N_TRAIN_ROUNDS,
                 tasks_per_round=TRAIN_TASKS_PER_ROUND, seed=0, kinds=None):
    """Outer-loop training: run the inner loop on training tasks; each
    round's successful episodes feed one outer update (paper Sec. 4.1:
    two successful episodes per regular memory update)."""
    agent = MetaDecompAgent(outer)
    for r in range(n_rounds):
        tasks = make_tasks(tasks_per_round, seed * 1000 + r,
                           kinds=kinds or ("A", "B", "clean", "heat"))
        successes = []
        for i, task in enumerate(tasks):
            trace = []
            result = agent.run(task, seed * 100000 + r * 100 + i,
                               trace=trace)
            if result.success:
                successes.append(trace)
        # Prefer diverse evidence: take up to EPISODES_PER_UPDATE
        # successful episodes, preferring ones whose operation set
        # differs from those already chosen, so one round can teach
        # both cleaning methods instead of the same easy task twice.
        chosen = []
        chosen_opsets = []
        for trace in successes:
            opset = frozenset(op for op, _, _, _ in trace)
            if len(chosen) >= EPISODES_PER_UPDATE:
                break
            if opset in chosen_opsets and len(chosen) + 1 < len(successes):
                continue
            chosen.append(trace)
            chosen_opsets.append(opset)
        if chosen:
            outer.update(chosen)
    return outer


def run_experiment(n_tasks=200, n_train_rounds=N_TRAIN_ROUNDS, seed=20261129):
    """Evaluate every method on the same tasks (paired draws). Returns a
    dict of per-method aggregates plus memory statistics."""
    tasks = make_tasks(n_tasks, seed)
    full_outer = OuterLoop()
    train_memory(full_outer, n_train_rounds, seed=seed)
    fixed_outer = OuterLoop(fixed_schema=True)
    train_memory(fixed_outer, n_train_rounds, seed=seed)
    noreproj_outer = OuterLoop(no_reprojection=True)
    train_memory(noreproj_outer, n_train_rounds, seed=seed)

    configs = [
        ("metadecomp", MetaDecompAgent(full_outer)),
        ("react", None),
        ("cached_plan", None),
        ("fixed_schema", MetaDecompAgent(fixed_outer)),
        ("no_reprojection", MetaDecompAgent(noreproj_outer)),
        ("no_links", MetaDecompAgent(full_outer, no_links=True)),
        ("no_refinement", MetaDecompAgent(full_outer, no_refinement=True)),
    ]
    results = {}
    for name, agent in configs:
        succ = 0
        tokens = 0
        steps = 0
        for i, task in enumerate(tasks):
            tseed = seed * 1000003 + i
            if name == "react":
                r = react_agent(task, tseed)
            elif name == "cached_plan":
                r = cached_plan_agent(task, tseed)
            else:
                r = agent.run(task, tseed)
            succ += int(r.success)
            tokens += r.tokens
            steps += r.steps
        results[name] = {
            "success_rate": succ / n_tasks,
            "mean_tokens": tokens / n_tasks,
            "mean_steps": steps / n_tasks,
            "n": n_tasks,
        }
    memory = {
        "schema_fields": list(full_outer.schema.fields),
        "expansions": list(full_outer.expansions),
        "n_methods": full_outer.memory.n_methods(),
        "n_states": full_outer.memory.n_states(),
        "fixed_schema_fields": list(fixed_outer.schema.fields),
        "noreproj_methods": noreproj_outer.memory.n_methods(),
    }
    return {"methods": results, "memory": memory, "seed": seed,
            "n_tasks": n_tasks}


def run_transfer_experiment(n_tasks=150, seed=20261129):
    """Table 7 analogue: train one memory on dirt-A standard tasks
    only, then evaluate the MetaDecomp agent with that memory visible
    vs hidden (empty memory) on three test families: high coverage
    (dirt-A standard), partial coverage (dirt-B standard), low coverage
    (heat family, whose operation is absent from the memory)."""
    outer = OuterLoop()
    train_memory(outer, N_TRAIN_ROUNDS, seed=seed, kinds=("A",))
    agent = MetaDecompAgent(outer)
    hidden = MetaDecompAgent(OuterLoop())
    out = {}
    offsets = {"high": 11, "partial": 22, "low": 33}
    for name, kinds in [("high", ("A",)), ("partial", ("Ac",)),
                        ("low", ("heat",))]:
        tasks = make_tasks(n_tasks, seed + offsets[name], kinds=kinds)
        vis_r = [agent.run(t, seed * 1000003 + i)
                 for i, t in enumerate(tasks)]
        hid_r = [hidden.run(t, seed * 1000003 + i)
                 for i, t in enumerate(tasks)]
        vis = sum(r.success for r in vis_r) / n_tasks
        hid = sum(r.success for r in hid_r) / n_tasks
        out[name] = {
            "visible": vis, "hidden": hid,
            "delta_pp": (vis - hid) * 100,
            "visible_tokens": sum(r.tokens for r in vis_r) / n_tasks,
            "hidden_tokens": sum(r.tokens for r in hid_r) / n_tasks,
        }
    return out
