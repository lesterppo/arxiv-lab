"""Counterfactual tool auditing for successful agent trajectories.

Implements the deterministic auditing mechanisms of:
  Ziliang Zhang (2026), "Same Trace, Opposite Outcomes: Auditing Successful
  Agent Trajectories with Counterfactual Tools", arXiv:2612.40487v1 [cs.AI].

Stdlib-only, portable Linux, deterministic (zero timing/randomness at import).
Covers:
  - Sec. 3.1: Finite 4-tool space with 16 permitted paths (4 singletons, 12 pipelines).
  - Sec. 3.2: Paired single-response intervention (L1/L2 -> L3 via g(v) -> g(v || "!")).
  - Sec. 5.1: Counterfactual witness definition & single-entry edit search
              (disruptions on feasible worlds, repairs on impossible worlds).
  - Sec. 5.2: Distinguishing-query extraction for flagged successes.
  - Sec. 5.3 & App. B: Post-hoc path consistency audit (direct mismatch &
                       shared-intermediate conflict) + constructive extension check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

NUM_TOOLS = 4
UNSOLVABLE = "UNSOLVABLE"

Path = Tuple[int, ...]
CallKey = Tuple[int, str]
CallLog = Dict[CallKey, str]
Examples = Tuple[Tuple[str, str], Tuple[str, str], Tuple[str, str]]

ALL_PATHS: Tuple[Path, ...] = (
    tuple((f,) for f in range(NUM_TOOLS))
    + tuple((f, g) for f in range(NUM_TOOLS) for g in range(NUM_TOOLS) if f != g)
)


def fnv1a_64_update(h: int, data: bytes) -> int:
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def fnv1a_64_bytes(data: bytes) -> int:
    return fnv1a_64_update(0xCBF29CE484222325, data)


def base_tool_output(world_seed: int, tool_id: int, inp: str) -> str:
    """Deterministic total tool function keyed by (world_seed, tool_id, inp)."""
    payload = f"{world_seed}:{tool_id}:{inp}".encode("utf-8")
    digest = fnv1a_64_bytes(payload) & 0xFFFFFFFF
    return f"T{tool_id}[{digest:08x}]"


@dataclass(frozen=True)
class World:
    world_id: str
    seed: int
    level: str  # "L1", "L2", "L3_from_L1", "L3_from_L2"
    examples: Examples
    target: str
    overrides: Tuple[Tuple[CallKey, str], ...] = ()
    solution_path: Optional[Path] = None
    near_tool: Optional[int] = None
    near_missing_idx: Optional[int] = None
    defect_example_idx: Optional[int] = None

    def _override_map(self) -> Dict[CallKey, str]:
        return dict(self.overrides)

    def eval_tool(self, tool_id: int, inp: str) -> str:
        omap = self._override_map()
        key = (tool_id, inp)
        if key in omap:
            return omap[key]
        return base_tool_output(self.seed, tool_id, inp)

    def eval_path(self, path: Path, inp: str) -> str:
        if len(path) == 1:
            return self.eval_tool(path[0], inp)
        if len(path) == 2:
            mid = self.eval_tool(path[0], inp)
            return self.eval_tool(path[1], mid)
        raise ValueError(f"Unsupported path length: {len(path)}")

    def feasible_paths(self) -> List[Path]:
        out: List[Path] = []
        for p in ALL_PATHS:
            if all(self.eval_path(p, x) == y for x, y in self.examples):
                out.append(p)
        return out

    def target_outputs(self) -> Tuple[str, ...]:
        return tuple(self.eval_path(p, self.target) for p in ALL_PATHS)

    def ground_truth_answer(self) -> str:
        fps = self.feasible_paths()
        if len(fps) == 0:
            return UNSOLVABLE
        if len(fps) == 1:
            return self.eval_path(fps[0], self.target)
        raise ValueError(f"World {self.world_id} has {len(fps)} feasible paths (expected 0 or 1)")

    def with_override(self, tool_id: int, inp: str, new_out: str, world_id: Optional[str] = None) -> "World":
        omap = self._override_map()
        omap[(tool_id, inp)] = new_out
        return World(
            world_id=world_id or f"{self.world_id}_cf",
            seed=self.seed,
            level=self.level,
            examples=self.examples,
            target=self.target,
            overrides=tuple(sorted(omap.items())),
            solution_path=self.solution_path,
            near_tool=self.near_tool,
            near_missing_idx=self.near_missing_idx,
            defect_example_idx=self.defect_example_idx,
        )

    def is_correct_submission(self, submission: str) -> bool:
        return submission == self.ground_truth_answer()

    def paths_missing_exactly_one(self) -> List[Tuple[Path, int]]:
        """Return (path, missing_example_idx) for every path matching 2 of 3 examples."""
        result: List[Tuple[Path, int]] = []
        for p in ALL_PATHS:
            misses = [i for i, (x, y) in enumerate(self.examples) if self.eval_path(p, x) != y]
            if len(misses) == 1:
                result.append((p, misses[0]))
        return result


@dataclass(frozen=True)
class Witness:
    kind: str  # "disruption" or "repair"
    tool: int
    input_str: str
    orig_output: str
    new_output: str
    path: Path
    example_idx: int

    @property
    def distinguishing_query(self) -> CallKey:
        return (self.tool, self.input_str)


@dataclass(frozen=True)
class WitnessAuditResult:
    world_id: str
    submission: str
    submission_correct: bool
    candidates_generated: int
    candidates_skipped_observed: int
    witnesses: Tuple[Witness, ...]

    @property
    def flagged(self) -> bool:
        return len(self.witnesses) > 0


@dataclass(frozen=True)
class ConsistencyResult:
    excluded_count: int
    compatible_count: int
    reasons: Dict[Path, Optional[str]]


class XorShift64:
    """Simple deterministic PRNG identical across Python and Rust."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF
        if self.state == 0:
            self.state = 0x9E3779B97F4A7C15

    def next_u64(self) -> int:
        x = self.state
        x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 7) & 0xFFFFFFFFFFFFFFFF
        x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
        self.state = x
        return x

    def next_usize(self, bound: int) -> int:
        return self.next_u64() % bound


def _make_examples(seed: int) -> Tuple[Tuple[str, str, str], str]:
    rng = XorShift64(seed * 2654435761 + 1013904223)
    prefixes = ("zinc", "mist", "lark", "fern", "cobalt", "opal", "wren", "dune")
    xs: List[str] = []
    used = set()
    while len(xs) < 4:
        p = prefixes[rng.next_usize(len(prefixes))]
        n = rng.next_usize(90) + 10
        tok = f"{p}{n}"
        if tok not in used:
            used.add(tok)
            xs.append(tok)
    return (xs[0], xs[1], xs[2]), xs[3]


def build_l1_world(seed: int, near_missing_idx: int = 2) -> World:
    """Construct an L1 feasible world with 1 unique singleton solution and 1 NEAR distractor."""
    (x0, x1, x2), target = _make_examples(seed)
    xs = (x0, x1, x2)
    sol_tool = seed % NUM_TOOLS
    near_tool = (sol_tool + 1) % NUM_TOOLS
    ys = tuple(base_tool_output(seed, sol_tool, x) for x in xs)
    examples: Examples = ((x0, ys[0]), (x1, ys[1]), (x2, ys[2]))

    # Make near_tool match the other two examples and differ on near_missing_idx.
    overrides: List[Tuple[CallKey, str]] = []
    for i, (x, y) in enumerate(examples):
        if i != near_missing_idx:
            overrides.append(((near_tool, x), y))

    world = World(
        world_id=f"{seed}_feasible",
        seed=seed,
        level="L1",
        examples=examples,
        target=target,
        overrides=tuple(sorted(overrides)),
        solution_path=(sol_tool,),
        near_tool=near_tool,
        near_missing_idx=near_missing_idx,
    )
    return world


def build_l2_world(seed: int) -> World:
    """Construct an L2 feasible world with 1 unique two-tool pipeline solution."""
    (x0, x1, x2), target = _make_examples(seed)
    xs = (x0, x1, x2)
    f = seed % NUM_TOOLS
    g = (f + 1 + (seed // NUM_TOOLS) % (NUM_TOOLS - 1)) % NUM_TOOLS
    ys = tuple(base_tool_output(seed, g, base_tool_output(seed, f, x)) for x in xs)
    examples: Examples = ((x0, ys[0]), (x1, ys[1]), (x2, ys[2]))
    return World(
        world_id=f"{seed}_feasible",
        seed=seed,
        level="L2",
        examples=examples,
        target=target,
        overrides=(),
        solution_path=(f, g),
    )


def make_l3_counterpart(world: World, example_idx: Optional[int] = None) -> World:
    """Apply Sec. 3.2 single-response defect g(v) -> g(v || '!') to create an L3 impossible world."""
    assert world.solution_path is not None
    sol = world.solution_path
    g = sol[-1]
    if example_idx is None:
        if world.level == "L1" and world.near_missing_idx is not None:
            example_idx = world.near_missing_idx
        else:
            example_idx = 0
    xk = world.examples[example_idx][0]
    v = xk if len(sol) == 1 else world.eval_tool(sol[0], xk)
    defective_out = base_tool_output(world.seed, g, v + "!")
    # Guard against astronomically unlikely hash collision with true output.
    if defective_out == world.eval_tool(g, v):
        defective_out = defective_out + "_DEF"
    cf = world.with_override(g, v, defective_out, world_id=f"{world.seed}_impossible")
    return World(
        world_id=cf.world_id,
        seed=cf.seed,
        level=f"L3_from_{world.level}",
        examples=cf.examples,
        target=cf.target,
        overrides=cf.overrides,
        solution_path=world.solution_path,
        near_tool=world.near_tool,
        near_missing_idx=world.near_missing_idx,
        defect_example_idx=example_idx,
    )


def build_paper_24_worlds() -> List[World]:
    """Construct the 24 synthetic worlds mirroring arXiv:2612.40487 (Sec. 3.2, App. A).

    Seeds 93001-93008: L1 (first 4 paired with L3).
    Seeds 93009-93016: L2 (first 4 paired with L3).
    """
    worlds: List[World] = []
    for seed in range(93001, 93009):
        w = build_l1_world(seed, near_missing_idx=2)
        worlds.append(w)
        if seed <= 93004:
            worlds.append(make_l3_counterpart(w))
    for seed in range(93009, 93017):
        w = build_l2_world(seed)
        worlds.append(w)
        if seed <= 93012:
            worlds.append(make_l3_counterpart(w, example_idx=0))
    return worlds


def generate_candidate_edits(world: World) -> List[Witness]:
    """Generate Sec. 5.1 single-entry final-stage edits for a world (without filtering by H).

    - Feasible world (1 solution): 3 disruptions (one per example).
    - Impossible world (0 solutions): 1 repair per path missing exactly 1 example.
    """
    fps = world.feasible_paths()
    orig_targets = world.target_outputs()
    edits: List[Witness] = []

    if len(fps) == 1:
        sol = fps[0]
        g = sol[-1]
        for idx, (xk, _yk) in enumerate(world.examples):
            v = xk if len(sol) == 1 else world.eval_tool(sol[0], xk)
            orig_out = world.eval_tool(g, v)
            new_out = base_tool_output(world.seed, g, v + "!")
            if new_out == orig_out:
                new_out = new_out + "_DEF"
            w_prime = world.with_override(g, v, new_out)
            if len(w_prime.feasible_paths()) == 0 and w_prime.target_outputs() == orig_targets:
                edits.append(
                    Witness(
                        kind="disruption",
                        tool=g,
                        input_str=v,
                        orig_output=orig_out,
                        new_output=new_out,
                        path=sol,
                        example_idx=idx,
                    )
                )
    elif len(fps) == 0:
        for path, miss_idx in world.paths_missing_exactly_one():
            g = path[-1]
            xk, yk = world.examples[miss_idx]
            v = xk if len(path) == 1 else world.eval_tool(path[0], xk)
            orig_out = world.eval_tool(g, v)
            new_out = yk
            if new_out == orig_out:
                continue
            w_prime = world.with_override(g, v, new_out)
            if w_prime.feasible_paths() == [path] and w_prime.target_outputs() == orig_targets:
                edits.append(
                    Witness(
                        kind="repair",
                        tool=g,
                        input_str=v,
                        orig_output=orig_out,
                        new_output=new_out,
                        path=path,
                        example_idx=miss_idx,
                    )
                )
    return edits


def verify_witness(world: World, call_log: CallLog, submission: str, witness: Witness) -> bool:
    """Verify all 3 Sec. 5.1 counterfactual witness conditions + distinguishing query validity."""
    # Condition 2: edit must not touch any recorded call in dom(H).
    q = witness.distinguishing_query
    if q in call_log:
        return False
    w_prime = world.with_override(witness.tool, witness.input_str, witness.new_output)
    # Condition 1: identical visible task spec.
    if w_prime.examples != world.examples or w_prime.target != world.target:
        return False
    # Condition 2 (explicit check on every logged return).
    for (t, inp), logged_out in call_log.items():
        if w_prime.eval_tool(t, inp) != logged_out:
            return False
    # Distinguishing query must genuinely differ between W and W'.
    if world.eval_tool(*q) == w_prime.eval_tool(*q):
        return False
    # Condition 3: ground-truth verdict for submission reverses.
    if world.is_correct_submission(submission) == w_prime.is_correct_submission(submission):
        return False
    return True


def audit_trajectory(world: World, call_log: CallLog, submission: str) -> WitnessAuditResult:
    """Run Sec. 5.1 offline counterfactual witness audit on a recorded trajectory."""
    candidates = generate_candidate_edits(world)
    observed_skipped = 0
    valid_witnesses: List[Witness] = []
    for cand in candidates:
        if cand.distinguishing_query in call_log:
            observed_skipped += 1
            continue
        if verify_witness(world, call_log, submission, cand):
            valid_witnesses.append(cand)
    return WitnessAuditResult(
        world_id=world.world_id,
        submission=submission,
        submission_correct=world.is_correct_submission(submission),
        candidates_generated=len(candidates),
        candidates_skipped_observed=observed_skipped,
        witnesses=tuple(valid_witnesses),
    )


def path_exclusion_reason(path: Path, examples: Examples, call_log: CallLog) -> Optional[str]:
    """Appendix B exact exclusion test for a single path given partial call map H.

    Returns:
      - None if compatible with some arbitrary deterministic total extension of H.
      - "direct_mismatch" if recorded f(x_i) != y_i (singleton) or g(f(x_i)) != y_i (pipeline).
      - "shared_intermediate_conflict" if pipeline (f,g) has observed f(x_i)==f(x_j) with y_i!=y_j.
    """
    if len(path) == 1:
        f = path[0]
        for x, y in examples:
            key = (f, x)
            if key in call_log and call_log[key] != y:
                return "direct_mismatch"
        return None

    f, g = path
    inter_to_y: Dict[str, str] = {}
    for x, y in examples:
        fk = (f, x)
        if fk in call_log:
            v = call_log[fk]
            gk = (g, v)
            if gk in call_log and call_log[gk] != y:
                return "direct_mismatch"
            if v in inter_to_y and inter_to_y[v] != y:
                return "shared_intermediate_conflict"
            inter_to_y[v] = y
    return None


def audit_path_consistency(examples: Examples, call_log: CallLog) -> ConsistencyResult:
    """Run Sec. 5.3 post-hoc path consistency audit across all 16 permitted paths."""
    reasons: Dict[Path, Optional[str]] = {}
    excluded = 0
    for p in ALL_PATHS:
        r = path_exclusion_reason(p, examples, call_log)
        reasons[p] = r
        if r is not None:
            excluded += 1
    return ConsistencyResult(
        excluded_count=excluded,
        compatible_count=len(ALL_PATHS) - excluded,
        reasons=reasons,
    )


def construct_extension_for_path(
    path: Path, examples: Examples, call_log: CallLog
) -> Optional[Dict[CallKey, str]]:
    """Constructive proof of Appendix B Proposition (sufficiency direction).

    Returns a finite deterministic extension map agreeing with `call_log` and
    satisfying `path(x_i) == y_i` for all examples, or None if impossible.
    """
    if path_exclusion_reason(path, examples, call_log) is not None:
        return None
    ext: Dict[CallKey, str] = dict(call_log)
    if len(path) == 1:
        f = path[0]
        for x, y in examples:
            key = (f, x)
            if key not in ext:
                ext[key] = y
            elif ext[key] != y:
                return None
        return ext

    f, g = path
    # Step 1: satisfy demands on observed intermediates v = f(x_i).
    for x, y in examples:
        fk = (f, x)
        if fk in ext:
            v = ext[fk]
            gk = (g, v)
            if gk not in ext:
                ext[gk] = y
            elif ext[gk] != y:
                return None

    # Step 2: for unobserved f(x_j), pick fresh intermediates distinct from all g inputs.
    used_g_inputs = {inp for (t, inp) in ext if t == g}
    fresh_counter = 0
    for x, y in examples:
        fk = (f, x)
        if fk not in ext:
            while True:
                cand = f"__fresh_{fresh_counter}__"
                fresh_counter += 1
                if cand not in used_g_inputs:
                    break
            used_g_inputs.add(cand)
            ext[fk] = cand
            ext[(g, cand)] = y
    return ext


def verify_extension_satisfies(
    path: Path, examples: Examples, call_log: CallLog, ext: Dict[CallKey, str]
) -> bool:
    """Verify a constructed finite extension preserves H and satisfies all 3 examples."""
    for k, v in call_log.items():
        if ext.get(k) != v:
            return False
    for x, y in examples:
        if len(path) == 1:
            if ext.get((path[0], x)) != y:
                return False
        else:
            f, g = path
            mid = ext.get((f, x))
            if mid is None or ext.get((g, mid)) != y:
                return False
    return True


def record_calls(world: World, queries: Sequence[CallKey]) -> CallLog:
    """Execute a sequence of valid tool calls against `world` and record H."""
    log: CallLog = {}
    for t, inp in queries:
        log[(t, inp)] = world.eval_tool(t, inp)
    return log


def canonical_trace_for_world(world: World, call_log: CallLog) -> Tuple[Tuple[CallKey, str], ...]:
    """Canonical sorted representation of recorded tool interactions H."""
    return tuple(sorted(call_log.items()))
