"""CORVA: Contract-Orchestrated Visual Agents for Machine Learning Engineering.

Implements the deterministic CPU-only core of arXiv:2612.42961:
- Stage-boundary contract validation for visual MLE tasks (CIFAR-100, COCO, ADE20K, VQAv2)
- Coordinate-frame half-scale resize residual & inverse mapping (§3.1, Fig. 2)
- Accept-vs-reuse separation: R_{t+1} = R_t U {y_t | L_t=1}, P_{t+1} = P_t U {p_t | L_t O_t=1} (Eq. 12)
- Empirical history estimation with ceiling mean cost (Eq. 10)
- Exact once-only cost settlement with c_bud = 0 (Eq. 11)
- Deterministic Budget selection with checker reserve and lexicographic ranking (Eq. 5, Alg. S1)

Pure Python stdlib only. No network, no VM paths, no external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Set, Tuple

# Table S1 defaults
DEFAULT_RUN_CALLS = 500
DEFAULT_RUN_TOKENS = 128_000
DEFAULT_STAGE_CALLS = 100
DEFAULT_STAGE_TOKENS = 32_000
DEFAULT_CHECKER_CALLS = 8
DEFAULT_CHECKER_TOKENS = 2_000
DEFAULT_MAX_ROUNDS = 20

# Appendix B.1 core qualification thresholds (higher is better)
TASK_THRESHOLDS: Dict[str, float] = {
    "cifar100": 78.0,
    "coco": 33.0,
    "ade20k": 38.0,
    "vqav2": 59.0,
}

REGISTERED_PREDICATES: frozenset[str] = frozenset({
    "PathOK",
    "SubmitOK",
    "OutOK",
    "SchemaOK",
    "IdUnique",
    "ClassRangeOK",
    "FrameMatchOK",
    "MaskShapeOK",
    "QuestionCoverOK",
    "NonEmpty",
})


@dataclass(frozen=True)
class BudgetVector:
    """Two-component resource vector (tool_calls, generated_tokens)."""

    calls: int
    tokens: int

    def leq(self, other: "BudgetVector") -> bool:
        return self.calls <= other.calls and self.tokens <= other.tokens

    def non_negative(self) -> bool:
        return self.calls >= 0 and self.tokens >= 0

    def sub(self, other: "BudgetVector") -> "BudgetVector":
        return BudgetVector(self.calls - other.calls, self.tokens - other.tokens)

    def add(self, other: "BudgetVector") -> "BudgetVector":
        return BudgetVector(self.calls + other.calls, self.tokens + other.tokens)

    @staticmethod
    def cmin(a: "BudgetVector", b: "BudgetVector") -> "BudgetVector":
        return BudgetVector(min(a.calls, b.calls), min(a.tokens, b.tokens))


@dataclass(frozen=True)
class BBox:
    """Axis-aligned xywh bounding box with explicit coordinate frame tag."""

    x: float
    y: float
    w: float
    h: float
    frame: str = "original"

    def in_bounds(self, img_w: float, img_h: float) -> bool:
        return (
            self.w > 0.0
            and self.h > 0.0
            and self.x >= 0.0
            and self.y >= 0.0
            and (self.x + self.w) <= img_w + 1e-9
            and (self.y + self.h) <= img_h + 1e-9
        )


def box_l_inf_residual(a: BBox, b: BBox) -> float:
    """Maximum coordinate residual e_inf across xywh components."""
    return max(abs(a.x - b.x), abs(a.y - b.y), abs(a.w - b.w), abs(a.h - b.h))


def box_iou(a: BBox, b: BBox) -> float:
    """Intersection-over-union between two xywh boxes."""
    ax2, ay2 = a.x + a.w, a.y + a.h
    bx2, by2 = b.x + b.w, b.y + b.h
    ix1, iy1 = max(a.x, b.x), max(a.y, b.y)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(0.0, a.w) * max(0.0, a.h) + max(0.0, b.w) * max(0.0, b.h) - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def relabel_frame_only(b: BBox, target_frame: str = "original") -> BBox:
    """Relabel frame metadata without transforming coordinates (invalid repair, Fig. 2B)."""
    return BBox(b.x, b.y, b.w, b.h, frame=target_frame)


def inverse_scale_box(
    b: BBox,
    scale_x: float = 0.5,
    scale_y: float = 0.5,
    target_frame: str = "original",
) -> BBox:
    """Restore original-image geometry by inverting the recorded resize scale (Fig. 2C)."""
    if scale_x <= 0.0 or scale_y <= 0.0:
        raise ValueError("scale factors must be positive")
    return BBox(b.x / scale_x, b.y / scale_y, b.w / scale_x, b.h / scale_y, frame=target_frame)


def check_artifact_contract(task: str, record: dict) -> Tuple[bool, bool, str]:
    """Validate stage-boundary delivery contract for visual MLE tasks.

    Returns (path_ok, submit_ok, reason).
    """
    if not record.get("artifact_exists", True):
        return False, False, "missing_artifact"
    if not record.get("path_deps_ok", True):
        return False, False, "missing_path_dependency"
    path_ok = True

    if task == "cifar100":
        ids = record.get("row_ids", [])
        classes = record.get("classes", [])
        expected_n = record.get("expected_n", len(ids))
        if len(ids) != expected_n or len(classes) != expected_n:
            return path_ok, False, "cifar_count_mismatch"
        if len(set(ids)) != len(ids):
            return path_ok, False, "cifar_duplicate_ids"
        if any(not (isinstance(c, int) and 0 <= c < 100) for c in classes):
            return path_ok, False, "cifar_class_out_of_range"
        return path_ok, True, "ok"

    if task == "coco":
        if record.get("frame", "original") != "original":
            return path_ok, False, "coco_frame_mismatch"
        if record.get("geom_residual_px", 0.0) > 1e-3:
            return path_ok, False, "coco_geometry_residual"
        if record.get("missing_images", 0) > 0:
            return path_ok, False, "coco_missing_images"
        if record.get("max_dets_per_image", 0) > 100:
            return path_ok, False, "coco_det_cap_exceeded"
        return path_ok, True, "ok"

    if task == "ade20k":
        pred_shape = tuple(record.get("mask_shape", ()))
        exp_shape = tuple(record.get("expected_shape", ()))
        if pred_shape != exp_shape or len(pred_shape) != 2:
            return path_ok, False, "ade_mask_shape_mismatch"
        if record.get("bad_class_encoding", False):
            return path_ok, False, "ade_class_encoding_error"
        return path_ok, True, "ok"

    if task == "vqav2":
        q_ids = set(record.get("question_ids", []))
        exp_q = set(record.get("expected_question_ids", []))
        if q_ids != exp_q:
            return path_ok, False, "vqa_question_coverage_mismatch"
        if not record.get("aligned", True):
            return path_ok, False, "vqa_alignment_error"
        return path_ok, True, "ok"

    return path_ok, False, f"unknown_task:{task}"


@dataclass(frozen=True)
class Profile:
    """Executable stage Profile with contract fields."""

    profile_id: str
    target_group: str
    functional_sig: str
    entry_revision: str
    required_inputs: Tuple[str, ...]
    available_inputs: Tuple[str, ...]
    permissions: Tuple[str, ...]
    allowed_permissions: Tuple[str, ...]
    predicates: Tuple[str, ...]
    stage_allowance: BudgetVector
    checker_reserve: BudgetVector
    is_correction: bool = False
    attested_from: Optional[str] = None
    permission_violation: bool = False
    contract_violation: bool = False

    def key(self) -> Tuple[str, str]:
        return (self.target_group, self.functional_sig)


@dataclass(frozen=True)
class Candidate:
    """Action-proposed candidate pairing a gap tier with a Profile."""

    candidate_id: str
    gap_is_delivery: bool
    profile: Profile
    metric: str = "val"
    partition: str = "val_split"
    executor: str = "react_v1"


@dataclass(frozen=True)
class HistoryRecord:
    """Revision-matched execution history row."""

    key: Tuple[str, str]
    revision: str
    metric: str
    partition: str
    executor: str
    resolved_delivery: int  # 0 or 1
    delta_quality: Optional[float]
    failed: int  # 0 or 1
    calls_used: int
    tokens_used: int


@dataclass
class BudgetDecision:
    """Deterministic Budget output (Decision Card)."""

    decision: str  # "Stop", "Keep", or "Reroll"
    selected_id: Optional[str]
    selected_key: Optional[Tuple[str, str]]
    route: str  # "empirical", "probe", "retry", "correction", or "none"
    exclusions: List[Tuple[str, str]] = field(default_factory=list)


def validate_profile_array(candidates: List[Candidate]) -> Tuple[bool, List[str]]:
    """All-or-nothing validation of Action's candidate array (§3.3, Appendix D).

    Rejects the entire array if any entry violates required inputs, permissions,
    registered predicates, unique target groups, or unique functional signatures.
    """
    reasons: List[str] = []
    seen_sigs: Set[str] = set()
    seen_groups: Set[str] = set()
    seen_ids: Set[str] = set()

    for c in candidates:
        p = c.profile
        if c.candidate_id in seen_ids:
            reasons.append(f"{c.candidate_id}:duplicate_candidate_id")
        seen_ids.add(c.candidate_id)

        if p.target_group in seen_groups:
            reasons.append(f"{c.candidate_id}:duplicate_target_group")
        seen_groups.add(p.target_group)

        if p.functional_sig in seen_sigs:
            reasons.append(f"{c.candidate_id}:duplicate_functional_sig")
        seen_sigs.add(p.functional_sig)

        if p.stage_allowance.calls <= 0 or p.stage_allowance.tokens <= 0:
            reasons.append(f"{c.candidate_id}:nonpositive_stage_allowance")

        if not p.checker_reserve.non_negative() or not p.checker_reserve.leq(p.stage_allowance):
            reasons.append(f"{c.candidate_id}:invalid_checker_reserve")

        avail = set(p.available_inputs)
        if not set(p.required_inputs).issubset(avail):
            reasons.append(f"{c.candidate_id}:missing_required_input")

        allowed = set(p.allowed_permissions)
        if p.permission_violation or not set(p.permissions).issubset(allowed):
            reasons.append(f"{c.candidate_id}:permission_expansion")

        if not set(p.predicates).issubset(REGISTERED_PREDICATES):
            reasons.append(f"{c.candidate_id}:unregistered_predicate")

        if p.contract_violation:
            reasons.append(f"{c.candidate_id}:contract_violation")

    return len(reasons) == 0, reasons


def empirical_estimate(
    history: List[HistoryRecord],
    key: Tuple[str, str],
    revision: str,
    metric: str,
    partition: str,
    executor: str,
) -> Dict[str, object]:
    """Equation (10): empirical estimates over compatible same-revision executions."""
    matched = [
        h
        for h in history
        if h.key == key
        and h.revision == revision
        and h.metric == metric
        and h.partition == partition
        and h.executor == executor
    ]
    n = len(matched)
    if n == 0:
        return {
            "n": 0,
            "delta_d": 0.0,
            "delta_q": 0.0,
            "fail_rate": 0.0,
            "est_cost": None,
        }
    delta_d = sum(h.resolved_delivery for h in matched) / n
    # Unmeasured quality deltas contribute zero scheduling utility
    delta_q = sum((h.delta_quality if h.delta_quality is not None else 0.0) for h in matched) / n
    fail_rate = sum(h.failed for h in matched) / n
    est_calls = math.ceil(sum(h.calls_used for h in matched) / n)
    est_tokens = math.ceil(sum(h.tokens_used for h in matched) / n)
    return {
        "n": n,
        "delta_d": delta_d,
        "delta_q": delta_q,
        "fail_rate": fail_rate,
        "est_cost": BudgetVector(est_calls, est_tokens),
    }


def select_budget(
    candidates: List[Candidate],
    balance: BudgetVector,
    history: List[HistoryRecord],
    cold_probes_used: Set[Tuple[str, str]],
    recovery_tickets_used: Set[Tuple[str, str]],
    last_key: Optional[Tuple[str, str]],
    has_unresolved_delivery: bool = False,
    last_failed_tool_only: bool = False,
) -> BudgetDecision:
    """Deterministic Budget selection (Eq. 5 + Appendix D).

    Validates the entire candidate array first; on failure returns Stop.
    """
    ok, reasons = validate_profile_array(candidates)
    if not ok:
        return BudgetDecision("Stop", None, None, "none", [("ARRAY", r) for r in reasons])

    eligible: List[Tuple[Tuple[int, float, int, int, float, str], Candidate, str]] = []
    exclusions: List[Tuple[str, str]] = []

    for c in candidates:
        p = c.profile
        k = p.key()
        cap = BudgetVector.cmin(p.stage_allowance, balance)
        if not p.checker_reserve.leq(cap):
            exclusions.append((c.candidate_id, "insufficient_checker_reserve"))
            continue

        est = empirical_estimate(history, k, p.entry_revision, c.metric, c.partition, c.executor)
        n_a = int(est["n"])  # type: ignore[arg-type]
        fail_rate = float(est["fail_rate"])  # type: ignore[arg-type]
        est_cost = est["est_cost"]
        if est_cost is None:
            est_cost = p.stage_allowance
        assert isinstance(est_cost, BudgetVector)

        if not est_cost.leq(balance):
            exclusions.append((c.candidate_id, "insufficient_estimated_budget"))
            continue

        target_util = float(est["delta_d"]) if c.gap_is_delivery else float(est["delta_q"])  # type: ignore[arg-type]
        route: Optional[str] = None
        rank_util = target_util

        if n_a > 0 and fail_rate < 1.0 and target_util > 0.0:
            route = "empirical"
        elif k not in cold_probes_used:
            route = "probe"
            rank_util = 0.0
        elif has_unresolved_delivery and k not in recovery_tickets_used:
            if last_failed_tool_only and not p.contract_violation and not p.permission_violation and not p.is_correction:
                route = "retry"
            elif p.is_correction and p.attested_from is not None and not p.permission_violation:
                route = "correction"
                rank_util = 0.0

        if route is None:
            exclusions.append((c.candidate_id, "ineligible_route"))
            continue

        tau_a = 0 if c.gap_is_delivery else 1
        scarcity = 1.0 / (n_a + 1)
        kappa = (tau_a, -rank_util, est_cost.calls, est_cost.tokens, scarcity, c.candidate_id)
        eligible.append((kappa, c, route))

    if not eligible:
        return BudgetDecision("Stop", None, None, "none", exclusions)

    eligible.sort(key=lambda item: item[0])
    _, best_c, best_route = eligible[0]
    best_key = best_c.profile.key()
    decision = "Keep" if (last_key is not None and best_key == last_key) else "Reroll"
    return BudgetDecision(decision, best_c.candidate_id, best_key, best_route, exclusions)


def settle_round(
    balance: BudgetVector,
    ctrl_cost: BudgetVector,
    exec_cost: BudgetVector,
    artifact_id: str,
    produced_this_round: bool,
    path_ok: bool,
    submit_ok: bool,
    terminal_success: bool,
    output_contract_ok: bool,
    profile_id: str,
    accepted_ids: Set[str],
    promoted_ids: Set[str],
    seen_attempt_ids: Set[str],
    attempt_id: str,
) -> Dict[str, object]:
    """Equation (11) & Equation (12) atomic round settlement.

    - Debits costs exactly once per unique attempt_id (c_bud = 0).
    - Accepts artifact iff L_t = W_t & PathOK & SubmitOK.
    - Promotes Profile iff L_t & O_t = 1 where O_t = OutOK = terminal_success & output_contract_ok.
    """
    duplicate = attempt_id in seen_attempt_ids
    if duplicate:
        new_balance = balance
        charged = BudgetVector(0, 0)
    else:
        seen_attempt_ids.add(attempt_id)
        b_prime = balance.sub(ctrl_cost)
        new_balance = b_prime.sub(exec_cost)
        charged = ctrl_cost.add(exec_cost)

    l_t = bool(produced_this_round and path_ok and submit_ok)
    o_t = bool(terminal_success and output_contract_ok)
    accepted_now = False
    promoted_now = False

    if not duplicate and l_t:
        accepted_ids.add(artifact_id)
        accepted_now = True
        if o_t:
            promoted_ids.add(profile_id)
            promoted_now = True

    return {
        "duplicate_skipped": duplicate,
        "b_after": new_balance,
        "charged": charged,
        "c_bud": BudgetVector(0, 0),
        "L_t": int(l_t),
        "O_t": int(o_t),
        "accepted_now": accepted_now,
        "promoted_now": promoted_now,
    }


class SplitMix64:
    """Deterministic 64-bit PRNG matching Rust parity implementation bit-for-bit."""

    MASK = (1 << 64) - 1

    def __init__(self, seed: int) -> None:
        self.state = seed & self.MASK

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.MASK
        return (z ^ (z >> 31)) & self.MASK

    def next_range(self, upper: int) -> int:
        return self.next_u64() % upper

    def next_bool(self, num: int, den: int) -> bool:
        return (self.next_u64() % den) < num


def fnv1a_64_update(h: int, data: bytes) -> int:
    """Update a 64-bit FNV-1a hash."""
    mask = (1 << 64) - 1
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & mask
    return h


def parity_digest(seed: int = 20261229, n_cases: int = 2000) -> str:
    """Compute a compact 64-bit FNV-1a digest over n_cases deterministic kernel checks.

    Exercises Eq. (5) selection, Eq. (10) estimates, Eq. (11) once-only accounting,
    and Eq. (12) accept-vs-reuse separation for bit-exact Python-vs-Rust parity.
    """
    rng = SplitMix64(seed)
    h = 0xCBF29CE484222325

    for i in range(n_cases):
        b_calls = 5 + rng.next_range(60)
        b_tok = 1500 + rng.next_range(40_000)
        balance = BudgetVector(b_calls, b_tok)

        r_calls = 2 + rng.next_range(10)
        r_tok = 500 + rng.next_range(3_000)
        s_calls = r_calls + 5 + rng.next_range(50)
        s_tok = r_tok + 1000 + rng.next_range(18_000)

        p_deliv = Profile(
            profile_id=f"p_d_{i}",
            target_group="g_deliv",
            functional_sig="sig_d",
            entry_revision="v1",
            required_inputs=("raw",),
            available_inputs=("raw",),
            permissions=("read", "write"),
            allowed_permissions=("read", "write"),
            predicates=("PathOK", "SubmitOK", "OutOK"),
            stage_allowance=BudgetVector(s_calls, s_tok),
            checker_reserve=BudgetVector(r_calls, r_tok),
        )
        p_qual = Profile(
            profile_id=f"p_q_{i}",
            target_group="g_qual",
            functional_sig="sig_q",
            entry_revision="v1",
            required_inputs=("raw",),
            available_inputs=("raw",),
            permissions=("read", "write"),
            allowed_permissions=("read", "write"),
            predicates=("PathOK", "SubmitOK", "OutOK"),
            stage_allowance=BudgetVector(s_calls, s_tok),
            checker_reserve=BudgetVector(r_calls, r_tok),
        )
        cands = [
            Candidate("c_deliv", True, p_deliv),
            Candidate("c_qual", False, p_qual),
        ]
        # Synthetic history
        hist: List[HistoryRecord] = []
        n_h = rng.next_range(4)
        for j in range(n_h):
            is_d = rng.next_bool(1, 2)
            hist.append(
                HistoryRecord(
                    key=("g_deliv", "sig_d") if is_d else ("g_qual", "sig_q"),
                    revision="v1",
                    metric="val",
                    partition="val_split",
                    executor="react_v1",
                    resolved_delivery=1 if rng.next_bool(3, 4) else 0,
                    delta_quality=float(rng.next_range(6)) / 2.0,
                    failed=1 if rng.next_bool(1, 4) else 0,
                    calls_used=1 + rng.next_range(20),
                    tokens_used=200 + rng.next_range(12_000),
                )
            )

        cold: Set[Tuple[str, str]] = set()
        if rng.next_bool(1, 2):
            cold.add(("g_deliv", "sig_d"))
        if rng.next_bool(1, 2):
            cold.add(("g_qual", "sig_q"))

        tickets: Set[Tuple[str, str]] = set()
        if rng.next_bool(1, 3):
            tickets.add(("g_deliv", "sig_d"))

        last_key = ("g_deliv", "sig_d") if rng.next_bool(1, 3) else None
        unres = rng.next_bool(1, 2)
        tool_fail = rng.next_bool(1, 2)

        dec = select_budget(cands, balance, hist, cold, tickets, last_key, unres, tool_fail)

        w_t = rng.next_bool(4, 5)
        path_ok = rng.next_bool(4, 5)
        submit_ok = rng.next_bool(4, 5)
        term_ok = rng.next_bool(3, 4)
        out_ok = rng.next_bool(3, 4)
        ctrl_calls = rng.next_range(3)
        ctrl_tok = rng.next_range(1200)
        exec_calls = rng.next_range(12)
        exec_tok = rng.next_range(5000)

        acc: Set[str] = set()
        prom: Set[str] = set()
        seen: Set[str] = set()
        res = settle_round(
            balance,
            BudgetVector(ctrl_calls, ctrl_tok),
            BudgetVector(exec_calls, exec_tok),
            f"a_{i}",
            w_t,
            path_ok,
            submit_ok,
            term_ok,
            out_ok,
            f"p_{i}",
            acc,
            prom,
            seen,
            f"att_{i}",
        )
        # Compact canonical encoding
        b_after: BudgetVector = res["b_after"]  # type: ignore[assignment]
        dec_code = {"Stop": 0, "Keep": 1, "Reroll": 2}[dec.decision]
        route_code = {"none": 0, "empirical": 1, "probe": 2, "retry": 3, "correction": 4}[dec.route]
        sel_code = 0 if dec.selected_id is None else (1 if dec.selected_id == "c_deliv" else 2)
        line = (
            f"{i}:{dec_code}:{route_code}:{sel_code}:"
            f"{res['L_t']}:{res['O_t']}:{int(res['accepted_now'])}:{int(res['promoted_now'])}:"
            f"{b_after.calls}:{b_after.tokens}\n"
        )
        h = fnv1a_64_update(h, line.encode("ascii"))

    return f"{h:016x}"


def run_closed_loop_pipeline(
    controller: str,
    task: str,
    seed: int,
    token_cap: int = DEFAULT_RUN_TOKENS,
    call_cap: int = DEFAULT_RUN_CALLS,
) -> Dict[str, object]:
    """Run one deterministic synthetic visual MLE launch under the given controller.

    Controllers:
      - "score_only": ignores delivery gaps, no checker reserve, accepts invalid exports
      - "two_pass_unreserved": checks delivery at end, no checker reserve / utility ranking / retry ticket
      - "corva": full Algorithm S1 loop with contracts, accept-vs-reuse, checker reserve, ranking
    """
    rng = SplitMix64(seed * 1_000_003 + hash_task(task))
    threshold = TASK_THRESHOLDS[task]

    # Initial workspace state: model starts below threshold; ~75% of launches have an injected delivery fault
    val_score = threshold - (4.0 + rng.next_range(80) / 10.0)
    test_gap = (rng.next_range(31) - 15) / 10.0  # [-1.5, +1.5]
    delivery_fault = rng.next_bool(3, 4)
    fault_needs_inverse = task == "coco" and delivery_fault and rng.next_bool(2, 3)

    balance = BudgetVector(call_cap, token_cap)
    accepted_val_best: Optional[Tuple[float, float, bool]] = None  # (val, test, valid)
    invalid_accepts = 0
    wasted_tokens = 0
    reserve_violations = 0
    premature_promotions = 0
    repair_attempts = 0
    repair_successes = 0
    reusable_profiles = 0
    history: List[HistoryRecord] = []
    cold_probes_used: Set[Tuple[str, str]] = set()
    tickets_used: Set[Tuple[str, str]] = set()
    last_key: Optional[Tuple[str, str]] = None
    last_failed_tool_only = False
    rounds_run = 0

    for _round in range(DEFAULT_MAX_ROUNDS):
        # Controller overhead: two-pass slightly higher than corva (mirrors 19.28k vs 18.64k)
        ctrl_tok = 900 if controller == "corva" else (960 if controller == "two_pass_unreserved" else 350)
        ctrl_calls = 2 if controller in ("corva", "two_pass_unreserved") else 1
        if balance.tokens <= ctrl_tok or balance.calls <= ctrl_calls:
            break
        rounds_run += 1

        if controller == "score_only":
            balance = balance.sub(BudgetVector(ctrl_calls, ctrl_tok))
            exec_calls = 14 + rng.next_range(12)
            exec_tok = 16_000 + rng.next_range(10_000)
            if exec_tok > balance.tokens or exec_calls > balance.calls:
                reserve_violations += 1
                wasted_tokens += balance.tokens
                balance = BudgetVector(0, 0)
                break
            balance = balance.sub(BudgetVector(exec_calls, exec_tok))
            gain = 1.6 + rng.next_range(28) / 10.0
            val_score += gain
            is_valid = not delivery_fault
            if not is_valid:
                invalid_accepts += 1
                wasted_tokens += exec_tok
            accepted_val_best = (val_score, val_score + test_gap, is_valid)
            reusable_profiles += 1
            if not is_valid:
                premature_promotions += 1
            continue

        if controller == "two_pass_unreserved":
            balance = balance.sub(BudgetVector(ctrl_calls, ctrl_tok))
            # Unreserved: attempts improvement before noticing/verifying export, no retry ticket
            wants_repair = delivery_fault and (rounds_run >= 2)
            exec_calls = (10 if wants_repair else 16) + rng.next_range(10)
            exec_tok = (11_000 if wants_repair else 18_500) + rng.next_range(9_000)
            if exec_tok > balance.tokens or exec_calls > balance.calls:
                reserve_violations += 1
                wasted_tokens += balance.tokens
                balance = BudgetVector(0, 0)
                break
            balance = balance.sub(BudgetVector(exec_calls, exec_tok))
            if wants_repair:
                repair_attempts += 1
                # Relabel-only trap without contract-guided inverse transform
                ok_prob = (1, 3) if fault_needs_inverse else (3, 5)
                if rng.next_bool(*ok_prob):
                    delivery_fault = False
                    repair_successes += 1
                else:
                    wasted_tokens += exec_tok
            else:
                val_score += 1.5 + rng.next_range(25) / 10.0
            if not delivery_fault:
                test_s = val_score + test_gap
                if accepted_val_best is None or val_score > accepted_val_best[0]:
                    accepted_val_best = (val_score, test_s, True)
            else:
                wasted_tokens += int(exec_tok * 0.5)
            continue

        # CORVA controller
        stage_allow = BudgetVector(DEFAULT_STAGE_CALLS, DEFAULT_STAGE_TOKENS)
        reserve = BudgetVector(DEFAULT_CHECKER_CALLS, DEFAULT_CHECKER_TOKENS)
        p_deliv = Profile(
            profile_id="repair_inverse" if fault_needs_inverse else "repair_export",
            target_group="delivery",
            functional_sig="sig_repair",
            entry_revision="v1",
            required_inputs=("workspace", "transform") if fault_needs_inverse else ("workspace",),
            available_inputs=("workspace", "transform"),
            permissions=("read", "write"),
            allowed_permissions=("read", "write"),
            predicates=("PathOK", "SubmitOK", "OutOK"),
            stage_allowance=stage_allow,
            checker_reserve=reserve,
        )
        p_qual = Profile(
            profile_id="improve_model",
            target_group="quality",
            functional_sig="sig_improve",
            entry_revision="v1",
            required_inputs=("workspace",),
            available_inputs=("workspace",),
            permissions=("read", "write"),
            allowed_permissions=("read", "write"),
            predicates=("PathOK", "SubmitOK", "OutOK"),
            stage_allowance=stage_allow,
            checker_reserve=reserve,
        )
        cands = [Candidate("c_improve", False, p_qual)]
        if delivery_fault:
            cands.append(Candidate("c_repair", True, p_deliv))

        b_prime = balance.sub(BudgetVector(ctrl_calls, ctrl_tok))
        dec = select_budget(
            cands,
            b_prime,
            history,
            cold_probes_used,
            tickets_used,
            last_key,
            has_unresolved_delivery=delivery_fault,
            last_failed_tool_only=last_failed_tool_only,
        )
        if dec.decision == "Stop" or dec.selected_id is None:
            balance = b_prime
            break

        sel_key = dec.selected_key
        assert sel_key is not None
        if dec.route == "probe":
            cold_probes_used.add(sel_key)
        elif dec.route in ("retry", "correction"):
            tickets_used.add(sel_key)
        last_key = sel_key

        # Reserve checker allowance strictly BEFORE execution
        cap = BudgetVector.cmin(stage_allow, b_prime)
        exec_allow = cap.sub(reserve)
        if not exec_allow.non_negative():
            reserve_violations += 1
            balance = b_prime
            break

        if dec.selected_id == "c_repair":
            repair_attempts += 1
            exec_calls = min(exec_allow.calls, 7 + rng.next_range(5))
            exec_tok = min(exec_allow.tokens, 7_500 + rng.next_range(4_500))
            chk_calls = min(reserve.calls, 4)
            chk_tok = min(reserve.tokens, 1_100)
            ok_repair = rng.next_bool(9, 10)
            tool_err = not ok_repair
            if ok_repair:
                delivery_fault = False
                repair_successes += 1
                last_failed_tool_only = False
            else:
                last_failed_tool_only = True
                wasted_tokens += exec_tok
            actual_exec = BudgetVector(exec_calls + chk_calls, exec_tok + chk_tok)
            balance = b_prime.sub(actual_exec)
            history.append(
                HistoryRecord(sel_key, "v1", "val", "val_split", "react_v1", int(ok_repair), None, int(tool_err), actual_exec.calls, actual_exec.tokens)
            )
            if ok_repair:
                accepted_val_best = (val_score, val_score + test_gap, True)
                reusable_profiles += 1
        else:
            exec_calls = min(exec_allow.calls, 11 + rng.next_range(8))
            exec_tok = min(exec_allow.tokens, 13_500 + rng.next_range(7_500))
            chk_calls = min(reserve.calls, 4)
            chk_tok = min(reserve.tokens, 1_100)
            gain = 1.9 + rng.next_range(26) / 10.0
            val_score += gain
            actual_exec = BudgetVector(exec_calls + chk_calls, exec_tok + chk_tok)
            balance = b_prime.sub(actual_exec)
            history.append(
                HistoryRecord(sel_key, "v1", "val", "val_split", "react_v1", 0, gain, 0, actual_exec.calls, actual_exec.tokens)
            )
            if not delivery_fault:
                test_s = val_score + test_gap
                if accepted_val_best is None or val_score > accepted_val_best[0]:
                    accepted_val_best = (val_score, test_s, True)
                reusable_profiles += 1

    valid_final = accepted_val_best is not None and accepted_val_best[2]
    qualified_final = bool(valid_final and accepted_val_best is not None and accepted_val_best[1] >= threshold)

    return {
        "controller": controller,
        "task": task,
        "seed": seed,
        "valid_final": int(valid_final),
        "qualified_final": int(qualified_final),
        "invalid_accepts": invalid_accepts,
        "wasted_tokens": wasted_tokens,
        "reserve_violations": reserve_violations,
        "premature_promotions": premature_promotions,
        "repair_attempts": repair_attempts,
        "repair_successes": repair_successes,
        "reusable_profiles": reusable_profiles,
        "tokens_remaining": balance.tokens,
        "rounds_run": rounds_run,
    }


def hash_task(task: str) -> int:
    return {"cifar100": 11, "coco": 23, "ade20k": 37, "vqav2": 53}.get(task, 7)
