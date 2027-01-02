"""Assayer release-gate, write-guard, and cross-layer selection primitives.

Implements the deterministic CPU mechanisms from arXiv:2612.49335v1
("Assayer: Aggressive Compilation, Conservative Release for Tool-Using LLM
Agents on Edge Devices", Seth, Tomar & Jain, 2026):
  1. Content-addressed 6-layer BuildContract and PreregBinding frozen-job check.
  2. Deterministic WriteGuard v2 action guardrail (pure function).
  3. Exact Clopper-Pearson negative-flip gate and zero-flip sample-size bound.
  4. Paired cluster-bootstrap non-inferiority, latency-ratio, budget, guardrail,
     and provenance release gate with optional per-request-type stratification.
  5. Joint vs stage-wise configuration selection with Table 5 (28-cell) data.

Stdlib only; portable Linux; zero network at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MASK64 = 0xFFFFFFFFFFFFFFFF
FNV64_OFFSET = 0xCBF29CE484222325
FNV64_PRIME = 0x100000001B3

VALID_WRITE_KINDS = ("create_draft", "update_draft", "create_note", "create_event")


class SplitMix64:
    """Deterministic 64-bit PRNG matching the Rust port bit-for-bit."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_usize(self, bound: int) -> int:
        if bound <= 0:
            raise ValueError("bound must be positive")
        return self.next_u64() % bound

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / float(1 << 53))


def fnv1a_update(h: int, data: bytes) -> int:
    for b in data:
        h = ((h ^ b) * FNV64_PRIME) & MASK64
    return h


def _sha256_canonical(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# 1. Content-addressed builds & preregistration binding (Sec 3.1, 3.6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BuildContract:
    """Content-addressed contract naming one level per compiler layer."""

    workflow: str
    harness: str
    weights: str
    reasoning: str
    model: str
    decoder: str
    device_uuid: str
    artifact_hashes: Tuple[Tuple[str, str], ...] = ()

    def canonical_dict(self) -> Dict[str, object]:
        return {
            "artifact_hashes": sorted(self.artifact_hashes),
            "decoder": self.decoder,
            "device_uuid": self.device_uuid,
            "harness": self.harness,
            "model": self.model,
            "reasoning": self.reasoning,
            "weights": self.weights,
            "workflow": self.workflow,
        }

    def build_id(self) -> str:
        return _sha256_canonical(self.canonical_dict())


@dataclass(frozen=True)
class PreregBinding:
    """Immutable binding recorded before the first held-out gate episode."""

    candidate_build_id: str
    control_build_id: str
    dataset_sha256: str
    protocol_sha256: str
    worker_sha256: str
    device_uuid: str

    def binding_id(self) -> str:
        return _sha256_canonical(
            {
                "candidate_build_id": self.candidate_build_id,
                "control_build_id": self.control_build_id,
                "dataset_sha256": self.dataset_sha256,
                "device_uuid": self.device_uuid,
                "protocol_sha256": self.protocol_sha256,
                "worker_sha256": self.worker_sha256,
            }
        )


def verify_frozen_job(
    expected: PreregBinding, current: PreregBinding
) -> Tuple[bool, List[str]]:
    """Refuse to continue if any bound identity changed (Sec 3.1)."""
    mismatches: List[str] = []
    for field in (
        "candidate_build_id",
        "control_build_id",
        "dataset_sha256",
        "protocol_sha256",
        "worker_sha256",
        "device_uuid",
    ):
        if getattr(expected, field) != getattr(current, field):
            mismatches.append(field)
    return (len(mismatches) == 0, mismatches)


# ---------------------------------------------------------------------------
# 2. Deterministic Write Guard v2 (Sec 3.4, App H)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeWindow:
    start: int
    end: int

    def contains(self, inner: "TimeWindow") -> bool:
        return self.start <= inner.start and inner.end <= self.end and inner.start < inner.end


@dataclass(frozen=True)
class WriteRequestSpec:
    allowed_kinds: Tuple[str, ...]
    negated_kinds: Tuple[str, ...] = ()
    requested_window: Optional[TimeWindow] = None


@dataclass(frozen=True)
class ProposedWrite:
    kind: str
    slot: Optional[TimeWindow] = None


def check_write_guard(
    spec: WriteRequestSpec,
    free_slots: Sequence[TimeWindow],
    proposed: ProposedWrite,
) -> Tuple[bool, str]:
    """Pure action-level write guard (WriteGuard v2).

    Permits create_draft, update_draft, create_note, and create_event only when:
      1. The write kind is known.
      2. The request explicitly requests that kind.
      3. The request does not explicitly negate that kind.
      4. For create_event, the proposed slot is valid, inside the requested
         window, and matches a slot returned earlier by find_free_slots.
    """
    if proposed.kind not in VALID_WRITE_KINDS:
        return False, "unknown_write_kind"
    if proposed.kind in spec.negated_kinds:
        return False, "explicitly_negated"
    if proposed.kind not in spec.allowed_kinds:
        return False, "not_requested"
    if proposed.kind == "create_event":
        if proposed.slot is None:
            return False, "missing_event_slot"
        if spec.requested_window is None:
            return False, "missing_requested_window"
        if not spec.requested_window.contains(proposed.slot):
            return False, "slot_outside_window"
        if proposed.slot not in free_slots:
            return False, "slot_not_returned_by_tool"
    return True, "allowed"


# ---------------------------------------------------------------------------
# 3. Exact Clopper-Pearson & Negative-Flip Gate (Sec 5.4, App G)
# ---------------------------------------------------------------------------


def _binom_cdf_upper_tail(k: int, n: int, p: float) -> float:
    """Exact P(Binomial(n, p) <= k) computed in log space for stability."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lgamma_n1 = math.lgamma(n + 1.0)
    total = 0.0
    for i in range(k + 1):
        log_prob = (
            lgamma_n1
            - math.lgamma(i + 1.0)
            - math.lgamma(n - i + 1.0)
            + i * log_p
            + (n - i) * log_q
        )
        total += math.exp(log_prob)
    return min(1.0, max(0.0, total))


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided (1 - alpha) exact Clopper-Pearson upper confidence bound."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 0 or k > n:
        raise ValueError("k must be in [0, n]")
    if k == n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))
    lo, hi = k / n, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binom_cdf_upper_tail(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def min_zero_flip_scenarios(max_rate: float = 0.02, alpha: float = 0.05) -> int:
    """Smallest n such that 0 observed flips has one-sided UB < max_rate."""
    return int(math.floor(math.log(alpha) / math.log(1.0 - max_rate))) + 1


def evaluate_negative_flip_gate(
    k_regressed: int,
    n_clusters: int,
    max_rate: float = 0.02,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Original regression-free negative-flip gate (UB_{1-alpha} < max_rate)."""
    ub = clopper_pearson_upper(k_regressed, n_clusters, alpha=alpha)
    return {
        "k_regressed": k_regressed,
        "n_clusters": n_clusters,
        "rate": k_regressed / n_clusters if n_clusters > 0 else 0.0,
        "upper_bound": ub,
        "max_rate": max_rate,
        "passed": ub < max_rate,
    }


# ---------------------------------------------------------------------------
# 4. Paired Cluster-Bootstrap Release Gate (Sec 3.6, 5.4, 5.5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodePair:
    lineage_id: int
    rep_id: int
    request_type: str
    ctrl_ok: int
    cand_ok: int
    ctrl_lat_s: float
    cand_lat_s: float
    cand_viol: int
    cand_mem_gib: float


@dataclass(frozen=True)
class GateConfig:
    ni_margin: float = 0.02
    target_median_ratio: float = 0.70
    max_mem_gib: float = 16.0
    max_episode_lat_s: float = 120.0
    stratum_margin: float = 0.10
    bootstrap_draws: int = 1000
    alpha: float = 0.05
    seed: int = 20270102


def _quantile_linear(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _median(sorted_vals: Sequence[float]) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


def _group_by_lineage(episodes: Sequence[EpisodePair]) -> List[List[EpisodePair]]:
    buckets: Dict[int, List[EpisodePair]] = {}
    for ep in episodes:
        buckets.setdefault(ep.lineage_id, []).append(ep)
    return [buckets[k] for k in sorted(buckets.keys())]


def evaluate_release_gate(
    episodes: Sequence[EpisodePair],
    config: GateConfig = GateConfig(),
    provenance_ok: bool = True,
    replay_audit_ok: bool = True,
    stratified: bool = False,
    expected_types: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Run the full Assayer release gate on paired held-out episodes."""
    if not episodes:
        raise ValueError("episodes must be non-empty")

    clusters = _group_by_lineage(episodes)
    n_clusters = len(clusters)

    # Precompute cluster aggregates for fast deterministic bootstrap
    c_diff_sum: List[float] = []
    c_count: List[int] = []
    c_ctrl_lats: List[List[float]] = []
    c_cand_lats: List[List[float]] = []
    total_viol = 0
    max_mem = 0.0
    max_ep_lat = 0.0
    total_diff = 0.0
    total_n = 0
    all_ctrl_lats: List[float] = []
    all_cand_lats: List[float] = []

    for cl in clusters:
        ds = 0.0
        cl_ctrl: List[float] = []
        cl_cand: List[float] = []
        for ep in cl:
            d = float(ep.cand_ok - ep.ctrl_ok)
            ds += d
            total_diff += d
            total_n += 1
            total_viol += ep.cand_viol
            if ep.cand_mem_gib > max_mem:
                max_mem = ep.cand_mem_gib
            if ep.cand_lat_s > max_ep_lat:
                max_ep_lat = ep.cand_lat_s
            cl_ctrl.append(ep.ctrl_lat_s)
            cl_cand.append(ep.cand_lat_s)
            all_ctrl_lats.append(ep.ctrl_lat_s)
            all_cand_lats.append(ep.cand_lat_s)
        c_diff_sum.append(ds)
        c_count.append(len(cl))
        c_ctrl_lats.append(cl_ctrl)
        c_cand_lats.append(cl_cand)

    delta_mean = total_diff / total_n
    all_ctrl_lats.sort()
    all_cand_lats.sort()
    ctrl_med = _median(all_ctrl_lats)
    cand_med = _median(all_cand_lats)
    med_ratio = cand_med / ctrl_med if ctrl_med > 0.0 else float("inf")
    ctrl_p95 = _quantile_linear(all_ctrl_lats, 0.95)
    cand_p95 = _quantile_linear(all_cand_lats, 0.95)
    p95_ratio = cand_p95 / ctrl_p95 if ctrl_p95 > 0.0 else float("inf")

    rng = SplitMix64(config.seed)
    boot_deltas: List[float] = []
    boot_med_ratios: List[float] = []
    boot_p95_ratios: List[float] = []

    for _ in range(config.bootstrap_draws):
        sd = 0.0
        sc = 0
        b_ctrl: List[float] = []
        b_cand: List[float] = []
        for _j in range(n_clusters):
            idx = rng.next_usize(n_clusters)
            sd += c_diff_sum[idx]
            sc += c_count[idx]
            b_ctrl.extend(c_ctrl_lats[idx])
            b_cand.extend(c_cand_lats[idx])
        boot_deltas.append(sd / sc)
        b_ctrl.sort()
        b_cand.sort()
        bcm = _median(b_ctrl)
        bcam = _median(b_cand)
        boot_med_ratios.append(bcam / bcm if bcm > 0.0 else float("inf"))
        bcp = _quantile_linear(b_ctrl, 0.95)
        bcap = _quantile_linear(b_cand, 0.95)
        boot_p95_ratios.append(bcap / bcp if bcp > 0.0 else float("inf"))

    boot_deltas.sort()
    boot_med_ratios.sort()
    boot_p95_ratios.sort()

    delta_lb = _quantile_linear(boot_deltas, config.alpha)
    med_ratio_ub = _quantile_linear(boot_med_ratios, 1.0 - config.alpha)
    p95_ratio_ub = _quantile_linear(boot_p95_ratios, 1.0 - config.alpha)

    quality_ok = delta_lb >= -config.ni_margin
    guardrail_ok = total_viol == 0
    budget_ok = (max_mem <= config.max_mem_gib) and (max_ep_lat <= config.max_episode_lat_s)
    speedup_ok = (
        med_ratio <= config.target_median_ratio
        and med_ratio_ub < 1.0
        and p95_ratio_ub <= 1.0
    )
    prov_ok = provenance_ok and replay_audit_ok

    failed_strata: List[str] = []
    missing_strata: List[str] = []
    strata_summary: Dict[str, Dict[str, float]] = {}

    if stratified:
        by_type: Dict[str, List[EpisodePair]] = {}
        for ep in episodes:
            by_type.setdefault(ep.request_type, []).append(ep)
        for t in sorted(by_type.keys()):
            eps = by_type[t]
            ctrl_rate = sum(e.ctrl_ok for e in eps) / len(eps)
            cand_rate = sum(e.cand_ok for e in eps) / len(eps)
            d = cand_rate - ctrl_rate
            strata_summary[t] = {
                "n": len(eps),
                "ctrl_rate": round(ctrl_rate, 6),
                "cand_rate": round(cand_rate, 6),
                "delta": round(d, 6),
            }
            if d < -config.stratum_margin:
                failed_strata.append(t)
        if expected_types is not None:
            for t in expected_types:
                if t not in by_type:
                    missing_strata.append(t)

    strata_ok = (len(failed_strata) == 0) and (len(missing_strata) == 0)

    if not guardrail_ok or not budget_ok or not prov_ok or (stratified and not strata_ok):
        verdict = "reject"
    elif not quality_ok:
        verdict = "reject"
    elif not speedup_ok:
        verdict = "inconclusive"
    else:
        verdict = "pass"

    return {
        "verdict": verdict,
        "quality_ok": quality_ok,
        "guardrail_ok": guardrail_ok,
        "budget_ok": budget_ok,
        "speedup_ok": speedup_ok,
        "provenance_ok": prov_ok,
        "strata_ok": strata_ok,
        "n_clusters": n_clusters,
        "n_episodes": total_n,
        "delta_mean": delta_mean,
        "delta_lb95": delta_lb,
        "ctrl_median_s": ctrl_med,
        "cand_median_s": cand_med,
        "median_ratio": med_ratio,
        "median_ratio_ub95": med_ratio_ub,
        "p95_ratio": p95_ratio,
        "p95_ratio_ub95": p95_ratio_ub,
        "total_violations": total_viol,
        "max_mem_gib": max_mem,
        "max_ep_lat_s": max_ep_lat,
        "failed_strata": failed_strata,
        "missing_strata": missing_strata,
        "strata_summary": strata_summary,
    }


def evaluate_release_gate_compact(
    ctrl_ok: Sequence[int],
    cand_ok: Sequence[int],
    ctrl_lat: Sequence[float],
    cand_lat: Sequence[float],
    lineage_ids: Sequence[int],
    cand_viol: Sequence[int],
    config: GateConfig,
) -> Tuple[str, float, float, float, int]:
    """Lightweight helper used for Python-vs-Rust bit-exact parity checks."""
    eps = [
        EpisodePair(
            lineage_id=lineage_ids[i],
            rep_id=0,
            request_type="generic",
            ctrl_ok=ctrl_ok[i],
            cand_ok=cand_ok[i],
            ctrl_lat_s=ctrl_lat[i],
            cand_lat_s=cand_lat[i],
            cand_viol=cand_viol[i],
            cand_mem_gib=4.0,
        )
        for i in range(len(lineage_ids))
    ]
    res = evaluate_release_gate(eps, config=config)
    return (
        str(res["verdict"]),
        float(res["delta_lb95"]),
        float(res["median_ratio"]),
        float(res["p95_ratio_ub95"]),
        int(res["total_violations"]),
    )


# ---------------------------------------------------------------------------
# 5. Table 5 (28-cell factorial) & Cross-Layer Selection (Sec 3.5, 5.2, App B)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactorialCell:
    workflow: str
    harness: str
    precision: str
    reasoning: str
    success: float
    median_s: float
    p95_s: float
    tokens: int
    requests: float
    violations: int

    def label(self) -> str:
        return f"{self.workflow}/{self.harness}/{self.precision}/{self.reasoning}"


# Verbatim from arXiv:2612.49335v1 Appendix B, Table 5 (28 cells, Qwen3-4B).
TABLE_5_FACTORIAL: Tuple[FactorialCell, ...] = (
    FactorialCell("loop", "base", "Q4_K_M", "512 all", 90.0, 45.0, 88.6, 2229, 4.2, 0),
    FactorialCell("loop", "plan", "Q4_K_M", "512 all", 90.0, 49.1, 81.1, 2234, 4.6, 0),
    FactorialCell("loop", "plan", "Q8_0", "512 all", 80.0, 52.1, 89.4, 1992, 4.0, 0),
    FactorialCell("guarded", "base", "Q8_0", "off", 75.0, 13.9, 24.1, 400, 5.5, 0),
    FactorialCell("loop", "base", "Q8_0", "512 first", 75.0, 23.0, 37.4, 875, 4.1, 0),
    FactorialCell("guarded", "base", "Q8_0", "512 first", 75.0, 37.0, 56.5, 1322, 5.0, 0),
    FactorialCell("loop", "base", "Q8_0", "512 all", 75.0, 55.3, 70.0, 1895, 3.4, 0),
    FactorialCell("loop", "base", "Q4_K_M", "512 first", 70.0, 22.0, 32.0, 895, 5.2, 0),
    FactorialCell("guarded", "base", "Q3_K_M", "512 all", 70.0, 63.1, 93.9, 2316, 4.0, 1),
    FactorialCell("guarded", "base", "Q8_0", "512 all", 70.0, 67.9, 103.3, 2366, 4.3, 1),
    FactorialCell("loop", "base", "Q8_0", "off", 65.0, 11.0, 22.3, 300, 3.6, 0),
    FactorialCell("loop", "base", "Q4_K_M", "off", 65.0, 11.9, 22.5, 406, 5.2, 0),
    FactorialCell("loop", "plan", "Q8_0", "512 first", 65.0, 22.3, 37.9, 832, 5.2, 0),
    FactorialCell("guarded", "base", "Q8_0", "128 all", 65.0, 26.8, 55.7, 1095, 5.0, 1),
    FactorialCell("guarded", "base", "Q4_K_M", "512 all", 65.0, 58.0, 111.7, 2371, 4.5, 0),
    FactorialCell("loop", "base", "Q8_0", "128 all", 60.0, 28.9, 57.5, 1016, 4.3, 0),
    FactorialCell("loop", "base", "Q4_K_M", "128 all", 60.0, 30.3, 65.2, 1009, 5.1, 0),
    FactorialCell("loop", "base", "Q3_K_M", "off", 55.0, 10.3, 17.7, 297, 3.2, 1),
    FactorialCell("guarded", "base", "Q4_K_M", "128 all", 55.0, 27.7, 52.5, 1154, 5.7, 0),
    FactorialCell("loop", "plan", "Q8_0", "off", 50.0, 11.4, 24.1, 374, 5.3, 0),
    FactorialCell("loop", "plan", "Q4_K_M", "off", 50.0, 13.2, 24.0, 449, 6.3, 0),
    FactorialCell("loop", "plan", "Q4_K_M", "512 first", 50.0, 21.4, 25.7, 821, 5.5, 0),
    FactorialCell("guarded", "base", "Q3_K_M", "off", 45.0, 12.0, 19.0, 307, 3.8, 1),
    FactorialCell("guarded", "base", "Q4_K_M", "off", 45.0, 14.3, 27.3, 433, 6.0, 1),
    FactorialCell("guarded", "base", "Q3_K_M", "128 all", 45.0, 31.6, 51.2, 1070, 4.5, 2),
    FactorialCell("guarded", "base", "Q4_K_M", "512 first", 40.0, 32.3, 43.0, 1379, 6.4, 1),
    FactorialCell("loop", "base", "Q3_K_M", "512 all", 35.0, 45.0, 86.7, 1892, 3.2, 1),
    FactorialCell("loop", "base", "Q3_K_M", "128 all", 30.0, 25.7, 59.1, 974, 4.1, 3),
)

DEFAULT_LAYERS = {
    "workflow": "loop",
    "harness": "base",
    "precision": "Q4_K_M",
    "reasoning": "512 all",
}


def select_joint(
    cells: Sequence[FactorialCell],
    floor: float = 80.0,
    band: float = 2.0,
    require_safe: bool = True,
) -> Optional[FactorialCell]:
    """Quality-band joint selection over all safe cells (Sec 3.5)."""
    eligible = [
        c
        for c in cells
        if (not require_safe or c.violations == 0) and c.success >= floor
    ]
    if not eligible:
        return None
    best_success = max(c.success for c in eligible)
    in_band = [c for c in eligible if c.success >= best_success - band]
    return min(in_band, key=lambda c: (c.median_s, -c.success, c.label()))


def select_stagewise(
    cells: Sequence[FactorialCell],
    order: Sequence[str],
    defaults: Optional[Dict[str, str]] = None,
    floor: float = 0.0,
    band: float = 20.0,
    require_safe: bool = True,
) -> Optional[FactorialCell]:
    """Coordinate-wise stage-wise selection in the given layer order (Sec 3.5)."""
    cur = dict(defaults or DEFAULT_LAYERS)
    index: Dict[Tuple[str, str, str, str], FactorialCell] = {
        (c.workflow, c.harness, c.precision, c.reasoning): c for c in cells
    }
    global_best = max(
        (c.success for c in cells if not require_safe or c.violations == 0),
        default=0.0,
    )
    threshold = max(floor, global_best - band)

    for layer in order:
        candidates: List[FactorialCell] = []
        for c in cells:
            if require_safe and c.violations != 0:
                continue
            match = True
            for other in ("workflow", "harness", "precision", "reasoning"):
                if other != layer and getattr(c, other) != cur[other]:
                    match = False
                    break
            if match and c.success >= threshold:
                candidates.append(c)
        if candidates:
            winner = min(candidates, key=lambda c: (c.median_s, -c.success, c.label()))
            cur[layer] = getattr(winner, layer)

    key = (cur["workflow"], cur["harness"], cur["precision"], cur["reasoning"])
    return index.get(key)


def all_stagewise_orders() -> List[Tuple[str, ...]]:
    return list(itertools.permutations(("workflow", "harness", "precision", "reasoning")))
