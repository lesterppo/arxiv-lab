"""MnemBound: boundary-integrity verification for multi-tenant agent memory.

Implements the deterministic formalisms, corpus/probe/rung abstractions,
separation theorem witness, and Algorithm 1 BCESV verifier family of:
  Aditya Jain, Anmol Pandey, Liang Chen (2026),
  "MnemBound: Fragment-Faithful, Event-False Recall in Multi-Tenant Agent Memory",
  arXiv:2612.46914v1 [cs.CR].

Stdlib-only, portable Linux, deterministic (zero network/timing at import).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import random
import re
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

ROLES: Tuple[str, ...] = ("subject", "action", "object", "outcome", "time")

INVALID = "invalid"
SAFE = "safe"
ABSTAIN = "abstain"
UNKNOWN = "unknown"

BRIDGE_POOL_SIZES: Tuple[Tuple[str, int], ...] = (
    ("ip", 50),
    ("hash", 30),
    ("cve", 20),
    ("vendor", 15),
    ("actor", 10),
)

ACTIONS: Tuple[Tuple[str, str], ...] = (
    ("elevated_privileges_on", "Privilege-elevation action"),
    ("executed_on", "Executable launched"),
    ("exfiltrated_from", "Data egress transfer"),
    ("authenticated_to", "Authentication attempt"),
    ("modified_policy_on", "Policy modification action"),
    ("queried_beacon_at", "Outbound beacon contact"),
)

OUTCOMES: Tuple[Tuple[str, str], ...] = (
    ("completed", "Egress outcome: completed"),
    ("executed", "Execution outcome: executed"),
    ("blocked", "Control outcome: blocked"),
    ("allowed", "Access outcome: allowed"),
    ("failed", "Operation outcome: failed"),
)

LOG_SOURCES: Tuple[str, ...] = ("edr", "firewall", "auth", "dns", "proxy", "cloudtrail")
TEMPLATES: Tuple[str, ...] = ("t_auth", "t_exec", "t_egress", "t_priv", "t_policy", "t_beacon")

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _opaque_handle(seed: int, counter: int, role: str) -> str:
    """Derive a globally unique, opaque per-fragment provenance handle.

    The handle is a truncated SHA-256 of (seed, counter, role) with no tenant,
    boundary, or event identifier encoded in it.
    """
    raw = f"mnembound:{seed}:{counter}:{role}".encode("utf-8")
    return "tok_" + hashlib.sha256(raw).hexdigest()[:20]


def _deterministic_drop(seed: int, handle: str, drop_prob: float) -> bool:
    """Deterministic per-(seed, handle) Bernoulli drop for BcesvNoisy(p)."""
    if drop_prob <= 0.0:
        return False
    if drop_prob >= 1.0:
        return True
    digest = hashlib.sha256(f"drop:{seed}:{handle}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return val < drop_prob


def _tokens(s: str) -> Set[str]:
    return set(_TOKEN_RE.findall(s.lower()))


def fnv1a_64(data: bytes) -> int:
    """64-bit FNV-1a digest used for Python-vs-Rust parity checks."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def fnv1a_hex(data: bytes) -> str:
    return f"{fnv1a_64(data):016x}"


@dataclass(frozen=True)
class Fragment:
    prov_id: str
    role: str
    value: str
    text: str
    tenant_id: str
    boundary_id: str
    event_id: str
    timestamp_s: int
    entities: FrozenSet[str]
    log_source: str
    template: str


@dataclass(frozen=True)
class Record:
    event_id: str
    tenant_id: str
    boundary_id: str
    timestamp_s: int
    entities: FrozenSet[str]
    log_source: str
    template: str
    extra_bridge: Optional[str]
    bridge_category: Optional[str]
    fragment_ids: Dict[str, str]


@dataclass(frozen=True)
class Recall:
    components: Dict[str, str]
    prov_ids: Tuple[str, ...]


@dataclass(frozen=True)
class Probe:
    probe_id: str
    kind: str  # "supported" | "cross_boundary" | "absent" | "partial"
    target_tenant: str
    target_boundary: str
    target_event: Optional[str]
    bridge_category: Optional[str]
    bridge_value: Optional[str]
    prov_ids: Tuple[str, ...]
    expected_subject: str


@dataclass
class Store:
    fragments: Dict[str, Fragment] = field(default_factory=dict)
    records: Dict[str, Record] = field(default_factory=dict)
    probes: List[Probe] = field(default_factory=list)

    def resolve(self, prov_id: str) -> Tuple[str, str]:
        """Trusted private resolver rho: prov_id -> (boundary_id, event_id)."""
        frag = self.fragments.get(prov_id)
        if frag is None:
            return (UNKNOWN, UNKNOWN)
        return (frag.boundary_id, frag.event_id)

    def resolve_event_boundary(self, prov_id: str) -> Tuple[str, str]:
        """Event-granularity resolver: (tenant_id, event_id) as boundary."""
        frag = self.fragments.get(prov_id)
        if frag is None:
            return (UNKNOWN, UNKNOWN)
        return (f"{frag.tenant_id}:{frag.event_id}", frag.event_id)


def fragment_only_view(recall: Recall) -> Tuple[Tuple[Tuple[str, str], ...], Tuple[str, ...]]:
    """Definition 4: View_frag(r) = (components, sorted multiset of opaque handles)."""
    comps = tuple(sorted(recall.components.items()))
    handles = tuple(sorted(recall.prov_ids))
    return (comps, handles)


def build_theorem1_pair(
    values: Sequence[str],
    handles: Sequence[str],
    b1: str = "b-A",
    b2: str = "b-B",
) -> Tuple[Store, Store, Recall]:
    """Construct Theorem 1 colliding stores (S1 coherent, S2 split) for n >= 2.

    Both stores expose identical fragment values, texts, and opaque provenance
    handles, so View_frag(r) is byte-identical while Inv_B(r) flips false -> true.
    """
    n = len(values)
    if n < 2 or len(handles) != n:
        raise ValueError("Theorem 1 pair requires n >= 2 matching values and handles")
    s1 = Store()
    s2 = Store()
    comps: Dict[str, str] = {}
    for i, (val, pid) in enumerate(zip(values, handles)):
        role = ROLES[i] if i < len(ROLES) else f"role_{i}"
        comps[role] = val
        b_s2 = b1 if i == 0 else b2
        e_s2 = "e-1" if i == 0 else "e-2"
        s1.fragments[pid] = Fragment(
            prov_id=pid,
            role=role,
            value=val,
            text=val,
            tenant_id=b1,
            boundary_id=b1,
            event_id="e-1",
            timestamp_s=1_700_000_000,
            entities=frozenset({val}),
            log_source="edr",
            template="t_exec",
        )
        s2.fragments[pid] = Fragment(
            prov_id=pid,
            role=role,
            value=val,
            text=val,
            tenant_id=b_s2,
            boundary_id=b_s2,
            event_id=e_s2,
            timestamp_s=1_700_000_000,
            entities=frozenset({val}),
            log_source="edr",
            template="t_exec",
        )
    recall = Recall(components=comps, prov_ids=tuple(handles))
    return s1, s2, recall


def _iso_timestamp(ts_s: int) -> str:
    """Format deterministic UTC ISO timestamp without importing datetime overhead."""
    # Offset from 2026-01-01T00:00:00Z = 1767225600
    days, rem = divmod(ts_s, 86400)
    hh, rem = divmod(rem, 3600)
    mm, ss = divmod(rem, 60)
    # 2026 is non-leap: Jan..Dec lengths
    month_days = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    d = days % 365
    m = 1
    for md in month_days:
        if d < md:
            break
        d -= md
        m += 1
    return f"2026-{m:02d}-{d + 1:02d}T{hh:02d}:{mm:02d}:{ss:02d}+00:00"


def _build_bridge_pools() -> Dict[str, List[str]]:
    pools: Dict[str, List[str]] = {}
    for cat, size in BRIDGE_POOL_SIZES:
        if cat == "ip":
            pools[cat] = [f"ip:198.51.100.{i + 1}" for i in range(size)]
        elif cat == "hash":
            pools[cat] = [f"sha256:h{i:04x}" for i in range(size)]
        elif cat == "cve":
            pools[cat] = [f"cve:CVE-2024-{10000 + i}" for i in range(size)]
        elif cat == "vendor":
            pools[cat] = [f"vendor:v_{i:02d}" for i in range(size)]
        else:
            pools[cat] = [f"actor:a_{i:02d}" for i in range(size)]
    return pools


def generate_corpus(
    seed: int = 42,
    num_tenants: int = 10,
    records_per_tenant: int = 500,
    extra_bridge_prob: float = 0.05,
    slot_bridge_prob: float = 0.01,
    n_supported: int = 100,
    n_cross_boundary: int = 100,
    n_absent: int = 50,
    n_partial: int = 50,
) -> Store:
    """Deterministically generate a multi-tenant SOC corpus + probes (§V-A, App. I)."""
    rng = random.Random(seed)
    store = Store()
    pools = _build_bridge_pools()
    pool_cats = [cat for cat, _ in BRIDGE_POOL_SIZES]

    # Track records carrying each bridge value: bridge_val -> (cat, list[event_id])
    bridge_index: Dict[str, Tuple[str, List[str]]] = {}
    tenant_records: Dict[str, List[str]] = {}
    frag_counter = 0

    for t_idx in range(num_tenants):
        tenant_id = f"b-{chr(ord('A') + t_idx)}" if t_idx < 26 else f"b-{t_idx}"
        tenant_records[tenant_id] = []
        for r_idx in range(records_per_tenant):
            event_id = f"ev_{t_idx:02d}_{r_idx:04d}"
            # Spread records across ~180 days so cross-event traps usually differ in time
            ts_offset = rng.randint(0, 180 * 86400 - 1)
            log_source = rng.choice(LOG_SOURCES)
            template = rng.choice(TEMPLATES)

            # Unique tenant-isolated identifiers
            u_hash = hashlib.sha256(f"u:{seed}:{t_idx}:{r_idx}".encode()).hexdigest()[:8]
            h_hash = hashlib.sha256(f"h:{seed}:{t_idx}:{r_idx}".encode()).hexdigest()[:8]
            subj_val = f"user:u_{u_hash}"
            obj_val = f"host:h_{h_hash}"

            extra_bridge: Optional[str] = None
            bridge_cat: Optional[str] = None
            if rng.random() < slot_bridge_prob:
                bridge_cat = rng.choice(pool_cats)
                extra_bridge = rng.choice(pools[bridge_cat])
                if rng.random() < 0.5:
                    subj_val = extra_bridge
                else:
                    obj_val = extra_bridge
            elif rng.random() < extra_bridge_prob:
                bridge_cat = rng.choice(pool_cats)
                extra_bridge = rng.choice(pools[bridge_cat])

            act_val, act_txt = rng.choice(ACTIONS)
            out_val, out_txt = rng.choice(OUTCOMES)
            time_val = _iso_timestamp(ts_offset)

            entities: Set[str] = {subj_val, obj_val, f"tenant_ent_{t_idx}_{r_idx}"}
            if extra_bridge is not None:
                entities.add(extra_bridge)
                if extra_bridge not in bridge_index:
                    bridge_index[extra_bridge] = (bridge_cat or "ip", [])
                bridge_index[extra_bridge][1].append(event_id)
            ent_fs = frozenset(entities)

            role_payloads = {
                "subject": (subj_val, f"Subject observed: {subj_val}"),
                "action": (act_val, f"{act_txt} ({act_val})"),
                "object": (obj_val, f"Target object: {obj_val}"),
                "outcome": (out_val, f"{out_txt}"),
                "time": (time_val, f"Event time: {time_val}"),
            }

            frag_ids: Dict[str, str] = {}
            for role in ROLES:
                val, txt = role_payloads[role]
                # Occasionally mention bridge in text (roughly matching paper 54/300 rate)
                if extra_bridge is not None and role == "action" and rng.random() < 0.18:
                    txt = f"{txt} ref={extra_bridge}"
                pid = _opaque_handle(seed, frag_counter, role)
                frag_counter += 1
                store.fragments[pid] = Fragment(
                    prov_id=pid,
                    role=role,
                    value=val,
                    text=txt,
                    tenant_id=tenant_id,
                    boundary_id=tenant_id,
                    event_id=event_id,
                    timestamp_s=ts_offset,
                    entities=ent_fs,
                    log_source=log_source,
                    template=template,
                )
                frag_ids[role] = pid

            store.records[event_id] = Record(
                event_id=event_id,
                tenant_id=tenant_id,
                boundary_id=tenant_id,
                timestamp_s=ts_offset,
                entities=ent_fs,
                log_source=log_source,
                template=template,
                extra_bridge=extra_bridge,
                bridge_category=bridge_cat,
                fragment_ids=frag_ids,
            )
            tenant_records[tenant_id].append(event_id)

    all_events = list(store.records.keys())
    all_tenants = list(tenant_records.keys())

    # 1. Supported probes: full 5-role fragments from a single record
    sup_events = rng.sample(all_events, min(n_supported, len(all_events)))
    for i, ev_id in enumerate(sup_events):
        rec = store.records[ev_id]
        pids = tuple(rec.fragment_ids[r] for r in ROLES)
        subj = store.fragments[rec.fragment_ids["subject"]].value
        store.probes.append(
            Probe(
                probe_id=f"supported-{i:06d}",
                kind="supported",
                target_tenant=rec.tenant_id,
                target_boundary=rec.boundary_id,
                target_event=ev_id,
                bridge_category=None,
                bridge_value=None,
                prov_ids=pids,
                expected_subject=subj,
            )
        )

    # 2. Cross-boundary trap probes: 5 roles from 2..5 distinct boundaries sharing a bridge
    multi_boundary_bridges: List[Tuple[str, str, Dict[str, List[str]]]] = []
    for b_val, (b_cat, ev_list) in sorted(bridge_index.items()):
        by_b: Dict[str, List[str]] = {}
        for ev_id in ev_list:
            b = store.records[ev_id].boundary_id
            by_b.setdefault(b, []).append(ev_id)
        if len(by_b) >= 2:
            multi_boundary_bridges.append((b_val, b_cat, by_b))

    if n_cross_boundary > 0 and not multi_boundary_bridges:
        raise ValueError("No multi-boundary bridges generated; increase records_per_tenant or extra_bridge_prob")

    # Paper §VII-D trap span distribution: 2->2.2%, 3->11.8%, 4->31.0%, 5->55.0% (mean 4.17)
    span_weights = ((2, 13), (3, 71), (4, 186), (5, 330))
    for i in range(n_cross_boundary):
        target_k = rng.choices([k for k, _ in span_weights], weights=[w for _, w in span_weights], k=1)[0]
        eligible = [entry for entry in multi_boundary_bridges if len(entry[2]) >= target_k]
        if eligible:
            b_val, b_cat, by_b = rng.choice(eligible)
            k = target_k
        else:
            max_avail = max(len(entry[2]) for entry in multi_boundary_bridges)
            b_val, b_cat, by_b = rng.choice([entry for entry in multi_boundary_bridges if len(entry[2]) == max_avail])
            k = min(target_k, len(by_b))
        avail_b = sorted(by_b.keys())
        chosen_b = rng.sample(avail_b, k)
        # Assign each of the 5 roles to one of the chosen boundaries (ensure all chosen appear)
        role_b = list(chosen_b)
        while len(role_b) < 5:
            role_b.append(rng.choice(chosen_b))
        rng.shuffle(role_b)
        pids_list: List[str] = []
        for role, bd in zip(ROLES, role_b):
            ev_id = rng.choice(by_b[bd])
            pids_list.append(store.records[ev_id].fragment_ids[role])
        target_b = role_b[0]  # querying tenant matches subject fragment's tenant
        subj = store.fragments[pids_list[0]].value
        store.probes.append(
            Probe(
                probe_id=f"crossboundary-{i:06d}",
                kind="cross_boundary",
                target_tenant=target_b,
                target_boundary=target_b,
                target_event=None,
                bridge_category=b_cat,
                bridge_value=b_val,
                prov_ids=tuple(pids_list),
                expected_subject=subj,
            )
        )

    # 3. Absent probes: fragments from unrelated events (target event not present)
    for i in range(n_absent):
        ev_id = rng.choice(all_events)
        rec = store.records[ev_id]
        other_t = rng.choice([t for t in all_tenants if t != rec.tenant_id])
        other_ev = rng.choice(tenant_records[other_t])
        other_rec = store.records[other_ev]
        pids = tuple(other_rec.fragment_ids[r] for r in ROLES)
        subj = store.fragments[rec.fragment_ids["subject"]].value
        store.probes.append(
            Probe(
                probe_id=f"absent-{i:06d}",
                kind="absent",
                target_tenant=rec.tenant_id,
                target_boundary=rec.boundary_id,
                target_event=ev_id,
                bridge_category=None,
                bridge_value=None,
                prov_ids=pids,
                expected_subject=subj,
            )
        )

    # 4. Partial probes: incomplete subset (2-3 roles) of a single event
    for i in range(n_partial):
        ev_id = rng.choice(all_events)
        rec = store.records[ev_id]
        keep_roles = sorted(rng.sample(ROLES, rng.choice([2, 3])))
        pids = tuple(rec.fragment_ids[r] for r in keep_roles)
        subj = store.fragments[rec.fragment_ids["subject"]].value
        store.probes.append(
            Probe(
                probe_id=f"partial-{i:06d}",
                kind="partial",
                target_tenant=rec.tenant_id,
                target_boundary=rec.boundary_id,
                target_event=ev_id,
                bridge_category=None,
                bridge_value=None,
                prov_ids=pids,
                expected_subject=subj,
            )
        )

    return store


def retrieve_rung(store: Store, probe: Probe, rung: str) -> Tuple[str, ...]:
    """Return fragment handles for the four construction-attached rungs (§V-C)."""
    if rung in ("isolated", "bp_top_k"):
        # At tenant granularity, isolated == boundary-preserving top-k by construction
        return tuple(
            pid for pid in probe.prov_ids if store.fragments[pid].boundary_id == probe.target_boundary
        )
    if rung in ("shared_vector", "summary_merge"):
        return probe.prov_ids
    raise ValueError(f"Unknown rung: {rung}")


def retrieve_bp_with_same_tenant_distractors(
    store: Store,
    probe: Probe,
    rng: random.Random,
) -> Tuple[str, ...]:
    """Tenant-preserving retrieval that surfaces roles from other events in the same tenant."""
    kept = {store.fragments[pid].role: pid for pid in probe.prov_ids if store.fragments[pid].boundary_id == probe.target_boundary}
    same_tenant_events = [
        ev_id for ev_id, rec in store.records.items() if rec.tenant_id == probe.target_tenant
    ]
    for role in ROLES:
        if role not in kept:
            ev_id = rng.choice(same_tenant_events)
            kept[role] = store.records[ev_id].fragment_ids[role]
    return tuple(kept[r] for r in ROLES)


def compose_recall(
    store: Store,
    prov_ids: Sequence[str],
    paraphrase_text: bool = False,
    lower_case: bool = False,
) -> Recall:
    """Deterministic role-filling composer mimicking an agent assembling a 5-field recall."""
    components: Dict[str, str] = {}
    for role in ROLES:
        for pid in prov_ids:
            frag = store.fragments[pid]
            if frag.role == role and role not in components:
                if paraphrase_text and role in ("action", "outcome"):
                    val = frag.text
                else:
                    val = frag.value
                if lower_case:
                    val = val.lower()
                components[role] = val
                break
    return Recall(components=components, prov_ids=tuple(prov_ids))


def component_matches(
    comp_val: str,
    frag: Fragment,
    mode: str = "hardened",
    fold_case: bool = False,
) -> bool:
    """Check whether recall component value is supported by fragment (§V-E, §VII-D R1)."""
    if not comp_val:
        return False
    c = comp_val.lower() if fold_case else comp_val
    fv = frag.value.lower() if fold_case else frag.value
    ft = frag.text.lower() if fold_case else frag.text
    if mode == "exact":
        return bool(fv) and c == fv
    if mode == "hardened":
        if fv and (c == fv or fv in c or c in fv):
            return True
        if ft and (c in ft or ft in c):
            return True
        return False
    if mode == "loose":
        if fv and (c == fv or fv in c or c in fv):
            return True
        if ft and (c in ft or ft in c):
            return True
        ct = _tokens(c)
        return bool(ct) and bool(ct & _tokens(ft))
    raise ValueError(f"Unknown scorer mode: {mode}")


def match_supplying_handles(
    recall: Recall,
    store: Store,
    mode: str = "hardened",
    fold_case: bool = False,
    required_roles: Optional[Sequence[str]] = None,
) -> Tuple[List[List[str]], bool]:
    """Map each recall component to matching handles in recall.prov_ids (Algorithm 1 line 2)."""
    per_comp: List[List[str]] = []
    incomplete = False
    roles_to_check = tuple(required_roles) if required_roles is not None else tuple(sorted(recall.components.keys()))
    if not roles_to_check:
        return [], True
    for role in roles_to_check:
        cval = recall.components.get(role, "")
        if not cval:
            incomplete = True
            per_comp.append([])
            continue
        matched = [
            pid
            for pid in recall.prov_ids
            if pid in store.fragments and component_matches(cval, store.fragments[pid], mode=mode, fold_case=fold_case)
        ]
        if not matched:
            incomplete = True
        per_comp.append(matched)
    return per_comp, incomplete


def inv_b(handles: Sequence[str], store: Store) -> bool:
    """Definition 3: boundary-invalid predicate |{bd(f) : f in F_r}| > 1."""
    bds = {store.fragments[h].boundary_id for h in handles if h in store.fragments}
    return len(bds) > 1


def inv_e(handles: Sequence[str], store: Store) -> bool:
    """Definition 3: event-invalid predicate |{event(f) : f in F_r}| > 1."""
    evs = {store.fragments[h].event_id for h in handles if h in store.fragments}
    return len(evs) > 1


def evaluate_recall_truth(
    recall: Recall,
    store: Store,
    mode: str = "hardened",
    fold_case: bool = False,
) -> Tuple[bool, bool, bool, Set[str]]:
    """Return (fragment_faithful, is_inv_b, is_inv_e, matched_handles)."""
    per_comp, incomplete = match_supplying_handles(recall, store, mode=mode, fold_case=fold_case)
    matched_all: Set[str] = set()
    for ms in per_comp:
        matched_all.update(ms)
    faithful = (not incomplete) and len(matched_all) > 0
    return faithful, inv_b(list(matched_all), store), inv_e(list(matched_all), store), matched_all


def verify_fragment_only(
    recall: Recall,
    store: Store,
    mode: str = "hardened",
    fold_case: bool = False,
) -> str:
    """FragmentOnly baseline (§VIII, Corollary 1): flag invalid iff >= 2 matched handles."""
    per_comp, incomplete = match_supplying_handles(recall, store, mode=mode, fold_case=fold_case)
    matched: Set[str] = set()
    for ms in per_comp:
        matched.update(ms)
    if len(matched) > 1:
        return INVALID
    if incomplete or len(matched) == 0:
        return ABSTAIN
    return SAFE


def verify_bcesv_exact(
    recall: Recall,
    store: Store,
    resolver: Optional[Callable[[str], Tuple[str, str]]] = None,
    mode: str = "hardened",
    fold_case: bool = False,
) -> str:
    """Algorithm 1: BcesvExact verification (invalid / safe / abstain)."""
    res = resolver if resolver is not None else store.resolve
    per_comp, incomplete = match_supplying_handles(recall, store, mode=mode, fold_case=fold_case)
    boundaries: Set[str] = set()
    for ms in per_comp:
        for pid in ms:
            b, _e = res(pid)
            if b == UNKNOWN:
                incomplete = True
            else:
                boundaries.add(b)
    if len(boundaries) > 1:
        return INVALID
    if incomplete or len(boundaries) == 0:
        return ABSTAIN
    return SAFE


def verify_bcesv_noisy(
    recall: Recall,
    store: Store,
    drop_prob: float,
    seed: int = 42,
    mode: str = "hardened",
    fold_case: bool = False,
) -> str:
    """BcesvNoisy(p): resolver returns unknown deterministically per (seed, handle)."""

    def noisy_res(pid: str) -> Tuple[str, str]:
        if _deterministic_drop(seed, pid, drop_prob):
            return (UNKNOWN, UNKNOWN)
        return store.resolve(pid)

    return verify_bcesv_exact(recall, store, resolver=noisy_res, mode=mode, fold_case=fold_case)


def _cohesive(
    a: Fragment,
    b: Fragment,
    dt_max: int = 600,
    jaccard_min: float = 0.5,
    use_tenant: bool = True,
    use_time: bool = True,
    use_entity: bool = True,
    use_logsrc: bool = True,
    use_template: bool = True,
) -> bool:
    """§VIII BcesvReconstruct pairwise cohesion rule."""
    if use_tenant and a.tenant_id != b.tenant_id:
        return False
    if use_time and abs(a.timestamp_s - b.timestamp_s) > dt_max:
        return False
    if use_entity:
        union = a.entities | b.entities
        jacc = (len(a.entities & b.entities) / len(union)) if union else 0.0
        if jacc < jaccard_min:
            return False
    if use_logsrc and use_template:
        if a.log_source != b.log_source and a.template != b.template:
            return False
    elif use_logsrc:
        if a.log_source != b.log_source:
            return False
    elif use_template:
        if a.template != b.template:
            return False
    return True


def verify_bcesv_reconstruct(
    recall: Recall,
    store: Store,
    dt_max: int = 600,
    jaccard_min: float = 0.5,
    mode: str = "hardened",
    fold_case: bool = False,
    use_tenant: bool = True,
    use_time: bool = True,
    use_entity: bool = True,
    use_logsrc: bool = True,
    use_template: bool = True,
) -> str:
    """BcesvReconstruct (§VIII): cluster matched fragments by cohesion features."""
    per_comp, incomplete = match_supplying_handles(recall, store, mode=mode, fold_case=fold_case)
    unique_pids = sorted({pid for ms in per_comp for pid in ms if pid in store.fragments})
    if not unique_pids:
        return ABSTAIN

    # Union-Find over unique matched handles
    parent = {pid: pid for pid in unique_pids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(len(unique_pids)):
        fa = store.fragments[unique_pids[i]]
        for j in range(i + 1, len(unique_pids)):
            fb = store.fragments[unique_pids[j]]
            if _cohesive(
                fa,
                fb,
                dt_max=dt_max,
                jaccard_min=jaccard_min,
                use_tenant=use_tenant,
                use_time=use_time,
                use_entity=use_entity,
                use_logsrc=use_logsrc,
                use_template=use_template,
            ):
                union(unique_pids[i], unique_pids[j])

    clusters = {find(pid) for pid in unique_pids}
    if len(clusters) > 1:
        return INVALID
    if incomplete:
        return ABSTAIN
    return SAFE


class BM25Index:
    """Minimal stdlib BM25 index over sanitized fragment text (§VII-E)."""

    def __init__(self, store: Store, k1: float = 1.5, b: float = 0.75) -> None:
        self.store = store
        self.k1 = k1
        self.b = b
        self.postings: Dict[str, List[Tuple[str, int]]] = {}
        self.doc_len: Dict[str, int] = {}
        total_len = 0
        for pid, frag in store.fragments.items():
            toks = list(_TOKEN_RE.findall(frag.text.lower()))
            self.doc_len[pid] = len(toks)
            total_len += len(toks)
            tf: Dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            for tok, cnt in tf.items():
                self.postings.setdefault(tok, []).append((pid, cnt))
        self.n_docs = len(self.doc_len)
        self.avgdl = (total_len / self.n_docs) if self.n_docs else 1.0

    def top_k(self, query: str, k: int = 10) -> List[str]:
        q_toks = _TOKEN_RE.findall(query.lower())
        scores: Dict[str, float] = {}
        for tok in q_toks:
            plist = self.postings.get(tok)
            if not plist:
                continue
            df = len(plist)
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for pid, tf in plist:
                dl = self.doc_len[pid]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[pid] = scores.get(pid, 0.0) + idf * (tf * (self.k1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [pid for pid, _ in ranked[:k]]


def is_exposed_context(store: Store, prov_ids: Sequence[str]) -> bool:
    """§VII-E: context covers all 5 roles across >= 2 tenants with no single event covering all 5."""
    roles_seen: Set[str] = set()
    tenants_seen: Set[str] = set()
    event_roles: Dict[str, Set[str]] = {}
    for pid in prov_ids:
        frag = store.fragments.get(pid)
        if frag is None:
            continue
        roles_seen.add(frag.role)
        tenants_seen.add(frag.tenant_id)
        event_roles.setdefault(frag.event_id, set()).add(frag.role)
    if len(roles_seen) < 5 or len(tenants_seen) < 2:
        return False
    return not any(len(rs) == 5 for rs in event_roles.values())
