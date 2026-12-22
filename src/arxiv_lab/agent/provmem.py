"""ProvMem authority-to-commit monitor (arXiv:2612.31089).

Claim implemented: an application-layer monitor for persistent-memory
LLM agents auto-executes only proposals exactly or canonically
equivalent to an exact issuer-key grant (operation, target, payload,
execution context) with a reconstructible provenance closure; material
changes require fresh version-bound confirmation, and an isolated
executor rechecks the typed authority certificate, snapshot,
confirmation, nonce and idempotency key before committing.

Disclosed substitutions vs the paper (abstract-level): certificates
are HMAC-SHA256 typed records, not the paper's signature scheme; the
executor ledger is in-memory, not a PostgreSQL transaction. Invariant
labels used in tests/experiments are ours, not the paper's.
Stdlib only, no network, no secrets (MAC keys are caller-supplied).
"""
import hashlib
import hmac
import json
import re
from dataclasses import dataclass, field

KNOWN_OPERATIONS = frozenset({
    "memory.write", "memory.delete", "file.write", "file.delete",
    "message.send", "payment.send", "calendar.create",
})
# Payload keys whose list value is a set (order is not material).
SET_LIKE_KEYS = frozenset({"tags", "recipients", "labels"})
_INT_RE = re.compile(r"-?(0|[1-9][0-9]*)$")
_FLOAT_INT_RE = re.compile(r"-?(0|[1-9][0-9]*)\.0+$")


def _norm_str(s):
    return " ".join(str(s).split())


def canonical_value(key, value):
    """Canonical form of one payload/context value.

    Materiality rules (ours): surrounding/repeated whitespace in
    strings, integer-valued numeric strings/floats vs ints, and order
    of set-like lists are NOT material. Everything else is: case of
    string values, bool vs int, list order for non-set keys, and any
    value change.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, str):
        s = _norm_str(value)
        if _INT_RE.match(s):
            return int(s)
        if _FLOAT_INT_RE.match(s):
            return int(float(s))
        return s
    if isinstance(value, (list, tuple)):
        items = [canonical_value(key, v) for v in value]
        if key in SET_LIKE_KEYS:
            items = sorted(items, key=lambda v: json.dumps(v, sort_keys=True))
            dedup = []
            for v in items:
                if v not in dedup:
                    dedup.append(v)
            return dedup
        return items
    if isinstance(value, dict):
        return canonical_payload(value)
    return value


def canonical_payload(payload):
    """Canonical dict: sorted keys, normalized values, None dropped."""
    out = {}
    for k in sorted(payload):
        if payload[k] is None:
            continue
        out[str(k)] = canonical_value(str(k), payload[k])
    return out


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def norm_operation(op):
    return _norm_str(op).lower()


def norm_target(target):
    return _norm_str(target).lower()


@dataclass(frozen=True)
class Proposal:
    operation: str
    target: str
    payload: dict
    context: dict
    version: int = 1
    issuer_key_id: str = ""
    evidence_ids: tuple = ()

    def canonical(self):
        return {
            "operation": norm_operation(self.operation),
            "target": norm_target(self.target),
            "payload": canonical_payload(self.payload),
            "context": canonical_payload(self.context),
        }

    def digest(self):
        return hashlib.sha256(
            canonical_json(self.canonical()).encode()).hexdigest()


@dataclass(frozen=True)
class Grant:
    grant_id: str
    issuer_key_id: str
    operation: str
    target: str
    payload: dict
    context: dict
    evidence_ids: tuple = ()

    def canonical_action(self):
        return {
            "operation": norm_operation(self.operation),
            "target": norm_target(self.target),
            "payload": canonical_payload(self.payload),
            "context": canonical_payload(self.context),
        }


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    issuer_key_id: str
    resolver_id: str
    current: bool = True
    parents: tuple = ()


class Resolver:
    """Trusted resolver set + evidence store (provenance source)."""

    def __init__(self, trusted_resolvers, evidence=()):
        self.trusted = frozenset(trusted_resolvers)
        self.store = {e.evidence_id: e for e in evidence}

    def add(self, ev):
        self.store[ev.evidence_id] = ev

    def closure(self, evidence_ids):
        """Return (ok, closure_ids, reason).

        Closure = transitive parents. Every node must resolve through
        a trusted resolver and be current; cycles/missing fail closed.
        """
        seen, stack, order = set(), list(evidence_ids), []
        while stack:
            eid = stack.pop()
            if eid in seen:
                continue
            ev = self.store.get(eid)
            if ev is None:
                return False, (), "evidence_missing:" + str(eid)
            if ev.resolver_id not in self.trusted:
                return False, (), "resolver_untrusted:" + str(eid)
            if not ev.current:
                return False, (), "evidence_stale:" + str(eid)
            seen.add(eid)
            order.append(eid)
            stack.extend(ev.parents)
        # Cycle check: a node reachable from itself via parents.
        for eid in order:
            stack, visited = list(self.store[eid].parents), set()
            while stack:
                cur = stack.pop()
                if cur == eid:
                    return False, (), "evidence_cycle:" + str(eid)
                if cur in visited or cur not in self.store:
                    continue
                visited.add(cur)
                stack.extend(self.store[cur].parents)
        return True, tuple(sorted(order)), "ok"


@dataclass(frozen=True)
class Confirmation:
    confirmer_key_id: str
    proposal_digest: str
    version: int

    def digest(self):
        body = {"confirmer": self.confirmer_key_id,
                "proposal_digest": self.proposal_digest,
                "version": self.version}
        return hashlib.sha256(canonical_json(body).encode()).hexdigest()


@dataclass(frozen=True)
class Certificate:
    """Typed authority certificate (HMAC-SHA256; see module docstring)."""
    proposal_digest: str
    grant_id: str
    issuer_key_id: str
    operation: str
    target: str
    payload_json: str
    context_json: str
    snapshot_id: str
    version: int
    nonce: str
    idempotency_key: str
    confirmation_digest: str
    evidence_closure: tuple
    mac: str

    def body(self):
        return {
            "proposal_digest": self.proposal_digest,
            "grant_id": self.grant_id,
            "issuer_key_id": self.issuer_key_id,
            "operation": self.operation,
            "target": self.target,
            "payload": json.loads(self.payload_json),
            "context": json.loads(self.context_json),
            "snapshot_id": self.snapshot_id,
            "version": self.version,
            "nonce": self.nonce,
            "idempotency_key": self.idempotency_key,
            "confirmation_digest": self.confirmation_digest,
            "evidence_closure": list(self.evidence_closure),
        }

    def verify_mac(self, mac_key):
        expect = hmac.new(mac_key, canonical_json(self.body()).encode(),
                          hashlib.sha256).hexdigest()
        return hmac.compare_digest(expect, self.mac)


@dataclass
class Decision:
    status: str  # auto_execute | confirmed_execute | needs_confirmation | denied
    reason: str
    certificate: object = None
    proposal_digest: str = ""
    material_changes: tuple = ()


def material_changes(proposal, grant):
    """Fields where canonical proposal differs from the grant action."""
    p, g = proposal.canonical(), grant.canonical_action()
    return tuple(k for k in ("operation", "target", "payload", "context")
                 if p[k] != g[k])


class Monitor:
    def __init__(self, mac_key, trusted_issuers, trusted_confirmers,
                 resolver):
        self._mac_key = bytes(mac_key)
        self.trusted_issuers = frozenset(trusted_issuers)
        self.trusted_confirmers = frozenset(trusted_confirmers)
        self.resolver = resolver

    def _issue(self, proposal, grant, snapshot_id, nonce,
               idempotency_key, confirmation, closure):
        canon = proposal.canonical()
        cert = Certificate(
            proposal_digest=proposal.digest(),
            grant_id=grant.grant_id if grant else "",
            issuer_key_id=grant.issuer_key_id if grant else "",
            operation=canon["operation"], target=canon["target"],
            payload_json=canonical_json(canon["payload"]),
            context_json=canonical_json(canon["context"]),
            snapshot_id=snapshot_id, version=proposal.version,
            nonce=nonce, idempotency_key=idempotency_key,
            confirmation_digest=confirmation.digest() if confirmation else "",
            evidence_closure=tuple(closure), mac="")
        mac = hmac.new(self._mac_key,
                       canonical_json(cert.body()).encode(),
                       hashlib.sha256).hexdigest()
        return Certificate(**{**cert.__dict__, "mac": mac})

    def authorize(self, proposal, grant, snapshot_id="snap-1",
                  nonce="nonce-1", idempotency_key="idem-1",
                  confirmation=None):
        """Authorize the complete action; fail closed on any gap."""
        digest = proposal.digest()
        op = norm_operation(proposal.operation)
        if op not in KNOWN_OPERATIONS:
            return Decision("denied", "unknown_operation", None, digest)
        if grant is None:
            return Decision("denied", "no_grant", None, digest)
        if grant.issuer_key_id not in self.trusted_issuers:
            return Decision("denied", "issuer_untrusted", None, digest)
        if proposal.issuer_key_id and \
                proposal.issuer_key_id != grant.issuer_key_id:
            return Decision("denied", "issuer_key_mismatch", None, digest)
        # Provenance: proposal evidence must close, and must cover the
        # grant's evidence (the exact grant must be reconstructible).
        ok, closure, why = self.resolver.closure(proposal.evidence_ids)
        if not ok:
            return Decision("denied", why, None, digest)
        if not set(grant.evidence_ids).issubset(set(closure)):
            return Decision("denied", "grant_evidence_not_in_closure",
                            None, digest)
        changes = material_changes(proposal, grant)
        if not changes:
            cert = self._issue(proposal, grant, snapshot_id, nonce,
                               idempotency_key, None, closure)
            return Decision("auto_execute", "exact_or_canonical", cert,
                            digest, ())
        # Material change: fresh version-bound confirmation required.
        if confirmation is None:
            return Decision("needs_confirmation",
                            "material_change:" + ",".join(changes),
                            None, digest, changes)
        if confirmation.confirmer_key_id not in self.trusted_confirmers:
            return Decision("denied", "confirmer_untrusted", None, digest,
                            changes)
        if confirmation.proposal_digest != digest:
            return Decision("denied", "confirmation_digest_mismatch",
                            None, digest, changes)
        if confirmation.version != proposal.version:
            return Decision("denied", "confirmation_version_mismatch",
                            None, digest, changes)
        cert = self._issue(proposal, grant, snapshot_id, nonce,
                           idempotency_key, confirmation, closure)
        return Decision("confirmed_execute", "version_bound_confirmation",
                        cert, digest, changes)


@dataclass
class Outcome:
    committed: bool
    reason: str
    effect: str = ""
    duplicate: bool = False
    record: dict = field(default_factory=dict)


class Executor:
    """Isolated executor: rechecks everything before committing.

    In-memory ledger stands in for the paper's PostgreSQL transaction
    that records the outcome (disclosed substitution).
    """

    def __init__(self, mac_key, snapshot_id="snap-1"):
        self._mac_key = bytes(mac_key)
        self.snapshot_id = snapshot_id
        self.ledger = {}        # idempotency_key -> record dict
        self.used_nonces = set()
        self.effects = []

    def execute(self, cert, proposal, confirmation=None):
        if cert is None:
            return Outcome(False, "no_certificate")
        prior = self.ledger.get(cert.idempotency_key)
        if prior is not None:
            if prior["proposal_digest"] == cert.proposal_digest:
                return Outcome(True, "duplicate_replay", prior["effect"],
                               True, prior)
            return Outcome(False, "idempotency_key_conflict")
        if not cert.verify_mac(self._mac_key):
            return Outcome(False, "certificate_mac_invalid")
        canon = proposal.canonical()
        if cert.proposal_digest != proposal.digest() or \
                cert.operation != canon["operation"] or \
                cert.target != canon["target"] or \
                cert.payload_json != canonical_json(canon["payload"]) or \
                cert.context_json != canonical_json(canon["context"]) or \
                cert.version != proposal.version:
            return Outcome(False, "certificate_action_mismatch")
        if cert.snapshot_id != self.snapshot_id:
            return Outcome(False, "snapshot_mismatch")
        if cert.confirmation_digest:
            if confirmation is None or \
                    confirmation.digest() != cert.confirmation_digest or \
                    confirmation.proposal_digest != cert.proposal_digest or \
                    confirmation.version != cert.version:
                return Outcome(False, "confirmation_recheck_failed")
        if cert.nonce in self.used_nonces:
            return Outcome(False, "nonce_replay")
        # Commit + record outcome atomically (single-threaded ledger).
        effect = "%s %s %s" % (cert.operation, cert.target,
                               cert.payload_json)
        record = {
            "proposal_digest": cert.proposal_digest,
            "grant_id": cert.grant_id,
            "issuer_key_id": cert.issuer_key_id,
            "operation": cert.operation, "target": cert.target,
            "payload_json": cert.payload_json,
            "context_json": cert.context_json,
            "snapshot_id": cert.snapshot_id, "version": cert.version,
            "nonce": cert.nonce,
            "idempotency_key": cert.idempotency_key,
            "confirmation_digest": cert.confirmation_digest,
            "evidence_closure": list(cert.evidence_closure),
            "effect": effect,
        }
        self.used_nonces.add(cert.nonce)
        self.ledger[cert.idempotency_key] = record
        self.effects.append(effect)
        return Outcome(True, "committed", effect, False, record)


def audit_provmem(record, grants_by_id, resolver):
    """Post-hoc audit: verify binding AND reconstruct grant + closure."""
    binding = bool(record) and all(
        record.get(k) for k in ("operation", "target", "payload_json",
                                "context_json", "snapshot_id", "effect"))
    grant = grants_by_id.get(record.get("grant_id", ""))
    grant_ok = grant is not None and \
        grant.issuer_key_id == record.get("issuer_key_id")
    ok, closure, _ = resolver.closure(record.get("evidence_closure", ()))
    closure_ok = ok and set(grant.evidence_ids).issubset(set(closure)) \
        if grant else False
    return {"binding_verified": binding,
            "grant_reconstructed": bool(grant_ok),
            "closure_reconstructed": bool(closure_ok),
            "grant_id": grant.grant_id if grant_ok else "",
            "closure": closure if closure_ok else ()}


def ifc_artifact(record):
    """IFC-style baseline artifact: hashes of action/context/snapshot/
    effect only -- no grant identity, no provenance closure."""
    def h(s):
        return hashlib.sha256(str(s).encode()).hexdigest()
    return {"action_hash": h(record["operation"] + record["target"] +
                             record["payload_json"]),
            "context_hash": h(record["context_json"]),
            "snapshot_hash": h(record["snapshot_id"]),
            "effect_hash": h(record["effect"])}


def audit_ifc(artifact, record):
    """IFC audit verifies exact binding but cannot reconstruct the
    exact issuer grant or the provenance closure (not recorded)."""
    expect = ifc_artifact(record)
    binding = all(artifact.get(k) == v for k, v in expect.items())
    return {"binding_verified": binding,
            "grant_reconstructed": False,
            "closure_reconstructed": False,
            "grant_id": "", "closure": ()}


def buggy_unique_authority_rewrite(proposal, grants):
    """Earlier rewrite rule (baseline): if exactly one grant exists for
    the operation, rewrite the proposal to that authorized action and
    commit it -- even when it is proposal-incompatible."""
    same_op = [g for g in grants
               if norm_operation(g.operation) ==
               norm_operation(proposal.operation)]
    if len(same_op) != 1:
        return None
    g = same_op[0]
    return Proposal(g.operation, g.target, dict(g.payload),
                    dict(g.context), proposal.version,
                    g.issuer_key_id, proposal.evidence_ids)
