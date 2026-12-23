"""BeliefGraph (arXiv:2612.36217): query-independent conflict detection
and contract-based resolution for long-term agent memory.

Claim implemented: a shared agent memory should detect conflicts when a
fact is *written* (not at query time), including cross-topic conflicts
where a new fact on one topic invalidates an older judgment on a linked
topic, and settle them under a per-team contract: same author -> newest
statement wins; across authors -> both statements stay (contested)
until a person decides, unless a named topic owner is one of the
authors, in which case the owner's statement wins. Deterministic code
retires the losing fact and records the decision; detection, repair,
serving and answering are scored separately so a correct answer cannot
hide an unrepaired memory.

This module is the deterministic contract layer over structured facts
(entity, attribute, value, author, topic). The paper's LLM comparison
step over free text is out of scope here; value normalization (money,
quarters, case/whitespace) stands in for the equivalence judgments a
text comparator would make.
"""
import re
from dataclasses import dataclass, field

ACTIVE, RETIRED, CONTESTED = "active", "retired", "contested"


def normalize_value(v):
    """Canonical form for equivalence checks: money, quarters, numbers,
    case/whitespace-insensitive strings."""
    if isinstance(v, (int, float)):
        return ("num", float(v))
    s = str(v).strip().lower()
    s = re.sub(r"\s+", " ", s)
    m = re.fullmatch(r"\$?([\d,]+(?:\.\d+)?)\s*([mk])?", s)
    if m and (s.startswith("$") or m.group(2) or "," in s):
        x = float(m.group(1).replace(",", ""))
        if m.group(2) == "m":
            x *= 1_000_000
        elif m.group(2) == "k":
            x *= 1_000
        return ("num", x)
    m = re.fullmatch(r"(?:(\d{4})[- ]?)?q([1-4])", s)
    if m:
        return ("quarter", int(m.group(1)) if m.group(1) else None,
                int(m.group(2)))
    try:
        return ("num", float(s.replace(",", "")))
    except ValueError:
        return ("str", s)


def values_equal(a, b):
    na, nb = normalize_value(a), normalize_value(b)
    if na[0] == "quarter" and nb[0] == "quarter":
        # a bare "Q3" matches "2026-Q3" (year unspecified on one side)
        return na[2] == nb[2] and (na[1] is None or nb[1] is None
                                   or na[1] == nb[1])
    return na == nb


@dataclass
class Fact:
    id: int
    entity: str          # linked page: facts sharing an entity are compared
    topic: str
    attribute: str
    value: object
    author: str
    ts: int
    status: str = ACTIVE


@dataclass
class Decision:
    new_id: int
    old_id: int
    kind: str            # same-attribute | cross-topic
    outcome: str         # new-wins | old-wins-owner | contested
    reason: str


class BeliefGraph:
    """Write-time conflict detection + contract resolution.

    contract: {"owners": {topic: author}} -- named topic owners.
    implications: list of (attr_a, attr_b, predicate) meaning an active
    fact (entity, attr_a, va) and (entity, attr_b, vb) conflict when
    predicate(va, vb) is true (cross-topic invalidation).
    """

    def __init__(self, owners=None, implications=None):
        self.owners = dict(owners or {})
        self.implications = list(implications or [])
        self.facts = []
        self.decisions = []
        self._next = 0

    # -- conflict predicate -------------------------------------------
    def _conflict_kind(self, new, old):
        if new.entity != old.entity:
            return None
        if new.attribute == old.attribute:
            return None if values_equal(new.value, old.value) \
                else "same-attribute"
        for a, b, pred in self.implications:
            if {new.attribute, old.attribute} == {a, b}:
                va = new.value if new.attribute == a else old.value
                vb = new.value if new.attribute == b else old.value
                try:
                    if pred(_num(va), _num(vb)):
                        return "cross-topic"
                except (TypeError, ValueError):
                    pass
        return None

    def _resolve(self, new, old, kind):
        """Apply the contract; mutate statuses; record the decision."""
        if new.author == old.author:
            old.status = RETIRED
            outcome, reason = "new-wins", "same author: newest wins"
        else:
            owner = self.owners.get(new.topic) or self.owners.get(old.topic)
            if owner is not None and owner in (new.author, old.author):
                loser = old if owner == new.author else new
                loser.status = RETIRED
                outcome = "new-wins" if loser is old else "old-wins-owner"
                reason = f"topic owner {owner} wins"
            else:
                new.status = CONTESTED
                if old.status == ACTIVE:
                    old.status = CONTESTED
                outcome, reason = "contested", \
                    "cross-author, no owner: both stay until decided"
        self.decisions.append(Decision(new.id, old.id, kind, outcome, reason))
        return outcome

    # -- write path: detection happens here, independent of any query --
    def write(self, entity, topic, attribute, value, author, ts):
        new = Fact(self._next, entity, topic, attribute, value, author, ts)
        self._next += 1
        found = []
        for old in list(self.facts):
            if old.status == RETIRED:
                continue
            kind = self._conflict_kind(new, old)
            if kind:
                found.append((old, kind))
        self.facts.append(new)
        outcomes = [self._resolve(new, old, kind) for old, kind in found]
        return new, list(zip([o.id for o, _ in found], outcomes))

    # -- serving -------------------------------------------------------
    def serve(self, entity, attribute):
        """Values a reader would see: active + contested, never retired."""
        return [(f.value, f.author, f.status) for f in self.facts
                if f.entity == entity and f.attribute == attribute
                and f.status in (ACTIVE, CONTESTED)]

    def answer(self, entity, attribute):
        """Single-value answer iff exactly one distinct served value."""
        vals = []
        for v, _, _ in self.serve(entity, attribute):
            if not any(values_equal(v, u) for u in vals):
                vals.append(v)
        return vals[0] if len(vals) == 1 else None


def _num(v):
    n = normalize_value(v)
    if n[0] != "num":
        raise ValueError(f"not numeric: {v!r}")
    return n[1]
