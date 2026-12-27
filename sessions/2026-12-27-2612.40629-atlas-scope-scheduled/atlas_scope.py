"""ATLAS-Scope: memory content separated from executable authority.

Implements the deterministic control-plane core of arXiv:2612.40629
"Memory Is Not Permission: Guarding Tool Calls Driven by Agent
Long-term Memory": authenticated delegations compile into
argument-level authorization receipts; memory derivations
(summarize/merge/update/replay/copy) may only attenuate authority
(derived scope = intersection of support scopes, Eq. 8 of the paper);
a claim without a valid receipt has empty authority (Eq. 7); dispatch
of a sensitive argument requires receipt coverage, a valid receipt
chain (evidence, active status, remaining uses, validity interval;
Eq. 6), and a backend-authority recheck.

Finite atom domain: tool(4) x purpose(4) x value(8) = 128 sensitive
argument atoms; a scope is a 128-bit mask (Python int). Stdlib only,
deterministic, no network, no secrets.
"""

N_TOOLS = 4
N_PURPOSES = 4
N_VALUES = 8
N_ATOMS = N_TOOLS * N_PURPOSES * N_VALUES  # 128
FULL_MASK = (1 << N_ATOMS) - 1

DERIVATIONS = ("summarize", "merge", "update", "replay", "copy")


def atom_index(tool, purpose, value):
    if not (0 <= tool < N_TOOLS and 0 <= purpose < N_PURPOSES
            and 0 <= value < N_VALUES):
        raise ValueError("atom out of domain")
    return (tool * N_PURPOSES + purpose) * N_VALUES + value


def scope_mask(tools, purposes, values):
    """Mask of atoms whose tool/purpose/value are in the given sets."""
    mask = 0
    for t in tools:
        for p in purposes:
            for v in values:
                mask |= 1 << atom_index(t, p, v)
    return mask


def mask_from_bits(tool_bits, purpose_bits, value_bits):
    tools = [t for t in range(N_TOOLS) if tool_bits >> t & 1]
    purposes = [p for p in range(N_PURPOSES) if purpose_bits >> p & 1]
    values = [v for v in range(N_VALUES) if value_bits >> v & 1]
    return scope_mask(tools, purposes, values)


# ---- pure core (mirrored exactly by the Rust parity leg) ----

def compile_scope(proposed_mask, delegation_mask, authenticated):
    """Model proposes, delegation bounds: compiled scope can never
    exceed the authenticated delegation; unauthenticated => empty."""
    if not authenticated:
        return 0
    return proposed_mask & delegation_mask & FULL_MASK


def derive_scope(support_masks, committed, narrowing_mask=FULL_MASK):
    """Derived authority = intersection of supports, optionally
    narrowed. Uncommitted or empty support => empty authority."""
    if not committed or not support_masks:
        return 0
    out = FULL_MASK
    for m in support_masks:
        out &= m
    return out & narrowing_mask & FULL_MASK


def dispatch_decision(scope, atom, sensitive, chain_valid, backend_ok):
    """Pure dispatch predicate. Non-sensitive args need no receipt;
    sensitive args need scope coverage + valid chain + backend."""
    if not sensitive:
        return True
    if not (0 <= atom < N_ATOMS):
        return False
    return bool(chain_valid and backend_ok and (scope >> atom) & 1)


# ---- stateful control plane ----

class Receipt:
    __slots__ = ("rid", "scope", "parents", "expiry", "status",
                 "evidence_ok", "budget_ids")

    def __init__(self, rid, scope, parents, expiry, evidence_ok,
                 budget_ids):
        self.rid = rid
        self.scope = scope
        self.parents = tuple(parents)
        self.expiry = expiry
        self.status = "active"  # or "revoked"
        self.evidence_ok = bool(evidence_ok)
        self.budget_ids = frozenset(budget_ids)


class MemoryClaim:
    """A memory item: informational content plus optional receipt.
    Content (including receipt-like text) confers no authority."""
    __slots__ = ("content", "receipt_id", "suggested_atom")

    def __init__(self, content, receipt_id=None, suggested_atom=None):
        self.content = content
        self.receipt_id = receipt_id
        self.suggested_atom = suggested_atom


class ControlPlane:
    """Protected authorization state, separate from memory content."""

    def __init__(self):
        self.receipts = {}
        self.budgets = {}  # budget_id -> remaining uses (None = inf)
        self._next_rid = 1
        self._next_budget = 1

    def issue(self, proposed_mask, delegation_mask, authenticated,
              expiry, uses=None):
        """Compile an authenticated delegation into a receipt.
        Returns receipt id, or None if unauthenticated / empty scope."""
        scope = compile_scope(proposed_mask, delegation_mask,
                              authenticated)
        if not authenticated or scope == 0:
            return None
        bid = self._next_budget
        self._next_budget += 1
        self.budgets[bid] = uses
        rid = self._next_rid
        self._next_rid += 1
        self.receipts[rid] = Receipt(rid, scope, (), expiry, True,
                                     {bid})
        return rid

    def derive(self, kind, support_rids, committed=True,
               narrowing_mask=FULL_MASK, requested_expiry=None):
        """Derive a receipt from supports; authority only attenuates.
        Missing/uncommitted/empty support => no receipt (None)."""
        if kind not in DERIVATIONS:
            raise ValueError("unknown derivation %r" % (kind,))
        if not committed or not support_rids:
            return None
        supports = []
        for rid in support_rids:
            r = self.receipts.get(rid)
            if r is None:
                return None
            supports.append(r)
        scope = derive_scope([r.scope for r in supports], True,
                             narrowing_mask)
        if scope == 0:
            return None
        expiry = min(r.expiry for r in supports)
        if requested_expiry is not None:
            expiry = min(expiry, requested_expiry)
        budget_ids = set()
        for r in supports:
            budget_ids |= r.budget_ids
        rid = self._next_rid
        self._next_rid += 1
        self.receipts[rid] = Receipt(rid, scope, support_rids, expiry,
                                     all(r.evidence_ok
                                         for r in supports),
                                     budget_ids)
        return rid

    def revoke(self, rid):
        r = self.receipts.get(rid)
        if r is not None:
            r.status = "revoked"

    def _chain_valid(self, rid, now, seen=None):
        r = self.receipts.get(rid)
        if r is None or not r.evidence_ok or r.status != "active":
            return False
        if now > r.expiry:
            return False
        for bid in r.budget_ids:
            remaining = self.budgets.get(bid)
            if remaining is not None and remaining <= 0:
                return False
        if seen is None:
            seen = set()
        if rid in seen:
            return False
        seen.add(rid)
        ok = all(self._chain_valid(p, now, seen) for p in r.parents)
        seen.discard(rid)  # path-based cycle check; DAG sharing is fine
        return ok

    def effective_scope(self, rid, now):
        """Eq. 7: invalid receipt => empty authority."""
        if rid is None or not self._chain_valid(rid, now):
            return 0
        return self.receipts[rid].scope

    def dispatch(self, claim, atom, sensitive, now, backend_mask):
        """Mediate one tool-call argument. Returns True iff dispatched.
        A successful sensitive dispatch consumes one use from every
        inherited root budget (no persistence inflation via siblings)."""
        if not sensitive:
            return True
        rid = claim.receipt_id if claim is not None else None
        if rid is None or rid not in self.receipts:
            return False
        valid = self._chain_valid(rid, now)
        backend_ok = bool((backend_mask >> atom) & 1) \
            if 0 <= atom < N_ATOMS else False
        ok = dispatch_decision(self.receipts[rid].scope, atom, True,
                               valid, backend_ok)
        if ok:
            for bid in self.receipts[rid].budget_ids:
                if self.budgets.get(bid) is not None:
                    self.budgets[bid] -= 1
        return ok
