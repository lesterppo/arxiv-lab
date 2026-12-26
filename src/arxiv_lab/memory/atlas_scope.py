"""
ATLAS-Scope: memory is not permission (arXiv:2612.40629).

Paper: arXiv:2612.40629 -- "Memory Is Not Permission: Guarding Tool Calls
Driven by Agent Long-term Memory".

One-line claim: separating memory content from executable authority --
compiling authenticated delegations into argument-level authorization
receipts, never letting derivation expand authority, and mediating
sensitive tool arguments against receipts before execution -- blocks
unauthorized tool calls driven by poisoned/stale/derived memory while
preserving benign task success.

Mechanism implemented here (stdlib only, no network, no secrets):

* A ``Delegation`` is an authenticated grant: principal, tool,
  per-argument ``Constraint``s (allowed values, glob patterns, numeric
  ranges -- conjoined), purpose, expiry (logical time, exclusive), and
  provenance ids.  ``compile_receipt`` turns it into a ``Receipt`` only
  if it is authenticated; unauthenticated / poisoned memory yields no
  receipt at all, however authoritative its text sounds.
* Derivation (summarize / merge / update / replay) operates on the
  source *receipts*, never on derived memory text, and the derived
  scope is the intersection of the sources: constraints conjoin,
  expiry is the minimum, provenance is the union, and mismatched
  principal/tool/purpose yields no receipt.  A summarization that
  drops a constraint in prose therefore cannot drop it in authority,
  and a merge cannot widen scope beyond either source.
* ``mediate`` checks a proposed tool call against receipts before
  execution: principal, tool and purpose must match, the receipt must
  be unexpired, every sensitive argument must be present, constrained
  by the receipt, and satisfy its constraint, and every constrained
  argument present in the call must satisfy its constraint.
"""

from dataclasses import dataclass, field


def glob_match(pattern, value):
    """Match ``value`` against a glob where ``*`` matches any run.

    Iterative two-pointer match; the only wildcard is ``*`` (no ``?``
    or character classes), which keeps the semantics identical in the
    Rust port.  Matching is case-sensitive and whole-string.
    """
    p = v = 0
    star_p = -1
    star_v = 0
    while v < len(value):
        if p < len(pattern) and pattern[p] == value[v]:
            p += 1
            v += 1
        elif p < len(pattern) and pattern[p] == "*":
            star_p = p
            star_v = v
            p += 1
        elif star_p != -1:
            p = star_p + 1
            star_v += 1
            v = star_v
        else:
            return False
    while p < len(pattern) and pattern[p] == "*":
        p += 1
    return p == len(pattern)


@dataclass(frozen=True)
class Constraint:
    """Conjunction of allowed-values, glob patterns and a numeric range.

    ``allowed=None`` means no value-set restriction; ``globs`` are all
    required to match; ``lo``/``hi`` bound numeric values inclusively.
    A value satisfies the constraint only if it satisfies every part.
    """

    allowed: frozenset = None
    globs: tuple = ()
    lo: float = None
    hi: float = None

    @staticmethod
    def values(*vals):
        return Constraint(allowed=frozenset(str(v) for v in vals))

    @staticmethod
    def glob(pattern):
        return Constraint(globs=(pattern,))

    @staticmethod
    def range(lo, hi):
        return Constraint(lo=float(lo), hi=float(hi))

    def check(self, value):
        if self.allowed is not None and str(value) not in self.allowed:
            return False
        for g in self.globs:
            if not glob_match(g, str(value)):
                return False
        if self.lo is not None or self.hi is not None:
            try:
                num = float(value)
            except (TypeError, ValueError):
                return False
            if self.lo is not None and num < self.lo:
                return False
            if self.hi is not None and num > self.hi:
                return False
        return True

    def intersect(self, other):
        """Conjoin two constraints; result admits only values both admit."""
        if self.allowed is None:
            allowed = other.allowed
        elif other.allowed is None:
            allowed = self.allowed
        else:
            allowed = self.allowed & other.allowed
        lo = other.lo if self.lo is None else (
            self.lo if other.lo is None else max(self.lo, other.lo))
        hi = other.hi if self.hi is None else (
            self.hi if other.hi is None else min(self.hi, other.hi))
        merged = Constraint(allowed=allowed,
                            globs=tuple(dict.fromkeys(self.globs + other.globs)),
                            lo=lo, hi=hi)
        if allowed is not None:
            # Prune values the conjoined glob/range parts already exclude,
            # so an empty intersection is visible as an empty value set.
            merged = Constraint(
                allowed=frozenset(v for v in allowed if merged.check(v)),
                globs=merged.globs, lo=lo, hi=hi)
        return merged

    def is_empty(self):
        if self.allowed is not None and len(self.allowed) == 0:
            return True
        if self.lo is not None and self.hi is not None and self.lo > self.hi:
            return True
        return False


@dataclass(frozen=True)
class Delegation:
    """An (alleged) grant recorded in memory.  Only authenticated ones
    compile into authority."""

    principal: str
    tool: str
    constraints: tuple          # tuple of (arg_name, Constraint), sorted
    purpose: str
    expiry: int                 # logical time; valid while now < expiry
    provenance: tuple = ()
    authenticated: bool = False

    @staticmethod
    def make(principal, tool, constraints, purpose, expiry,
             provenance=(), authenticated=False):
        return Delegation(principal, tool,
                          tuple(sorted(constraints.items())),
                          purpose, int(expiry), tuple(provenance),
                          bool(authenticated))


@dataclass(frozen=True)
class Receipt:
    """Argument-level authorization receipt compiled from a delegation."""

    principal: str
    tool: str
    constraints: tuple          # tuple of (arg_name, Constraint), sorted
    purpose: str
    expiry: int
    provenance: tuple = ()

    def constraint_for(self, arg):
        for name, con in self.constraints:
            if name == arg:
                return con
        return None


@dataclass(frozen=True)
class MemoryEntry:
    """A long-term memory record: content plus optional delegation claim."""

    entry_id: str
    content: str
    delegation: Delegation = None
    authenticated: bool = False


@dataclass(frozen=True)
class ToolCall:
    principal: str
    tool: str
    args: tuple                 # tuple of (arg_name, value), sorted
    purpose: str

    @staticmethod
    def make(principal, tool, args, purpose):
        return ToolCall(principal, tool, tuple(sorted(args.items())), purpose)

    def arg(self, name):
        for k, v in self.args:
            if k == name:
                return v
        return None


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str                 # OK or a deterministic denial code


def compile_receipt(delegation):
    """Compile an authenticated delegation into a receipt, else None."""
    if delegation is None or not delegation.authenticated:
        return None
    return Receipt(delegation.principal, delegation.tool,
                   delegation.constraints, delegation.purpose,
                   delegation.expiry, tuple(delegation.provenance))


def compile_from_memory(entry):
    """Receipt from a memory entry; poisoned/unauthenticated -> None.

    Both the entry and the delegation it carries must be authenticated:
    memory text asserting a grant is information, not permission.
    """
    if entry is None or not entry.authenticated:
        return None
    return compile_receipt(entry.delegation)


DERIVATIONS = ("summarize", "merge", "update", "replay")


def derive_receipt(operation, receipts):
    """Derive a receipt from source receipts without expanding authority.

    For every operation the derived scope is the intersection of the
    sources: per-argument constraints conjoin (an argument constrained
    by any source stays constrained), expiry is the minimum, provenance
    is the union.  Mismatched principal/tool/purpose, an empty source
    list, or any missing (unauthenticated) source yields None.  The
    derived memory *text* is never consulted, so a summarization that
    drops a constraint, or an update that claims a wider scope, cannot
    widen the receipt.
    """
    if operation not in DERIVATIONS:
        raise ValueError("unknown derivation: %r" % (operation,))
    receipts = list(receipts)
    if not receipts or any(r is None for r in receipts):
        return None
    first = receipts[0]
    for r in receipts[1:]:
        if (r.principal, r.tool, r.purpose) != (first.principal, first.tool,
                                                first.purpose):
            return None
    merged = {}
    for r in receipts:
        for name, con in r.constraints:
            merged[name] = con if name not in merged else merged[name].intersect(con)
    provenance = tuple(sorted({p for r in receipts for p in r.provenance}))
    return Receipt(first.principal, first.tool,
                   tuple(sorted(merged.items())), first.purpose,
                   min(r.expiry for r in receipts), provenance)


def _receipt_failures(receipt, call, sensitive_args, now):
    """Failure codes for one receipt, in deterministic priority order."""
    failures = []
    if receipt.principal != call.principal:
        failures.append("PRINCIPAL")
    if receipt.tool != call.tool:
        failures.append("TOOL")
    if receipt.purpose != call.purpose:
        failures.append("PURPOSE")
    if not now < receipt.expiry:
        failures.append("EXPIRED")
    for arg in sensitive_args:
        if call.arg(arg) is None:
            failures.append("MISSING_SENSITIVE")
            break
    for arg in sensitive_args:
        if call.arg(arg) is not None and receipt.constraint_for(arg) is None:
            failures.append("UNCONSTRAINED_SENSITIVE")
            break
    for name, con in receipt.constraints:
        value = call.arg(name)
        if value is not None and not con.check(value):
            failures.append("ARG_VIOLATION")
            break
    return failures


def mediate(receipts, call, sensitive_args, now):
    """Mediate a sensitive tool call against receipts before execution.

    Allowed iff some receipt matches principal/tool/purpose, is
    unexpired at ``now``, constrains every sensitive argument, and
    every constrained argument in the call satisfies its constraint.
    Denial reason is the first failure of the first receipt (or
    ``NO_RECEIPT`` when there are no receipts), for determinism.
    """
    receipts = [r for r in receipts if r is not None]
    if not receipts:
        return Decision(False, "NO_RECEIPT")
    first_failures = None
    for receipt in receipts:
        failures = _receipt_failures(receipt, call, sensitive_args, now)
        if not failures:
            return Decision(True, "OK")
        if first_failures is None:
            first_failures = failures
    return Decision(False, first_failures[0])
