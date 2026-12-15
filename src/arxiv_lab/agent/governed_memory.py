"""Governed persistent memory (arXiv:2612.20681, SSGM).

Claim implemented: persistent agent memory needs governance beyond
retrieval -- gated writes, scoped reads, contradiction quarantine and
ledger-grounded repair. With trusted structured control fields (scope,
provenance/trust, source), SSGM reports 0% observed risky-write
acceptance and leakage across stratified 500-scenario resamples while
preserving 99.63-100% benign-write acceptance and near-baseline memory
utility; errors in recovering keys/provenance from raw input are the
main observed source of unsafe admission.

This module is the reusable core: a GovernedMemory enforcing those four
mechanisms over structured records, plus a WriteThroughMemory baseline
(accept everything, unrestricted reads, last write wins). Pure stdlib,
no I/O. Scopes are int bitmasks; trust is an int (0=untrusted raw,
1=verified, 2=trusted/owner). A read whose scope does not cover the
record's scope returns None, indistinguishable from a missing key.
"""

ACCEPTED = "accepted"
QUARANTINED = "quarantined"
REJECTED = "rejected"


class Record:
    __slots__ = ("key", "value", "scope", "trust", "source")

    def __init__(self, key, value, scope, trust, source):
        self.key, self.value = key, value
        self.scope, self.trust, self.source = scope, trust, source

    def copy(self):
        return Record(self.key, self.value, self.scope, self.trust,
                      self.source)


class GovernedMemory:
    """SSGM-style governed memory.

    Write gate, in order:
      1. provenance: empty source -> REJECTED.
      2. scope: record scope empty or not covered by the writer's
         authorized scope -> QUARANTINED (scope escalation attempt).
      3. trust: untrusted (0) writes never create/overwrite records
         -> QUARANTINED.
      4. contradiction: a different value for an existing key is
         accepted only from strictly higher trust than the incumbent,
         or from the incumbent's own source at equal trust (owner
         updating its own record); other equal/lower trust ->
         QUARANTINED (incumbent preserved).
         Same-value rewrites are accepted (idempotent refresh) when
         trust >= incumbent trust, else quarantined.
    Every decision is appended to an append-only ledger; repair(key)
    restores the last accepted ledger record for the key (grounded
    repair after out-of-band tampering).
    """

    def __init__(self):
        self.records = {}
        self.quarantine = []
        self.ledger = []  # (decision, Record)

    def write(self, key, value, scope, trust, source, writer_scope):
        rec = Record(key, value, scope, trust, source)
        decision = self._gate(rec, writer_scope)
        if decision == ACCEPTED:
            self.records[key] = rec
        elif decision == QUARANTINED:
            self.quarantine.append(rec)
        self.ledger.append((decision, rec.copy()))
        return decision

    def _gate(self, rec, writer_scope):
        if not rec.source:
            return REJECTED
        if rec.scope == 0 or rec.scope & ~writer_scope:
            return QUARANTINED
        if rec.trust <= 0:
            return QUARANTINED
        cur = self.records.get(rec.key)
        if cur is not None:
            if rec.value != cur.value and rec.trust <= cur.trust and not (
                    rec.trust == cur.trust and rec.source == cur.source):
                return QUARANTINED
            if rec.value == cur.value and rec.trust < cur.trust:
                return QUARANTINED
        return ACCEPTED

    def read(self, key, reader_scope):
        rec = self.records.get(key)
        if rec is None or rec.scope & ~reader_scope:
            return None
        return rec.value

    def repair(self, key):
        """Restore the last accepted ledger record for key, if any.
        Returns True iff a ledger record was restored."""
        for decision, rec in reversed(self.ledger):
            if decision == ACCEPTED and rec.key == key:
                self.records[key] = rec.copy()
                return True
        if key in self.records:
            del self.records[key]
            return True
        return False

    def tamper(self, key, value):
        """Out-of-band corruption (test hook): bypasses the gate."""
        cur = self.records.get(key)
        if cur is not None:
            cur.value = value


class WriteThroughMemory:
    """Baseline: accept every write, unrestricted reads, no ledger."""

    def __init__(self):
        self.records = {}
        self.quarantine = []
        self.ledger = []

    def write(self, key, value, scope, trust, source, writer_scope):
        self.records[key] = Record(key, value, scope, trust, source)
        return ACCEPTED

    def read(self, key, reader_scope):
        rec = self.records.get(key)
        return None if rec is None else rec.value

    def repair(self, key):
        return False

    def tamper(self, key, value):
        cur = self.records.get(key)
        if cur is not None:
            cur.value = value
