"""Claim-level support sets for source revocation in agent memory.

arXiv:2612.28144 — memory systems that retain only which source wrote
each item (not which sources support each claim) both leak revoked
claims through shared summaries (over-retention) and lose claims other
sources still support (over-redaction); supplying support sets at
write time and pruning them at revocation removes the loss, unless a
record fuses claims needing different decisions.

Three stores over the same consolidated state:
- WriterOnlyStore: items keyed by writer; revoke deletes that
  writer's items (summary records survive if written by another).
- SupportSetStore: claim-level support sets; revoke prunes the
  source from every set; a claim is visible iff support is non-empty.
- FusedSupportStore: support sets exist but visibility is decided per
  fused record (kept whole if any claim survives).
"""
from __future__ import annotations


class _Base:
    def __init__(self):
        self.support = {}          # claim -> set of supporting sources
        self.records = {}          # record_id -> (writer, [claims])

    def add_claim(self, claim, sources):
        self.support.setdefault(claim, set()).update(sources)

    def add_record(self, record_id, writer, claims):
        self.records[record_id] = (writer, list(claims))

    def visible_claims(self):      # pragma: no cover - overridden
        raise NotImplementedError


class WriterOnlyStore(_Base):
    """Delete-by-writer: the only revocation handle is item authorship."""

    def revoke(self, source):
        self.records = {rid: (w, cs) for rid, (w, cs) in self.records.items()
                        if w != source}

    def visible_claims(self):
        out = set()
        for _w, claims in self.records.values():
            out.update(claims)
        return out


class SupportSetStore(_Base):
    """Claim-level support sets, pruned at revocation."""

    def revoke(self, source):
        for claim in self.support:
            self.support[claim].discard(source)

    def visible_claims(self):
        in_records = set()
        for _w, claims in self.records.values():
            in_records.update(claims)
        return {c for c in in_records if self.support.get(c)}


class FusedSupportStore(_Base):
    """Support sets, but the keep/drop decision is per fused record."""

    def revoke(self, source):
        for claim in self.support:
            self.support[claim].discard(source)

    def visible_claims(self):
        out = set()
        for _w, claims in self.records.values():
            if any(self.support.get(c) for c in claims):
                out.update(claims)
        return out


def revocation_errors(visible, support_before, revoked):
    """(over_retained, over_redacted, n_revoked_only, n_should_survive).

    Ground truth: a claim should survive iff some source other than
    the revoked one supports it.
    """
    revoked_only = {c for c, s in support_before.items() if s == {revoked}}
    should_survive = {c for c, s in support_before.items()
                      if s - {revoked}}
    over_retained = len(visible & revoked_only)
    over_redacted = len(should_survive - visible)
    return over_retained, over_redacted, len(revoked_only), len(should_survive)
