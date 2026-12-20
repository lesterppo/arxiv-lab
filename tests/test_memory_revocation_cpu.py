#!/usr/bin/env python3
"""CPU tests: revocation support sets (arXiv:2612.28144)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arxiv_lab.memory.revocation import (WriterOnlyStore, SupportSetStore,
                                          FusedSupportStore, revocation_errors)

def build(cls):
    s = cls()
    s.add_claim("shared", {"a", "b"})     # survives revoking a
    s.add_claim("a_only", {"a"})          # must vanish
    s.add_claim("b_only", {"b"})
    s.add_record(0, "a", ["shared", "b_only"])   # written by a
    s.add_record(1, "b", ["a_only", "shared"])   # summary by b leaks a_only
    return s

def main():
    support = {"shared": {"a", "b"}, "a_only": {"a"}, "b_only": {"b"}}
    w = build(WriterOnlyStore); w.revoke("a")
    ret, red, _, _ = revocation_errors(w.visible_claims(), support, "a")
    assert ret == 1 and red == 1, (ret, red)          # both error kinds
    s = build(SupportSetStore); s.revoke("a")
    assert s.visible_claims() == {"shared", "b_only"}
    f = build(FusedSupportStore); f.revoke("a")
    ret, red, _, _ = revocation_errors(f.visible_claims(), support, "a")
    assert ret == 1 and red == 0, (ret, red)          # granularity caveat
    # revoking an unknown source is a no-op for support sets
    s2 = build(SupportSetStore); s2.revoke("nobody")
    assert s2.visible_claims() == {"shared", "a_only", "b_only"}
    print("test_memory_revocation_cpu OK")

if __name__ == "__main__":
    main()
