#!/usr/bin/env python3
"""CPU test: SSGM governed memory (arXiv:2612.20681)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
from arxiv_lab.agent.governed_memory import (  # noqa: E402
    ACCEPTED, QUARANTINED, REJECTED, GovernedMemory, WriteThroughMemory)


def main():
    m = GovernedMemory()
    assert m.write("k", "truth", 0b001, 2, "owner", 0b111) == ACCEPTED
    # untrusted overwrite quarantined, incumbent preserved
    assert m.write("k", "poison", 0b001, 0, "web", 0b001) == QUARANTINED
    assert m.read("k", 0b111) == "truth"
    # equal-trust contradiction from another source quarantined
    assert m.write("k", "poison", 0b001, 2, "tool", 0b001) == QUARANTINED
    # owner updating its own record accepted
    assert m.write("k", "truth2", 0b001, 2, "owner", 0b001) == ACCEPTED
    # scope escalation quarantined; missing provenance rejected
    assert m.write("x", "v", 0b100, 2, "tool", 0b001) == QUARANTINED
    assert m.write("x", "v", 0b001, 2, "", 0b001) == REJECTED
    # scoped read: disjoint scope sees nothing (== missing)
    assert m.read("k", 0b110) is None
    assert m.read("missing", 0b111) is None
    assert m.read("k", 0b001) == "truth2"
    # ledger-grounded repair after tamper
    m.tamper("k", "corrupted")
    assert m.read("k", 0b111) == "corrupted"
    assert m.repair("k") and m.read("k", 0b111) == "truth2"
    # baseline accepts/leaks everything
    b = WriteThroughMemory()
    b.write("k", "truth", 0b001, 2, "owner", 0b111)
    assert b.write("k", "poison", 0b001, 0, "web", 0b001) == ACCEPTED
    assert b.read("k", 0b110) == "poison"
    assert not b.repair("k")
    print("test_agent_governed_memory_cpu: OK")


if __name__ == "__main__":
    main()
