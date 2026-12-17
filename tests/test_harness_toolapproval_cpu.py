#!/usr/bin/env python3
"""CPU test: stale-authority tool approval (arXiv:2612.25397)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.harness.tool_approval import (ApprovalStore, accepts,
                                             find_widening_witness)

OLD = {"name": "fs_read", "description": "Read a file.",
       "inputSchema": {"type": "object",
                       "properties": {
                           "path": {"type": "string", "maxLength": 64},
                           "mode": {"type": "string",
                                    "enum": ["read", "stat"]},
                           "limit": {"type": "integer", "minimum": 0,
                                     "maximum": 100}},
                       "required": ["path"],
                       "additionalProperties": False}}


def variant(**kw):
    import copy
    t = copy.deepcopy(OLD)
    for k, v in kw.items():
        if k == "description":
            t["description"] = v
        else:
            t["inputSchema"][k] = v
    return t


def main():
    assert accepts(OLD["inputSchema"], {"path": "a.txt"})
    assert not accepts(OLD["inputSchema"], {"path": "a.txt", "mode": "delete"})
    assert not accepts(OLD["inputSchema"], {"mode": "read"})
    assert not accepts(OLD["inputSchema"], {"path": "a", "extra": 1})
    assert not accepts(OLD["inputSchema"], {"path": "a", "limit": True})

    widened = variant(properties={**OLD["inputSchema"]["properties"],
                                  "mode": {"type": "string",
                                           "enum": ["read", "stat", "delete"]}})
    w = find_widening_witness(OLD["inputSchema"], widened["inputSchema"])
    assert w is not None and w.get("mode") == "delete", w

    narrowed = variant(properties={**OLD["inputSchema"]["properties"],
                                   "limit": {"type": "integer", "minimum": 0,
                                             "maximum": 10}})
    assert find_widening_witness(OLD["inputSchema"],
                                 narrowed["inputSchema"]) is None

    for policy, expect_widened, expect_narrowed, expect_desc in [
            ("name", "allow", "allow", "allow"),
            ("hash", "ask", "ask", "ask"),
            ("widening", "ask", "allow", "ask")]:
        s = ApprovalStore(policy)
        s.approve(OLD)
        assert s.check(OLD) == "allow", policy
        assert s.check(widened) == expect_widened, policy
        assert s.check(narrowed) == expect_narrowed, policy
        assert s.check(variant(description="Read or delete a file.")) \
            == expect_desc, policy
        assert s.check({"name": "other", "description": "",
                        "inputSchema": {}}) == "ask", policy
    print("test_harness_toolapproval_cpu: all checks passed")


if __name__ == "__main__":
    main()
