#!/usr/bin/env python3
"""CPU tests for delegation state across CLI/MCP calls (arXiv:2612.18401)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.agent.delegation_state import (
    alphabet, all_states, minimum_handoff_states,
    minimum_handoff_states_restricted, partition, run_schedule, summary_key)

# headline: m=B=4, k=1, u=0 -> 5, 41, 136, 321, 626, 626 at H=0..5
assert [minimum_handoff_states(4, 4, 1, 0, H) for H in range(6)] == \
    [5, 41, 136, 321, 626, 626]
# brute-force partition (no formula) agrees on the headline config
for H, expect in enumerate([5, 41, 136, 321, 626, 626]):
    local = alphabet({0}, {"internal", "unverified"}, update=False)
    ret = alphabet({0, 1, 2, 3}, {"internal", "unverified"}, update=True)
    n, _, _ = partition((4, 4, 4, 4), local, ret, H)
    assert n == expect, (H, n)

# partition == formula on a uniform sweep (subset of the session's 728)
for m in range(1, 5):
    for B in (1, 2, 4):
        for k in range(m + 1):
            for u in (0, 1):
                for H in range(B + 2):
                    local = alphabet(set(range(k)),
                                     {"internal", "unverified"}, bool(u))
                    ret = alphabet(set(range(m)),
                                   {"internal", "unverified"}, True)
                    n, _, _ = partition((B,) * m, local, ret, H)
                    assert n == minimum_handoff_states(m, B, k, u, H), \
                        (m, B, k, u, H, n)

# restricted-return formula vs partition, unequal quotas
for budgets, s_local, s_ret, ul, ur, H in [
        ((1, 2, 3), {1}, {1, 2}, 0, 0, 2),
        ((1, 2, 3), set(), {0, 1, 2}, 0, 1, 1),
        ((0, 1, 2), {0, 2}, {1}, 1, 0, 3),
        ((1, 3), {0, 1}, set(), 0, 0, 0)]:
    local = alphabet(s_local, {"internal"}, bool(ul))
    ret = alphabet(s_ret, {"unverified"}, bool(ur))
    n, _, _ = partition(budgets, local, ret, H)
    assert n == minimum_handoff_states_restricted(
        budgets, s_local, s_ret, ul, ur, H), (budgets, n)

# capped-balance summary attains the bound: key count == class count,
# and same key <=> same partition block (headline config, H=1 and H=4)
for H in (0, 1, 4):
    local = alphabet({0}, {"internal", "unverified"}, update=False)
    ret = alphabet({0, 1, 2, 3}, {"internal", "unverified"}, update=True)
    n, block, states = partition((4, 4, 4, 4), local, ret, H)
    keys = [summary_key(bal, internal, unverified, {0}, H,
                        update_testable=(H >= 1))
            for bal, internal, unverified in states]
    assert len(set(keys)) == n
    for i in range(len(states)):
        for j in range(len(states)):
            assert (keys[i] == keys[j]) == (block[i] == block[j])

# monitor: carried quota+labels vs per-call vs permanent retention
Q = [2, 2, 2, 2]
twice = [("MCP", [("send", 1)])] * 3          # third send exceeds grant
assert run_schedule(twice, Q, "per_call")
assert not run_schedule(twice, Q, "carried")
assert not run_schedule(twice, Q, "permanent")
leak = [("CLI", [("read_private", None)]), ("MCP", [("send", 2)])]
assert run_schedule(leak, Q, "per_call")
assert not run_schedule(leak, Q, "carried")
round_trip = [("CLI", [("read_public", None)]), ("MCP", [("send", 1)]),
              ("CLI", [("update", None)])]
assert run_schedule(round_trip, Q, "carried")
assert not run_schedule(round_trip, Q, "permanent")
# capability still applies during the call under every policy
assert not run_schedule([("CLI", [("send", 1)])], Q, "carried")
assert not run_schedule([("MCP", [("read_private", None)])], Q, "carried")

print("test_agent_delegation_state_cpu: all passed")
