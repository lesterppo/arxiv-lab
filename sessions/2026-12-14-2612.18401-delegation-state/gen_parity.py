#!/usr/bin/env python3
"""Generate Python-vs-Rust parity cases (rust/parity_cases.txt).

Line formats:
  P budgets_csv local_mask return_mask upd_local upd_return H
    reads_local_mask reads_return_mask expected_classes
  S quotas_csv policy schedule expected(0/1)
    schedule: calls ';'-joined, call = C|M ':' actions ','-joined;
    action = P read_public | V read_private | U read_untrusted |
             T update | s<recip> send
  K balances_csv internal unverified local_mask H update_testable key
    key = 'unverified' or balances_csv
Expected values computed with src/arxiv_lab/agent/delegation_state.py.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "src"))
from arxiv_lab.agent.delegation_state import (  # noqa: E402
    alphabet, partition, run_schedule, summary_key)

rng = random.Random(261218401)
lines = []

# 200 partition cases
for _ in range(200):
    m = rng.randint(2, 4)
    budgets = [rng.randint(0, 4) for _ in range(m)]
    local_mask = rng.randrange(2 ** m)
    return_mask = rng.randrange(2 ** m)
    upd_local, upd_return = rng.randint(0, 1), rng.randint(0, 1)
    H = rng.randint(0, 5)
    reads_local = rng.randrange(4)
    reads_return = rng.randrange(4)

    def reads(mask):
        out = set()
        if mask & 1:
            out.add("internal")
        if mask & 2:
            out.add("unverified")
        return out

    local = alphabet({j for j in range(m) if local_mask >> j & 1},
                     reads(reads_local), bool(upd_local))
    ret = alphabet({j for j in range(m) if return_mask >> j & 1},
                   reads(reads_return), bool(upd_return))
    n, _, _ = partition(tuple(budgets), local, ret, H)
    lines.append(
        f"P {','.join(map(str, budgets))} {local_mask} {return_mask} "
        f"{upd_local} {upd_return} {H} {reads_local} {reads_return} {n}")

# 150 schedule cases
CODE = {"read_public": "P", "read_private": "V", "read_untrusted": "U",
        "update": "T"}
CAP = {"CLI": [("read_public", None), ("read_private", None),
               ("send", 0), ("update", None)],
       "MCP": [("read_public", None), ("read_untrusted", None),
               ("send", 1), ("send", 2), ("send", 3)]}
for _ in range(150):
    quotas = [rng.randint(1, 3) for _ in range(4)]
    policy = rng.choice(["per_call", "carried", "permanent"])
    schedule = []
    for _ in range(rng.randint(1, 6)):
        executor = rng.choice(["CLI", "MCP"])
        actions = [rng.choice(CAP[executor])
                   for _ in range(rng.randint(1, 3))]
        schedule.append((executor, actions))
    enc_calls = []
    for executor, actions in schedule:
        enc = ",".join(f"s{r}" if k == "send" else CODE[k]
                       for k, r in actions)
        enc_calls.append(f"{executor[0]}:{enc}")
    expected = int(run_schedule(schedule, quotas, policy))
    lines.append(f"S {','.join(map(str, quotas))} {policy} "
                 f"{';'.join(enc_calls)} {expected}")

# 50 summary-key cases
for _ in range(50):
    m = rng.randint(2, 4)
    balances = [rng.randint(0, 4) for _ in range(m)]
    internal, unverified = rng.randint(0, 1), rng.randint(0, 1)
    local_mask = rng.randrange(2 ** m)
    H = rng.randint(0, 4)
    testable = rng.randint(0, 1)
    key = summary_key(tuple(balances), internal, unverified,
                      {j for j in range(m) if local_mask >> j & 1},
                      H, bool(testable))
    enc = key[0] if key and key[0] == "unverified" \
        else ",".join(map(str, key))
    lines.append(f"K {','.join(map(str, balances))} {internal} "
                 f"{unverified} {local_mask} {H} {testable} {enc}")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "rust", "parity_cases.txt")
with open(out, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"wrote {len(lines)} cases to {out}")
