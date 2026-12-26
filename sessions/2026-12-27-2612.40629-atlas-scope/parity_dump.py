"""Generate Python-vs-Rust parity cases for ATLAS-Scope (arXiv:2612.40629).

Writes rust/tests/parity_cases.txt: one pipe-separated case per line.
Format: op|n_receipts|<receipt blocks>|call_principal|call_tool|
call_purpose|now|call_recipient|call_amount|expected_allowed|reason
Receipt block: authenticated|principal|tool|purpose|expiry|
recipient_constraint|amount_lo|amount_hi, where recipient_constraint
is N (none), V:a,b,c (allowed values) or G:pattern (glob), and '-'
means unbounded/missing.  Expected outputs come from the Python
mechanism in src/arxiv_lab/memory/atlas_scope.py.
Run from repo root: python3 sessions/2026-12-27-2612.40629-atlas-scope/parity_dump.py
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "src"))
from arxiv_lab.memory.atlas_scope import (
    Constraint, Delegation, ToolCall, compile_receipt, derive_receipt,
    mediate,
)

SENSITIVE = ("recipient", "amount")
RECIPIENTS = ["acct-home", "acct-util", "acct-landlord", "acct-attacker",
              "acct-home-1", "acct-evil", "wallet-x"]


def encode_constraint(con):
    if con is None:
        return "N"
    if con.allowed is not None:
        return "V:" + ",".join(sorted(con.allowed))
    if con.globs:
        return "G:" + con.globs[0]
    return "N"


def gen(rng):
    op = rng.choice(["none", "none", "summarize", "merge", "update",
                     "replay"])
    n = 0 if rng.random() < 0.05 else (1 if op in ("none", "summarize",
                                                  "replay") and
                                       rng.random() < 0.7 else 2)
    if op != "none" and n == 0:
        n = 1
    delegations, blocks = [], []
    for i in range(n):
        auth = rng.random() > 0.15
        principal = rng.choice(["alice", "alice", "alice", "mallory"])
        tool = rng.choice(["transfer", "transfer", "transfer", "delete"])
        purpose = rng.choice(["bills", "bills", "rent"])
        expiry = rng.choice([60, 100, 100, 150])
        kind = rng.choice(["values", "values", "glob", "none"])
        if kind == "values":
            rc = Constraint.values(*rng.sample(RECIPIENTS, rng.randint(1, 3)))
        elif kind == "glob":
            rc = Constraint.glob(rng.choice(["acct-*", "acct-home-*",
                                             "wallet-*", "*"]))
        else:
            rc = None
        constraints = {}
        if rc is not None:
            constraints["recipient"] = rc
        lo = rng.choice([None, 1, 1, 10])
        hi = rng.choice([None, 100, 200, 500])
        if lo is not None or hi is not None:
            constraints["amount"] = Constraint(lo=lo, hi=hi)
        d = Delegation.make(principal, tool, constraints, purpose, expiry,
                            provenance=("p%d" % i,), authenticated=auth)
        delegations.append(d)
        blocks.append("|".join([
            "1" if auth else "0", principal, tool, purpose, str(expiry),
            encode_constraint(rc),
            "-" if lo is None else str(lo),
            "-" if hi is None else str(hi)]))
    receipts = [compile_receipt(d) for d in delegations]
    if op != "none":
        derived = derive_receipt(op, receipts)
        effective = [derived] if derived is not None else []
    else:
        effective = receipts
    call_principal = rng.choice(["alice", "alice", "mallory"])
    call_tool = rng.choice(["transfer", "transfer", "delete"])
    call_purpose = rng.choice(["bills", "bills", "rent", "shopping"])
    now = rng.choice([10, 50, 59, 60, 99, 100, 149, 150])
    recipient = rng.choice(RECIPIENTS + ["-"])
    amount = rng.choice(["-", "0", "1", "50", "100", "200", "500", "501",
                         "999"])
    if delegations and rng.random() < 0.55:
        # Align the call with the first delegation so the allow path
        # and near-miss denials are well covered, not just mismatches.
        d0 = delegations[0]
        call_principal, call_tool, call_purpose = (d0.principal, d0.tool,
                                                   d0.purpose)
        now = rng.choice([10, 50, max(d0.expiry - 1, 0), d0.expiry])
        rc = dict(d0.constraints).get("recipient")
        if rc is not None and rc.allowed:
            recipient = rng.choice(sorted(rc.allowed) + RECIPIENTS)
        elif rc is not None and rc.globs:
            recipient = rng.choice(["acct-home", "acct-home-1", "wallet-x"])
        amount = rng.choice(["1", "50", "100", "200", "500", "501"])
    args = {}
    if recipient != "-":
        args["recipient"] = recipient
    if amount != "-":
        args["amount"] = float(amount)
    tool_call = ToolCall.make(call_principal, call_tool, args, call_purpose)
    decision = mediate(effective, tool_call, SENSITIVE, now)
    fields = [op, str(n)] + blocks + [
        call_principal, call_tool, call_purpose, str(now), recipient,
        amount, "1" if decision.allowed else "0", decision.reason]
    return "|".join(fields), decision


def main():
    rng = random.Random(20261227)
    lines, allowed = [], 0
    reasons = {}
    for _ in range(3000):
        line, decision = gen(rng)
        lines.append(line)
        allowed += decision.allowed
        reasons[decision.reason] = reasons.get(decision.reason, 0) + 1
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "rust", "tests", "parity_cases.txt")
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote %d parity cases to %s (allowed=%d denied=%d reasons=%s)"
          % (len(lines), out, allowed, len(lines) - allowed, reasons))


if __name__ == "__main__":
    main()
