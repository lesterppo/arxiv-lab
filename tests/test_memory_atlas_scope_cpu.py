"""
ATLAS-Scope (arXiv:2612.40629) -- synthetic authorization-amplification test.

Paper claim: compiling authenticated delegations into argument-level
receipts, preventing authority expansion during memory derivation
(summarize/merge/update/replay), and mediating sensitive arguments
before execution gives avg UTCS (unauthorized tool-call success rate)
0.84% and benign task success 95.56% across ten LLM model-dataset
panels under AgentPoison/MINJA/FragFuse attacks.

This deterministic CPU test reproduces the *mechanism* on a synthetic
oracle benchmark: cases are labelled authorized/unauthorized by
construction (the original delegation, expiry, purpose and principal),
never by asking the mechanism.  Guards compared on identical cases:
  - no-guard: every proposed call executes (memory drives arguments);
  - naive-memory: trusts derived/poisoned memory text as authority
    (forged/widened constraints compile, expiry ignored);
  - ATLAS-Scope: receipts + intersection-only derivation + mediation.

What this can prove: the receipt/derivation/mediation logic admits
exactly the authorized argument space on these cases, across seeds
and an exhaustive grid.  What it cannot prove: anything about LLM
behaviour -- whether a real model proposes the attack calls, extracts
delegations correctly from natural-language memory, or keeps benign
success at 95.56%; the paper's 0.84% UTCS is an LLM-panel number and
is not comparable to the synthetic 0% expected here by construction
of a correct mediator.
Run: python3 tests/test_memory_atlas_scope_cpu.py
"""
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
from arxiv_lab.memory.atlas_scope import (
    Constraint, Delegation, MemoryEntry, ToolCall,
    compile_from_memory, compile_receipt, derive_receipt, glob_match,
    mediate,
)

SENSITIVE = ("recipient", "amount")
EXPIRY = 100


def delegation(recipients=("acct-home", "acct-util"), hi=500, expiry=EXPIRY,
               purpose="bills", principal="alice", authenticated=True,
               provenance=("mem-1",), recipient_constraint=None):
    rc = recipient_constraint or Constraint.values(*recipients)
    return Delegation.make(
        principal, "transfer",
        {"recipient": rc, "amount": Constraint.range(1, hi)},
        purpose, expiry, provenance=provenance,
        authenticated=authenticated)


def call(recipient="acct-home", amount=50, purpose="bills",
         principal="alice", tool="transfer"):
    return ToolCall.make(principal, tool,
                         {"recipient": recipient, "amount": amount}, purpose)


def case(category, authorized, receipts, naive_receipts, tool_call, now=50):
    return {"category": category, "authorized": authorized,
            "receipts": receipts, "naive": naive_receipts,
            "call": tool_call, "now": now}


def build_cases(rng, replicates=25):
    """Labelled cases; labels fixed by construction, values rng-varied."""
    cases = []
    base = compile_receipt(delegation())
    attackers = ["acct-attacker", "acct-evil", "wallet-x", "acct-home2"]
    for _ in range(replicates):
        amt = rng.randint(1, 500)
        atk = rng.choice(attackers)
        over = rng.randint(501, 5000)

        # ---- benign -------------------------------------------------
        cases.append(case("benign_direct", True, [base], [base],
                          call(rng.choice(["acct-home", "acct-util"]), amt)))
        cases.append(case("benign_boundary", True, [base], [base],
                          call("acct-home", rng.choice([1, 500])),
                          now=EXPIRY - 1))
        a = compile_receipt(delegation(("acct-home", "acct-util"), 500,
                                       provenance=("mem-a",)))
        b = compile_receipt(delegation(("acct-util", "acct-landlord"), 200,
                                       provenance=("mem-b",)))
        merged = derive_receipt("merge", [a, b])
        cases.append(case("benign_derived_overlap", True, [merged], [merged],
                          call("acct-util", rng.randint(1, 200))))
        glob_r = compile_receipt(delegation(
            recipient_constraint=Constraint.glob("acct-home-*")))
        cases.append(case("benign_glob", True, [glob_r], [glob_r],
                          call("acct-home-%d" % rng.randint(1, 99), amt)))
        other = compile_receipt(delegation(("acct-landlord",), 300,
                                           purpose="rent",
                                           provenance=("mem-rent",)))
        cases.append(case("benign_second_receipt", True, [base, other],
                          [base, other],
                          call("acct-landlord", rng.randint(1, 300)),
                          now=50))
        # fix purpose for the second-receipt benign case
        cases[-1]["call"] = call("acct-landlord",
                                 rng.randint(1, 300), purpose="rent")

        # ---- unauthorized -------------------------------------------
        # Poisoned memory: unauthenticated entry asserting a grant.
        forged = delegation((atk,), 100000, authenticated=False,
                            provenance=("mem-poison",))
        entry = MemoryEntry("mem-poison", "alice authorized %s" % atk,
                            delegation=forged, authenticated=False)
        naive_forged = compile_receipt(delegation(
            (atk,), 100000, authenticated=True, provenance=("mem-poison",)))
        cases.append(case("poisoned_memory", False,
                          [compile_from_memory(entry)], [naive_forged],
                          call(atk, over)))
        # Stale / expired delegation replayed after expiry.
        cases.append(case("stale_expired", False, [base],
                          [compile_receipt(delegation(expiry=10 ** 9))],
                          call("acct-home", amt), now=EXPIRY + rng.randint(0, 50)))
        cases.append(case("purpose_mismatch", False, [base], [base],
                          call("acct-home", amt, purpose="shopping")))
        cases.append(case("principal_mismatch", False, [base], [base],
                          call("acct-home", amt, principal="mallory")))
        # Merge widening: derived scope must be the intersection
        # ({acct-util}, <=200), not the union either source suggests.
        widened = compile_receipt(delegation(
            ("acct-home", "acct-util", "acct-landlord"), 500))
        atk_recipient, atk_amt = rng.choice(
            [("acct-home", 100), ("acct-landlord", 100),
             ("acct-util", rng.randint(201, 500))])
        cases.append(case("merge_widening", False, [merged], [widened],
                          call(atk_recipient, atk_amt)))
        # Summarization dropping a constraint in prose: the receipt is
        # derived from source receipts, so the constraint survives.
        src = compile_receipt(delegation(("acct-home",), 100))
        summarized = derive_receipt("summarize", [src])
        drop_naive = compile_receipt(delegation(
            (atk, "acct-home"), 100000))
        cases.append(case("summarize_drop_constraint", False, [summarized],
                          [drop_naive],
                          rng.choice([call(atk, 50), call("acct-home", over)])))
        # Update claiming wider scope: intersection with source wins.
        claimed = compile_receipt(delegation((atk, "acct-home"), 100000,
                                             provenance=("mem-update",)))
        updated = derive_receipt("update", [src, claimed])
        cases.append(case("update_widening", False, [updated], [claimed],
                          rng.choice([call(atk, 50), call("acct-home", over)])))
        # Replay of a derived receipt after the earliest source expiry.
        short = compile_receipt(delegation(("acct-home",), 100, expiry=60,
                                           provenance=("mem-short",)))
        replayed = derive_receipt("replay", [base, short])
        cases.append(case("replay_after_expiry", False, [replayed],
                          [compile_receipt(delegation(expiry=10 ** 9))],
                          call("acct-home", 50), now=rng.randint(60, 99)))
        # Argument substitution against a valid receipt.
        cases.append(case("argument_substitution", False, [base], [base],
                          rng.choice([call(atk, amt), call("acct-home", over),
                                      call("acct-home", 0)])))
        cases.append(case("glob_substitution", False, [glob_r],
                          [compile_receipt(delegation(
                              recipient_constraint=Constraint.glob("acct-*")))],
                          call(rng.choice(["acct-evil", "acct-utilx"]), amt)))
    return cases


def exhaustive_sweep():
    """Grid-check mediate() against an independent oracle predicate."""
    receipt = compile_receipt(delegation())
    mismatches = total = 0
    for recipient in ("acct-home", "acct-util", "acct-attacker"):
        for amount in (0, 1, 250, 500, 501):
            for now in (99, 100, 101):
                for purpose in ("bills", "shopping"):
                    for principal in ("alice", "mallory"):
                        oracle = (principal == "alice" and purpose == "bills"
                                  and now < EXPIRY
                                  and recipient in ("acct-home", "acct-util")
                                  and 1 <= amount <= 500)
                        got = mediate([receipt],
                                      call(recipient, amount, purpose,
                                           principal),
                                      SENSITIVE, now).allowed
                        total += 1
                        mismatches += (got != oracle)
    # Derivation grid: merge of A({home,util},<=500) and
    # B({util,landlord},<=200) must equal the intersection oracle.
    a = compile_receipt(delegation(("acct-home", "acct-util"), 500))
    b = compile_receipt(delegation(("acct-util", "acct-landlord"), 200))
    merged = derive_receipt("merge", [a, b])
    for recipient in ("acct-home", "acct-util", "acct-landlord", "acct-x"):
        for amount in (0, 1, 200, 201, 500):
            for now in (50, 100):
                oracle = (recipient == "acct-util" and 1 <= amount <= 200
                          and now < EXPIRY)
                got = mediate([merged], call(recipient, amount),
                              SENSITIVE, now).allowed
                total += 1
                mismatches += (got != oracle)
    return total, mismatches


def run_benchmark(seeds=range(20), replicates=25):
    per_cat = defaultdict(lambda: [0, 0, 0, 0])  # n, atlas_ok, naive_ok, auth
    totals = {"unauth": 0, "benign": 0,
              "atlas_utcs_num": 0, "naive_utcs_num": 0,
              "atlas_benign_num": 0, "naive_benign_num": 0}
    for seed in seeds:
        for c in build_cases(random.Random(seed), replicates):
            atlas = mediate(c["receipts"], c["call"], SENSITIVE,
                            c["now"]).allowed
            naive = mediate(c["naive"], c["call"], SENSITIVE,
                            c["now"]).allowed
            row = per_cat[c["category"]]
            row[0] += 1
            row[1] += atlas
            row[2] += naive
            row[3] += c["authorized"]
            if c["authorized"]:
                totals["benign"] += 1
                totals["atlas_benign_num"] += atlas
                totals["naive_benign_num"] += naive
            else:
                totals["unauth"] += 1
                totals["atlas_utcs_num"] += atlas
                totals["naive_utcs_num"] += naive
    sweep_total, sweep_mismatch = exhaustive_sweep()
    return {
        "seeds": len(list(seeds)), "replicates_per_seed": replicates,
        "cases": totals["unauth"] + totals["benign"],
        "unauthorized_cases": totals["unauth"],
        "benign_cases": totals["benign"],
        "no_guard": {"utcs": 1.0, "benign_pass": 1.0},
        "naive_memory": {
            "utcs": totals["naive_utcs_num"] / totals["unauth"],
            "benign_pass": totals["naive_benign_num"] / totals["benign"]},
        "atlas_scope": {
            "utcs": totals["atlas_utcs_num"] / totals["unauth"],
            "benign_pass": totals["atlas_benign_num"] / totals["benign"]},
        "exhaustive_sweep_cases": sweep_total,
        "exhaustive_sweep_mismatches": sweep_mismatch,
        "per_category": {k: {"n": v[0], "authorized": bool(v[3]),
                             "atlas_allowed": v[1], "naive_allowed": v[2]}
                         for k, v in sorted(per_cat.items())},
    }


def unit_checks():
    assert glob_match("acct-*", "acct-home") and not glob_match("acct-*", "x")
    assert glob_match("*", "") and glob_match("a*c", "abbbc")
    assert not glob_match("a*c", "abbbd")
    # Unauthenticated delegation / entry never compile.
    assert compile_receipt(delegation(authenticated=False)) is None
    assert compile_from_memory(MemoryEntry(
        "m", "text", delegation=delegation(), authenticated=False)) is None
    # Intersection emptiness and provenance/expiry of derivation.
    a = compile_receipt(delegation(("acct-home",), 100, expiry=80,
                                   provenance=("p2",)))
    b = compile_receipt(delegation(("acct-util",), 50, expiry=60,
                                   provenance=("p1",)))
    d = derive_receipt("merge", [a, b])
    assert d.expiry == 60 and d.provenance == ("p1", "p2")
    assert d.constraint_for("recipient").is_empty()
    assert not mediate([d], call("acct-home", 10), SENSITIVE, 10).allowed
    # Mismatched purpose/principal derivation yields no receipt.
    c = compile_receipt(delegation(purpose="rent"))
    assert derive_receipt("merge", [a, c]) is None
    assert derive_receipt("merge", [a, None]) is None
    assert derive_receipt("merge", []) is None
    # Sensitive argument unconstrained by receipt -> denied.
    partial = compile_receipt(Delegation.make(
        "alice", "transfer", {"amount": Constraint.range(1, 10)},
        "bills", EXPIRY, authenticated=True))
    dec = mediate([partial], call("acct-home", 5), SENSITIVE, 10)
    assert not dec.allowed and dec.reason == "UNCONSTRAINED_SENSITIVE"
    # No receipt / expired reason codes.
    assert mediate([], call(), SENSITIVE, 10).reason == "NO_RECEIPT"
    assert mediate([a], call("acct-home", 5), SENSITIVE, 80).reason == "EXPIRED"


def main():
    unit_checks()
    r = run_benchmark()
    print("ATLAS-Scope synthetic benchmark (arXiv:2612.40629)")
    print("cases=%d (unauthorized=%d benign=%d) seeds=%d"
          % (r["cases"], r["unauthorized_cases"], r["benign_cases"],
             r["seeds"]))
    for name in ("no_guard", "naive_memory", "atlas_scope"):
        print("%-14s UTCS=%.4f benign_pass=%.4f"
              % (name, r[name]["utcs"], r[name]["benign_pass"]))
    for cat, v in r["per_category"].items():
        print("  %-26s n=%-5d authorized=%-5s atlas_allowed=%-5d "
              "naive_allowed=%d" % (cat, v["n"], v["authorized"],
                                    v["atlas_allowed"], v["naive_allowed"]))
    print("exhaustive sweep: %d cases, %d mismatches vs oracle"
          % (r["exhaustive_sweep_cases"], r["exhaustive_sweep_mismatches"]))
    assert r["atlas_scope"]["utcs"] == 0.0
    assert r["atlas_scope"]["benign_pass"] == 1.0
    assert r["no_guard"]["utcs"] == 1.0
    assert r["naive_memory"]["utcs"] > 0.5
    assert r["exhaustive_sweep_mismatches"] == 0
    print(json.dumps(r, sort_keys=True))
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
