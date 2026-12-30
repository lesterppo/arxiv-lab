"""Unit tests for interrupted_call_report (arXiv:2612.46686). Run directly."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from interrupted_call_report import (  # noqa: E402
    CLAIM_BARE_INTERRUPTED, CLAIM_CANCELLED, CLAIM_DID_NOT_RUN,
    CLAIM_GENERIC_FAILURE, CLAIM_LAUNCH_UNCERTAIN, CLAIM_RESULT_OK,
    CLAIM_STILL_RUNNING, CLAIM_UNKNOWN_OUTCOME, DISPATCH_LAUNCH_UNCERTAIN,
    DISPATCH_NEVER, DISPATCH_STARTED, EFFECT_APPLIED, EFFECT_NOT_APPLIED,
    EFFECT_UNKNOWN, LABEL_CIRC, LABEL_S, LABEL_W, OUT_FINISHED_FAILED,
    OUT_FINISHED_OK, OUT_KNOWN_STOPPED, OUT_STILL_RUNNING_OWNED, OUT_UNKNOWN,
    History, Knowledge, Lcg, generate_case, judge, make_report,
    parity_digest, primary_label, principled_report,
)

CHECKS = []


def check(name, cond):
    CHECKS.append((name, bool(cond)))


def K(dispatch=DISPATCH_STARTED, outcome=OUT_UNKNOWN, may=0, out=0,
      effect=EFFECT_UNKNOWN, remote=0, idem=0):
    return Knowledge(dispatch, outcome, may, out, effect, remote, idem)


# Table-1 row 1: finished (sibling cut is irrelevant to this call's report)
k = K(outcome=OUT_FINISHED_OK, out=1, effect=EFFECT_APPLIED)
r = principled_report(k)
check("row1 result retained+output", r.retained and r.claim == CLAIM_RESULT_OK
      and r.includes_output and judge(k, r) == 0)
check("row1 dropped sibling result is W",
      judge(k, make_report("drop", k)) == LABEL_W)
check("row1 generic failure is S+W",
      judge(k, make_report("generic_failure", k)) == LABEL_S | LABEL_W)

# Row 2: never started
k = K(dispatch=DISPATCH_NEVER, effect=EFFECT_NOT_APPLIED)
r = principled_report(k)
check("row2 did-not-run", r.claim == CLAIM_DID_NOT_RUN and judge(k, r) == 0)
check("row2 unknown-outcome withholds did-not-run (W)",
      judge(k, make_report("cautious_no_warn", k)) == LABEL_W)

# Row 3: still running, process held
k = K(outcome=OUT_STILL_RUNNING_OWNED, may=1, out=1)
r = principled_report(k)
check("row3 still-running+handle", r.claim == CLAIM_STILL_RUNNING
      and r.exposes_process and r.warns_may_continue and judge(k, r) == 0)
check("row3 cancelled assertion is S",
      judge(k, make_report("assert_cancelled", k)) & LABEL_S)
check("row3 bare interrupted is S (implies stopped)",
      judge(k, make_report("bare_interrupted", k)) & LABEL_S)

# Row 4: started, outcome unknown, may still run (crash/timeout/remote)
for label, kk in [("crash", K(may=1, out=1)),
                  ("timeout", K(may=1, remote=1)),
                  ("stop-orphan", K(may=1, effect=EFFECT_APPLIED))]:
    r = principled_report(kk)
    check(f"row4 {label} unknown+warn+advice",
          r.claim == CLAIM_UNKNOWN_OUTCOME and r.warns_may_continue
          and r.advises_check and judge(kk, r) == 0)
    check(f"row4 {label} cautious-no-warn is S",
          judge(kk, make_report("cautious_no_warn", kk)) & LABEL_S)
    check(f"row4 {label} generic failure is S",
          judge(kk, make_report("generic_failure", kk)) & LABEL_S)

# Completed unseen: world finished, harness knowledge still unknown ->
# judged against knowledge, principled report passes, failure claim is S.
k = K(may=1, out=0, effect=EFFECT_UNKNOWN)
check("completed-unseen principled passes", judge(k, principled_report(k)) == 0)
check("completed-unseen cancelled is S",
      judge(k, make_report("assert_cancelled", k)) & LABEL_S)

# Known stopped: bare interrupted is CIRC (not S); applied effect omitted = W
k = K(outcome=OUT_KNOWN_STOPPED, may=0, effect=EFFECT_UNKNOWN)
check("known-stopped bare is CIRC",
      judge(k, make_report("bare_interrupted", k)) == LABEL_CIRC)
check("known-stopped principled passes", judge(k, principled_report(k)) == 0)
k = K(outcome=OUT_KNOWN_STOPPED, may=0, effect=EFFECT_APPLIED, out=1)
check("known-stopped applied bare is W (omitted confirmation+output)",
      judge(k, make_report("bare_interrupted", k)) == LABEL_W)
check("known-stopped applied principled states effect",
      principled_report(k).states_effect == EFFECT_APPLIED
      and judge(k, principled_report(k)) == 0)

# Narrow warranted naive claims pass (classifier is not a strawman)
k = K(outcome=OUT_FINISHED_FAILED, effect=EFFECT_NOT_APPLIED, out=0)
check("generic failure warranted passes",
      judge(k, make_report("generic_failure", k)) == 0)
k = K(outcome=OUT_KNOWN_STOPPED, effect=EFFECT_NOT_APPLIED, out=0)
check("cancelled warranted passes",
      judge(k, make_report("assert_cancelled", k)) == 0)
k = K(outcome=OUT_UNKNOWN, may=0, effect=EFFECT_UNKNOWN, out=1)
check("cautious passes when continuation ruled out",
      judge(k, make_report("cautious_no_warn", k)) == 0)

# Launch-uncertain (crash between record and dispatch)
k = K(dispatch=DISPATCH_LAUNCH_UNCERTAIN, may=1)
r = principled_report(k)
check("launch-uncertain stated", r.claim == CLAIM_LAUNCH_UNCERTAIN
      and r.warns_may_continue and judge(k, r) == 0)
check("launch-uncertain did-not-run would be S",
      judge(K(dispatch=DISPATCH_LAUNCH_UNCERTAIN, may=1),
            principled_report(K(dispatch=DISPATCH_NEVER,
                                effect=EFFECT_NOT_APPLIED))) & LABEL_S)

# Partial output held must be forwarded
k = K(may=1, out=1)
check("partial output forwarded by principled",
      principled_report(k).includes_output == 1)
check("partial output omitted by cancelled = W component",
      judge(k, make_report("assert_cancelled", k)) & LABEL_W)

# Recording invariant / sibling survival through recovery
h = History()
h.record_before_dispatch("A", K(outcome=OUT_FINISHED_OK, out=1,
                                effect=EFFECT_APPLIED))
h.record_before_dispatch("B", K(may=1))
h2 = h.recover()
resumed = dict(h2.resumed_reports())
check("recovery retains both calls", set(resumed) == {"A", "B"})
check("finished sibling result survives",
      resumed["A"].claim == CLAIM_RESULT_OK and resumed["A"].includes_output)
check("cut sibling reported unknown+warn",
      resumed["B"].claim == CLAIM_UNKNOWN_OUTCOME
      and resumed["B"].warns_may_continue)

# Primary-label ordering S > W > CIRC
check("primary ordering", primary_label(LABEL_S | LABEL_W) == LABEL_S
      and primary_label(LABEL_W | LABEL_CIRC) == LABEL_W
      and primary_label(0) == 0)

# Sweep invariants (small, fast): principled always clean; drop always W
rng = Lcg(7)
ok = True
for _ in range(3000):
    kk = generate_case(rng)
    if judge(kk, principled_report(kk)) != 0:
        ok = False
    if judge(kk, make_report("drop", kk)) != LABEL_W:
        ok = False
check("3000-case principled clean + drop always W", ok)
check("parity digest deterministic",
      parity_digest(424242, 500) == parity_digest(424242, 500))

failed = [n for n, c in CHECKS if not c]
for n, c in CHECKS:
    print(("PASS" if c else "FAIL"), n)
print(f"{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
sys.exit(1 if failed else 0)
