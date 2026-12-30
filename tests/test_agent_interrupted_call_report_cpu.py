#!/usr/bin/env python3
"""CPU test: interrupted tool-call reporting (arXiv:2612.46686).

Principle: retain every started call and report exactly what the harness
knows (Table 1), judged against knowledge with S/W/CIRC departure labels.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.interrupted_call_report import (  # noqa: E402
    CLAIM_DID_NOT_RUN, CLAIM_RESULT_OK, CLAIM_UNKNOWN_OUTCOME,
    DISPATCH_LAUNCH_UNCERTAIN, DISPATCH_NEVER, DISPATCH_STARTED,
    EFFECT_APPLIED, EFFECT_NOT_APPLIED, EFFECT_UNKNOWN, LABEL_CIRC, LABEL_S,
    LABEL_W, OUT_FINISHED_OK, OUT_KNOWN_STOPPED, OUT_STILL_RUNNING_OWNED,
    OUT_UNKNOWN, History, Knowledge, Lcg, generate_case, judge, make_report,
    parity_digest, principled_report,
)

CHECKS = []


def check(name, cond):
    CHECKS.append((name, bool(cond)))


def K(dispatch=DISPATCH_STARTED, outcome=OUT_UNKNOWN, may=0, out=0,
      effect=EFFECT_UNKNOWN, remote=0, idem=0):
    return Knowledge(dispatch, outcome, may, out, effect, remote, idem)


k = K(outcome=OUT_FINISHED_OK, out=1, effect=EFFECT_APPLIED)
check("finished result retained", principled_report(k).claim == CLAIM_RESULT_OK
      and judge(k, principled_report(k)) == 0)
check("dropped finished call is W", judge(k, make_report("drop", k)) == LABEL_W)

k = K(dispatch=DISPATCH_NEVER, effect=EFFECT_NOT_APPLIED)
check("never started did-not-run",
      principled_report(k).claim == CLAIM_DID_NOT_RUN
      and judge(k, principled_report(k)) == 0)

k = K(outcome=OUT_STILL_RUNNING_OWNED, may=1, out=1)
check("still running exposed", principled_report(k).exposes_process == 1
      and judge(k, principled_report(k)) == 0)
check("cancelled while running is S",
      judge(k, make_report("assert_cancelled", k)) & LABEL_S)

k = K(may=1, out=1, remote=1)
r = principled_report(k)
check("unknown outcome warned+advised",
      r.claim == CLAIM_UNKNOWN_OUTCOME and r.warns_may_continue
      and r.advises_check and judge(k, r) == 0)
check("cautious no-warn is S",
      judge(k, make_report("cautious_no_warn", k)) & LABEL_S)

k = K(outcome=OUT_KNOWN_STOPPED, effect=EFFECT_UNKNOWN)
check("bare interrupted known-stopped is CIRC",
      judge(k, make_report("bare_interrupted", k)) == LABEL_CIRC)

k = K(dispatch=DISPATCH_LAUNCH_UNCERTAIN, may=1)
check("launch uncertain stated", judge(k, principled_report(k)) == 0)

h = History()
h.record_before_dispatch("A", K(outcome=OUT_FINISHED_OK, out=1,
                                effect=EFFECT_APPLIED))
h.record_before_dispatch("B", K(may=1))
resumed = dict(h.recover().resumed_reports())
check("recovery retains sibling result",
      resumed["A"].claim == CLAIM_RESULT_OK
      and resumed["B"].claim == CLAIM_UNKNOWN_OUTCOME)

rng = Lcg(20261230)
clean = all(judge(kk, principled_report(kk)) == 0
            for kk in (generate_case(rng) for _ in range(12000)))
check("12000-case sweep principled clean", clean)
check("parity digest matches Rust leg",
      parity_digest(424242, 3000) == 6708025672117948192)

failed = [n for n, c in CHECKS if not c]
for n, c in CHECKS:
    print(("PASS" if c else "FAIL"), n)
print(f"{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
sys.exit(1 if failed else 0)
