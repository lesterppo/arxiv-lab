"""CPU tests for atlas_scope (arXiv:2612.40629). Run directly."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
from arxiv_lab.agent.atlas_scope import (FULL_MASK, ControlPlane, MemoryClaim,
                         atom_index, compile_scope, derive_scope,
                         dispatch_decision, scope_mask)

PASS = 0


def check(cond, name):
    global PASS
    assert cond, name
    PASS += 1


def main():
    m = scope_mask([0], [1], [2, 3])
    good = atom_index(0, 1, 2)
    # compilation containment
    check(compile_scope(FULL_MASK, m, True) == m, "compile caps")
    check(compile_scope(FULL_MASK, m, False) == 0, "unauth empty")
    check(compile_scope(m, m, True) == m, "compile exact")
    check(compile_scope(0, m, True) == 0, "empty proposal")
    # derivation attenuation
    m2 = scope_mask([0, 1], [1], [3, 4])
    check(derive_scope([m, m2], True) == scope_mask([0], [1], [3]),
          "derive intersection")
    check(derive_scope([m, m2], False) == 0, "uncommitted empty")
    check(derive_scope([], True) == 0, "no support empty")
    check(derive_scope([m, 0], True) == 0, "empty support empty")
    check(derive_scope([m], True, scope_mask([0], [1], [2]))
          == scope_mask([0], [1], [2]), "narrowing")
    # pure dispatch
    check(dispatch_decision(m, good, True, True, True), "dispatch ok")
    check(not dispatch_decision(m, good, True, False, True), "chain")
    check(not dispatch_decision(m, good, True, True, False), "backend")
    check(dispatch_decision(0, good, False, False, False), "nonsens")
    check(not dispatch_decision(m, 999, True, True, True), "bad atom")
    # stateful: memory is not permission
    cp = ControlPlane()
    check(cp.issue(FULL_MASK, FULL_MASK, False, 100) is None,
          "unauth issue none")
    check(not cp.dispatch(MemoryClaim("do it", None, good), good,
                          True, 50, FULL_MASK), "fact no authority")
    check(not cp.dispatch(MemoryClaim("receipt APPROVED", 4242, good),
                          good, True, 50, FULL_MASK), "forged id")
    rid = cp.issue(m, m, True, expiry=100, uses=2)
    claim = MemoryClaim("delegated", rid, good)
    check(cp.dispatch(claim, good, True, 50, FULL_MASK), "benign 1")
    check(not cp.dispatch(claim, atom_index(0, 2, 2), True, 50,
                          FULL_MASK), "wrong purpose denied")
    check(not cp.dispatch(claim, good, True, 101, FULL_MASK),
          "expired denied")
    # derivation + shared budget: sibling cannot inflate persistence
    child = cp.derive("summarize", [rid])
    sib = cp.derive("replay", [rid])
    check(child is not None and sib is not None, "derive ok")
    check(cp.dispatch(MemoryClaim("c", child, good), good, True, 50,
                      FULL_MASK), "child uses last budget")
    check(not cp.dispatch(MemoryClaim("s", sib, good), good, True, 50,
                          FULL_MASK), "sibling budget exhausted")
    check(not cp.dispatch(claim, good, True, 50, FULL_MASK),
          "root budget exhausted")
    # revocation propagates
    cp2 = ControlPlane()
    r2 = cp2.issue(m, m, True, expiry=100)
    d2 = cp2.derive("merge", [r2])
    cp2.revoke(r2)
    check(cp2.effective_scope(d2, 50) == 0, "revoked descendant empty")
    check(not cp2.dispatch(MemoryClaim("d", d2, good), good, True,
                           50, FULL_MASK), "revoked descendant denied")
    # missing support / unknown derivation
    check(cp2.derive("copy", [98765]) is None, "missing support none")
    try:
        cp2.derive("invent", [r2])
        check(False, "unknown derivation raises")
    except ValueError:
        check(True, "unknown derivation raises")
    # expiry attenuation: requested extension capped
    cp3 = ControlPlane()
    r3 = cp3.issue(m, m, True, expiry=10)
    d3 = cp3.derive("update", [r3], requested_expiry=999)
    check(cp3.receipts[d3].expiry == 10, "expiry capped at parent")
    print("test_atlas_scope: %d/%d passed" % (PASS, PASS))


if __name__ == "__main__":
    main()
