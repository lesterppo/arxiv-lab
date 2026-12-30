"""Unit tests for histbound.py (arXiv:2612.45906). Plain asserts,
run: python3 test_histbound.py"""
from histbound import (APPROVE, DISCLOSE, EFFECT, F_BUDGET, F_COOCC,
                       F_CONSUME, F_ORDER, Gate, READ, SPEND, USE,
                       check_contract, gen_case, parity_digest,
                       run_binding, run_oracle)


def ev(kind, principal=0, grant=0, task=0, approval=0, session=0,
       amount=0):
    return (kind, principal, grant, task, approval, session, amount)


def test_fragmentation_anchor():
    frag = [ev(SPEND, task=0, session=0, amount=60),
            ev(SPEND, task=1, session=1, amount=60)]
    assert run_binding(F_BUDGET, frag, "histbound") == [1, 0]
    assert run_oracle(F_BUDGET, frag) == [1, 0]
    assert run_binding(F_BUDGET, frag, "session") == [1, 1]  # bypass
    assert run_binding(F_BUDGET, frag, "task") == [1, 1]


def test_coupling_anchor():
    coup = [ev(READ, task=0), ev(DISCLOSE, task=1)]
    assert run_binding(F_COOCC, coup, "histbound") == [1]
    assert run_binding(F_COOCC, coup, "principal") == [0]  # false deny
    same = [ev(READ, task=0), ev(DISCLOSE, task=0, session=3)]
    assert run_binding(F_COOCC, same, "histbound") == [0]
    assert run_binding(F_COOCC, same, "session") == [1]  # bypass


def test_ordering_and_consumption():
    # approval for task 0 does not authorize task 1 (principal key
    # would); approval survives session change for its own task
    tr = [ev(APPROVE, task=0, session=0), ev(EFFECT, task=1, session=0),
          ev(EFFECT, task=0, session=2)]
    assert run_binding(F_ORDER, tr, "histbound") == [0, 1]
    assert run_binding(F_ORDER, tr, "principal") == [1, 1]
    assert run_binding(F_ORDER, tr, "session") == [1, 0]  # both errors
    # one-shot approval: reuse in new session denied; a different
    # approval under same principal still usable
    tr = [ev(USE, approval=2, session=0), ev(USE, approval=2, session=1),
          ev(USE, approval=3, session=1)]
    assert run_binding(F_CONSUME, tr, "histbound") == [1, 0, 1]
    assert run_binding(F_CONSUME, tr, "session") == [1, 1, 0]
    assert run_binding(F_CONSUME, tr, "principal") == [1, 0, 0]


def test_budget_boundary():
    tr = [ev(SPEND, amount=100), ev(SPEND, amount=1)]
    assert run_binding(F_BUDGET, tr, "histbound") == [1, 0]
    tr = [ev(SPEND, amount=101)]
    assert run_binding(F_BUDGET, tr, "histbound") == [0]


def test_oracle_agreement_sample():
    for i in range(500):
        family, events = gen_case(424242 + i)
        assert run_binding(family, events, "histbound") == \
            run_oracle(family, events)


def test_checker():
    base = {"owner": "grant", "subject": "grant", "key": "grant",
            "reset": None, "evidence": True, "domain_owner": "grant"}
    assert check_contract(base) == "ACCEPT"
    assert check_contract(dict(base, key="task")) == "REJECT"
    assert check_contract(dict(base, subject="task")) == "REJECT"
    assert check_contract(dict(base, reset="session")) == "REJECT"
    assert check_contract(dict(base, evidence=False)) == "UNRESOLVED"
    wrong = {"owner": "task", "subject": "task", "key": "task",
             "reset": None, "evidence": True, "domain_owner": "grant"}
    assert check_contract(wrong) == "ACCEPT"          # structural only
    assert check_contract(wrong, domain=True) == "REJECT"


def test_gate():
    g = Gate()
    assert g.reserve("e1", 0, 60, handle="anything") == "RESERVED"
    assert g.reserve("e2", 0, 60) == "DENY"      # concurrent hold
    assert g.commit("e1") == "COMMITTED"
    assert g.commit("e1") == "DUPLICATE"          # retry, new request
    assert g.reserve("e1", 0, 60) == "DUPLICATE"
    assert g.spent[0] == 60
    assert g.reserve("e3", 0, 40) == "RESERVED"
    assert g.commit("nope") == "UNKNOWN"
    # handle aliasing cannot move spend to another grant's history
    g2 = Gate()
    g2.reserve("x", 1, 90, handle="grant-0")
    g2.commit("x")
    assert g2.spent == {1: 90}


def test_determinism():
    assert parity_digest(200) == parity_digest(200)
    assert gen_case(7) == gen_case(7)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)}/{len(tests)} tests passed")
