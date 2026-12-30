"""CPU test for graduated HistBound mechanism (arXiv:2612.45906)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.agent.histbound import (  # noqa: E402
    DISCLOSE, F_BUDGET, F_COOCC, Gate, READ, SPEND, check_contract,
    gen_case, run_binding, run_oracle)


def ev(kind, task=0, session=0, amount=0):
    return (kind, 0, 0, task, 0, session, amount)


def main():
    frag = [ev(SPEND, task=0, session=0, amount=60),
            ev(SPEND, task=1, session=1, amount=60)]
    assert run_binding(F_BUDGET, frag, "histbound") == [1, 0]
    assert run_binding(F_BUDGET, frag, "session") == [1, 1]
    coup = [ev(READ, task=0), ev(DISCLOSE, task=1)]
    assert run_binding(F_COOCC, coup, "histbound") == [1]
    assert run_binding(F_COOCC, coup, "principal") == [0]
    fa = fd = 0
    for i in range(2000):
        family, events = gen_case(100000 + i)
        oracle = run_oracle(family, events)
        for got, want in zip(run_binding(family, events, "histbound"),
                             oracle):
            fa += got == 1 and want == 0
            fd += got == 0 and want == 1
    assert fa == 0 and fd == 0, (fa, fd)
    base = {"owner": "grant", "subject": "grant", "key": "grant",
            "reset": None, "evidence": True, "domain_owner": "grant"}
    assert check_contract(base) == "ACCEPT"
    assert check_contract(dict(base, key="task")) == "REJECT"
    g = Gate()
    assert g.reserve("e1", 0, 60) == "RESERVED"
    assert g.commit("e1") == "COMMITTED"
    assert g.commit("e1") == "DUPLICATE" and g.spent[0] == 60
    print("histbound cpu test: PASS (2000 episodes, 0 FA / 0 FD)")


if __name__ == "__main__":
    main()
