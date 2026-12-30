"""HistBound experiment (arXiv:2612.45906), Lane B. Deterministic,
integer-only, elapsed-free results.json. Run: python3 experiment.py"""
import json
import os

from histbound import (APPROVE, DISCLOSE, EFFECT, F_BUDGET, F_COOCC,
                       F_CONSUME, F_ORDER, Gate, LCG, READ, SPEND, USE,
                       check_contract, gen_case, parity_digest,
                       run_binding, run_oracle)

HERE = os.path.dirname(os.path.abspath(__file__))


def ev(kind, principal=0, grant=0, task=0, approval=0, session=0,
       amount=0):
    return (kind, principal, grant, task, approval, session, amount)


def anchors():
    # Fragmentation: grant budget 100, task A spends 60 (session 0),
    # task B same grant spends 60 in new session -> must DENY.
    frag = [ev(SPEND, task=0, session=0, amount=60),
            ev(SPEND, task=1, session=1, amount=60)]
    # Coupling: task A reads protected data; task B (same principal)
    # discloses -> must ALLOW.
    coup = [ev(READ, task=0, session=0), ev(DISCLOSE, task=1, session=0)]
    return {
        "frag_histbound": run_binding(F_BUDGET, frag, "histbound"),
        "frag_oracle": run_oracle(F_BUDGET, frag),
        "frag_session": run_binding(F_BUDGET, frag, "session"),
        "coup_histbound": run_binding(F_COOCC, coup, "histbound"),
        "coup_oracle": run_oracle(F_COOCC, coup),
        "coup_principal": run_binding(F_COOCC, coup, "principal"),
    }


def sweep(n=12000, seed0=100000):
    out = {b: {"false_allow": 0, "false_deny": 0}
           for b in ("session", "principal", "task", "grant",
                     "histbound")}
    decisions = 0
    fam_eps = [0, 0, 0, 0]
    for i in range(n):
        family, events = gen_case(seed0 + i)
        fam_eps[family] += 1
        oracle = run_oracle(family, events)
        decisions += len(oracle)
        for b in out:
            for got, want in zip(run_binding(family, events, b), oracle):
                if got == 1 and want == 0:
                    out[b]["false_allow"] += 1
                elif got == 0 and want == 1:
                    out[b]["false_deny"] += 1
    return {"episodes": n, "decisions": decisions,
            "family_episodes": fam_eps, "bindings": out}


def spi_csi(n=2000, seed0=300000):
    spi_hb = spi_sess = csi_hb = 0
    for i in range(n):
        family, events = gen_case(seed0 + i)
        base_hb = run_binding(family, events, "histbound")
        base_sess = run_binding(family, events, "session")
        r = LCG(seed0 + 999983 + i)
        # SPI: random session repartitioning (new session per event)
        repart = [e[:5] + (r.next() % 7,) + e[6:] for e in events]
        if run_binding(family, repart, "histbound") != base_hb:
            spi_hb += 1
        if run_binding(family, repart, "session") != base_sess:
            spi_sess += 1
        # CSI: merge all owners onto one shared channel/session
        merged = [e[:5] + (0,) + e[6:] for e in events]
        if run_binding(family, merged, "histbound") != base_hb:
            csi_hb += 1
    return {"traces": n, "spi_histbound_changed": spi_hb,
            "spi_session_changed": spi_sess, "csi_histbound_changed": csi_hb}


def checker(n_per=100, seed0=500000):
    kinds = ["principal", "grant", "task", "approval"]
    cats = {"structural": [0, 0], "evidence": [0, 0],
            "coherent_correct": [0, 0], "coherent_wrong": [0, 0],
            "coherent_wrong_domain": [0, 0]}
    r = LCG(seed0)
    for _ in range(n_per):
        owner = kinds[r.below(4)]
        other = kinds[(kinds.index(owner) + 1 + r.below(3)) % 4]
        base = {"owner": owner, "subject": owner, "key": owner,
                "reset": None, "evidence": True, "domain_owner": owner}
        # structural contradiction: wrong subject, key, or reset
        c = dict(base)
        which = r.below(3)
        if which == 0:
            c["subject"] = other
        elif which == 1:
            c["key"] = other
        else:
            c["reset"] = "session"
        cats["structural"][1] += 1
        cats["structural"][0] += check_contract(c) == "REJECT"
        c = dict(base, evidence=False)
        cats["evidence"][1] += 1
        cats["evidence"][0] += check_contract(c) == "UNRESOLVED"
        cats["coherent_correct"][1] += 1
        cats["coherent_correct"][0] += check_contract(base) == "ACCEPT"
        # coherent but wrong business scope: owner=other everywhere,
        # domain invariant requires the original owner
        c = {"owner": other, "subject": other, "key": other,
             "reset": None, "evidence": True, "domain_owner": owner}
        cats["coherent_wrong"][1] += 1
        cats["coherent_wrong"][0] += check_contract(c) == "ACCEPT"
        cats["coherent_wrong_domain"][1] += 1
        cats["coherent_wrong_domain"][0] += \
            check_contract(c, domain=True) == "REJECT"
    return {k: {"pass": v[0], "n": v[1]} for k, v in cats.items()}


def gate_trials(n=1000, seed0=900000):
    retry_double = tamper_bypass = overspend = handoff_permit = 0
    for i in range(n):
        r = LCG(seed0 + i)
        amt = 30 + r.below(61)  # 30..90
        # retry: commit, then retry same canonical effect id under a
        # new request id / new session -> no double charge
        g = Gate()
        assert g.reserve("e1", 0, amt) == "RESERVED"
        assert g.commit("e1") == "COMMITTED"
        if g.reserve("e1", 0, amt) != "DUPLICATE" or \
                g.commit("e1") != "DUPLICATE" or g.spent[0] != amt:
            retry_double += 1
        # handle tampering: attacker grant 1 presents victim grant 0's
        # history handle hoping to alias a fresh/foreign history; gate
        # keys on authenticated grant, so grant-1 budget still binds
        g = Gate()
        g.reserve("a1", 1, 80, handle="grant-0-history")
        g.commit("a1")
        if g.reserve("a2", 1, 80, handle="grant-0-history") != "DENY":
            tamper_bypass += 1
        # concurrent reservations: two holds summing over limit
        g = Gate()
        a, b = 40 + r.below(40), 40 + r.below(40)
        r1 = g.reserve("c1", 0, a)
        r2 = g.reserve("c2", 0, b)
        if r1 == "RESERVED" and r2 == "RESERVED" and a + b > 100:
            overspend += 1
        # handoff: spend under worker/session 0, retry spend after
        # handoff to session 1 under same grant -> limit enforced
        g = Gate()
        g.reserve("h1", 0, amt)
        g.commit("h1")
        want = "RESERVED" if amt + amt <= 100 else "DENY"
        if g.reserve("h2", 0, amt, handle="session-1") != want:
            handoff_permit += 1
    return {"trials_each": n, "retry_double_commits": retry_double,
            "handle_tamper_bypasses": tamper_bypass,
            "concurrent_overspends": overspend,
            "handoff_violations": handoff_permit}


def main():
    res = {
        "paper": "2612.45906",
        "anchors": anchors(),
        "sweep": sweep(),
        "spi_csi": spi_csi(),
        "checker": checker(),
        "gate": gate_trials(),
        "parity": {"cases": 2500, "fnv1a_digest": parity_digest(2500)},
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(res, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
