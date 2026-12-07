#!/usr/bin/env python3
"""CPU test: AGER / AskCert certificate-guided reinspection (arXiv:2612.07766)."""
import itertools
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.askcert import (  # noqa: E402
    FALSE, TRUE, UNKNOWN, And, Iff, Implies, Not, Or, RuleCard, Var, Xor,
    commit, evaluate, ground, revise, run_ager,
)


def oracle_dec(formula, atoms, K):
    vals = set()
    for bits in itertools.product([False, True], repeat=len(atoms)):
        w = dict(zip(atoms, bits))
        if all(w[a] == v for a, v in K.items()):
            vals.add(evaluate(formula, w))
    return TRUE if vals == {True} else FALSE if vals == {False} else UNKNOWN


def oracle_rel(formula, atoms, K):
    out = []
    for a in atoms:
        if a in K:
            continue
        for bits in itertools.product([False, True], repeat=len(atoms)):
            w = dict(zip(atoms, bits))
            if all(w[x] == v for x, v in K.items()):
                w2 = dict(w)
                w2[a] = not w2[a]
                if evaluate(formula, w) != evaluate(formula, w2):
                    out.append(a)
                    break
    return sorted(out)


def rand_formula(rng, atoms, depth):
    if depth == 0 or rng.random() < 0.3:
        f = Var(rng.choice(atoms))
        return Not(f) if rng.random() < 0.3 else f
    op = rng.choice(["and", "or", "xor", "implies", "iff", "not"])
    if op == "not":
        return Not(rand_formula(rng, atoms, depth - 1))
    if op in ("and", "or"):
        fs = [rand_formula(rng, atoms, depth - 1) for _ in range(2)]
        return And(*fs) if op == "and" else Or(*fs)
    a = rand_formula(rng, atoms, depth - 1)
    b = rand_formula(rng, atoms, depth - 1)
    return {"xor": Xor, "implies": Implies, "iff": Iff}[op](a, b)


def main():
    # --- hand-checked Dec / Rel / certificate ---
    f = Or(And(Var("a"), Var("b")), And(Var("c"), Not(Var("d"))))
    card = RuleCard(f)
    r = card.askcert({"a": True, "b": True, "c": False})
    assert r.decision == TRUE and r.certificate == {"a": True, "b": True}
    r = card.askcert({"a": True})
    assert r.decision == UNKNOWN and r.relevant == ["b", "c", "d"]
    assert card.dec({"a": False, "c": False}) == FALSE
    assert card.askcert({"a": False, "c": False}).certificate == \
        {"a": False, "c": False}

    # --- exactness vs enumeration oracle ---
    rng = random.Random(20261207)
    decided = unknown = 0
    for _ in range(600):
        n = rng.randint(5, 8)
        atoms = [f"a{i}" for i in range(n)]
        formula = rand_formula(rng, atoms, 3)
        card = RuleCard(formula, atoms)
        K = {a: rng.random() < 0.5 for a in atoms if rng.random() < 0.5}
        result = card.askcert(K)
        assert result.decision == oracle_dec(formula, atoms, K)
        if result.decision == UNKNOWN:
            unknown += 1
            assert result.relevant == oracle_rel(formula, atoms, K)
        else:
            decided += 1
            S = result.certificate
            assert set(S.items()) <= set(K.items())
            assert oracle_dec(formula, atoms, S) == result.decision
            for a in S:  # subset-minimal: every single deletion breaks it
                trial = {x: v for x, v in S.items() if x != a}
                assert oracle_dec(formula, atoms, trial) != result.decision
        # pipeline always ends decided with a valid certificate
        src = " ".join(f"q_{a}" for a in atoms)
        ext = {a: (v, f"q_{a}") for a, v in K.items()}
        res = run_ager(card, src, lambda s: ext,
                       lambda q, s, Kk: {}, lambda q, s, Kk: {})
        assert res.decision in (TRUE, FALSE)
        assert oracle_dec(formula, atoms, res.certificate) == res.decision
    print(f"exactness 600 cases decided={decided} unknown={unknown} 0 mismatch")

    # --- provenance / asymmetry ---
    src = "The applicant is employed. The applicant has a licence."
    K, pi, rej = ground(src, {"employed": (True, "The applicant is employed."),
                              "licence": (True, "holds a licence")})
    assert K == {"employed": True} and rej == ["licence"]  # unknown, not 0
    K2, _, acc, _ = revise(K, pi, src, {"employed": (False, "paraphrase")})
    assert K2 == {"employed": True} and acc == []          # unquoted dropped
    K3, pi3, acc3, _ = revise(K, pi, src,
                              {"employed": (False,
                                            "The applicant has a licence.")})
    assert K3 == {"employed": False} and pi3["employed"] == "revised"
    K4, pi4, defaulted = commit({}, {}, src,
                                {"employed": (True, "paraphrase")},
                                ["employed", "licence"])
    assert K4 == {"employed": True, "licence": False}      # kept + defaulted
    assert pi4 == {"employed": "assumed", "licence": "assumed"}
    assert defaulted == ["licence"]                        # only Q defaulted

    # quoted revision flips the pipeline decision
    card = RuleCard(And(Var("employed"), Var("licence")))
    res = run_ager(
        card, src,
        lambda s: {"employed": (True, "The applicant is employed."),
                   "licence": (True, "The applicant has a licence.")},
        lambda q, s, Kk: {"employed": (False,
                                       "The applicant has a licence.")},
        lambda q, s, Kk: {})
    assert res.decision == FALSE and res.certificate == {"employed": False}
    assert res.revisited == ["employed", "licence"]

    # --- small noisy-reader simulation: targeting beats controls ---
    rng = random.Random(99)
    n_cases = 1500
    correct = {"none": 0, "ager": 0, "exhaustive": 0}
    revisited = 0
    for _ in range(n_cases):
        atoms = [f"a{i}" for i in range(12)]
        terms = []
        for _ in range(rng.choice([2, 3, 3, 4])):
            lits = rng.sample(atoms, rng.choice([3, 3, 4]))
            terms.append(And(*[Var(a) if rng.random() < 0.7 else Not(Var(a))
                               for a in lits]))
        formula = Or(*terms)
        card = RuleCard(formula, atoms)
        w = {a: rng.random() < 0.5 for a in atoms}
        src = " ".join(f"Fact {a} is {int(w[a])}." for a in atoms)
        truth = evaluate(formula, w)

        def outcomes():
            out = {}
            for a in atoms:
                if rng.random() < 0.30:
                    continue
                v = w[a] if rng.random() >= 0.12 else not w[a]
                q = (f"Fact {a} is {int(w[a])}." if rng.random() < 0.90
                     else "paraphrase")
                out[a] = (v, q)
            return out

        ext, re_out = outcomes(), outcomes()
        K0, pi0, _ = ground(src, ext)
        r = card.askcert(K0)
        if r.decision == UNKNOWN:
            Kk, _, _ = commit(K0, pi0, src, {}, r.relevant)
            r = card.askcert(Kk)
        correct["none"] += int((r.decision == TRUE) == truth)
        res = run_ager(card, src, lambda s: ext,
                       lambda q, s, Kk: {a: re_out[a] for a in q
                                          if a in re_out},
                       lambda q, s, Kk: {a: re_out[a] for a in q
                                          if a in re_out})
        correct["ager"] += int((res.decision == TRUE) == truth)
        revisited += len(res.revisited)
        Kk, pik = dict(K0), dict(pi0)
        asg = [a for a in atoms if a in Kk]
        una = [a for a in atoms if a not in Kk]
        Kk, pik, _, _ = revise(Kk, pik, src,
                               {a: re_out[a] for a in asg if a in re_out})
        Kk, pik, _ = commit(Kk, pik, src,
                            {a: re_out[a] for a in una if a in re_out}, una)
        r = card.askcert(Kk)
        if r.decision == UNKNOWN:
            Kk, _, _ = commit(Kk, pik, src, {}, r.relevant)
            r = card.askcert(Kk)
        correct["exhaustive"] += int((r.decision == TRUE) == truth)
    acc = {k: v / n_cases for k, v in correct.items()}
    mean_rev = revisited / n_cases
    print(f"sim acc={ {k: round(v, 4) for k, v in acc.items()} } "
          f"ager_revisited={mean_rev:.2f}/12")
    assert acc["ager"] >= acc["none"] + 0.02
    assert acc["ager"] >= acc["exhaustive"] - 0.02
    assert mean_rev <= 0.5 * 12
    print("PASS test_agent_askcert_cpu")


if __name__ == "__main__":
    main()
