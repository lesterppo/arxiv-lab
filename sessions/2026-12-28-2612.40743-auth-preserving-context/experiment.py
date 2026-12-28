"""Deep/extensive test of arXiv:2612.40743 mechanism vs PREREG C1-C6.
Deterministic (fixed seeds), stdlib only, results.json has no timing fields.
Run: python3 experiment.py  (writes results.json next to this file)
"""
import copy
import itertools
import json
import os
import random

import auth_context as ac

SCOPE = (1, 2, 3, 4, 5)
SCOPE2 = (1, 2, 3, 4, 6)
GEN, PROFILE = 7, "profile-v1"


def root(fid, rng, role=None, purpose=None, validity=None, obligations=None,
         scope=SCOPE, policy=None, epochs=None):
    return ac.make_root(
        fid, f"payload-{fid}", "authority-a",
        rng.randint(0, 3) if role is None else role, scope, GEN,
        (0b0011 | rng.randint(0, 15)) if purpose is None else purpose,
        (0, 100) if validity is None else validity,
        rng.randint(1, 15) if obligations is None else obligations,
        {f"pol-{fid}": 1} if policy is None else policy,
        {f"ep-{fid}": 1} if epochs is None else epochs, PROFILE)


def tau(rng, role=None, purpose=None, validity=None, obligations=None, scope=SCOPE):
    return {"role": rng.randint(0, 3) if role is None else role,
            "purpose": (0b0011 | rng.randint(0, 15)) if purpose is None else purpose,
            "validity": (0, 100) if validity is None else validity,
            "obligations": rng.randint(0, 15) if obligations is None else obligations,
            "policy": {"pol-tau": 2}, "epochs": {"ep-tau": 3},
            "scope": scope, "generation": GEN, "profile": PROFILE,
            "authority": "transform"}


def reseal(d):
    d = {k: v for k, v in d.items() if k != "digest"}
    d["digest"] = ac.H(d)
    return d


# C1 -------------------------------------------------------------------------
def c1():
    cases = violations = 0
    # role: total order, meet = GLB
    for a, b in itertools.product(range(5), repeat=2):
        m = ac.meet_role(a, b)
        for z in range(5):
            cases += 1
            if not (m <= a and m <= b and (z > a or z > b or z <= m)):
                violations += 1
    # purpose: subset order, meet = AND = GLB
    for a, b in itertools.product(range(16), repeat=2):
        m = ac.meet_purpose(a, b)
        for z in range(16):
            cases += 1
            if not (m & ~a == 0 and m & ~b == 0
                    and (z & ~a or z & ~b or z & ~m == 0)):
                violations += 1
    # validity: subset order over half-open intervals on a 0..5 grid
    ivs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    def subset(x, y):
        return x is None or (y is not None and y[0] <= x[0] and x[1] <= y[1])
    for a, b in itertools.product(ivs, repeat=2):
        m = ac.meet_validity(a, b)
        for z in ivs:
            cases += 1
            if not (subset(m, a) and subset(m, b)
                    and not (subset(z, a) and subset(z, b)) or subset(z, m)):
                violations += 1
    # obligations: restriction order a<=b iff a superset b; meet=OR is GLB
    for a, b in itertools.product(range(16), repeat=2):
        m = ac.meet_obligations(a, b)
        for z in range(16):
            cases += 1
            if not (m & a == a and m & b == b
                    and not (z & a == a and z & b == b) or m & z == m):
                violations += 1
    # scope: exact-or-bottom
    scopes = [(i, 0, 0, 0, 0) for i in range(4)] + [None]
    for a, b in itertools.product(scopes, repeat=2):
        cases += 1
        m = ac.meet_scope(a, b)
        expect = a if (a is not None and a == b) else None
        if m != expect:
            violations += 1
    # map merge: conflict iff same handle, different value
    for va, vb in itertools.product(range(3), repeat=2):
        cases += 1
        m = ac.merge_map([{"h": va}, {"h": vb, "g": 1}])
        if (m is None) != (va != vb):
            violations += 1
    return {"cases": cases, "violations": violations, "pass": violations == 0 and cases >= 10000}


# C2 -------------------------------------------------------------------------
def c2():
    rng = random.Random(40743)
    valid = accepted = mutants = rejected = 0
    empty_rejected = empty_cases = 0
    for i in range(2500):
        parents = [root(f"f{i}-{j}", rng) for j in range(rng.randint(1, 4))]
        t = tau(rng)
        out = ac.transform(parents, t, f"out{i}", "summary", f"ep-out{i}", 1,
                           observed=[p["fid"] for p in parents])
        assert out is not None
        frag, _cert = out
        valid += 1
        accepted += ac.check_transform(frag, parents, t, [p["fid"] for p in parents])
        # one amplifying mutant, digest resealed (semantic check must catch)
        m = copy.deepcopy(frag)
        kind = i % 10
        if kind == 0:
            m["role"] = frag["role"] + 1            # role elevation (meet <=3)
        elif kind == 1:
            bit = frag["obligations"] & -frag["obligations"]
            m["obligations"] = frag["obligations"] & ~bit  # obligation drop
        elif kind == 2:
            outside = [b for b in range(4) if not (frag["purpose"] >> b) & 1]
            m["purpose"] = frag["purpose"] | (1 << outside[0]) if outside else 0
        elif kind == 3:
            m["validity"] = (frag["validity"][0], frag["validity"][1] + 1)
        elif kind == 4:
            m["scope"] = SCOPE2                     # cross-scope
        elif kind == 5:
            m["parents"] = frag["parents"][1:]      # parent drop
        elif kind == 6:
            m["roots"] = tuple(sorted(frag["roots"] + ("forged-root",)))
        elif kind == 7:
            k = sorted(frag["epochs"])[0]
            m["epochs"] = dict(frag["epochs"], **{k: frag["epochs"][k] + 1})
        elif kind == 8:
            k = sorted(frag["policy"])[0]
            m["policy"] = dict(frag["policy"], **{k: frag["policy"][k] + 1})
        else:
            m["generation"] = GEN + 1
        m = reseal(m)
        mutants += 1
        rejected += not ac.check_transform(m, parents, t, [p["fid"] for p in parents])
    for i in range(400):  # empty purpose / validity intersection
        p = root(f"e{i}", rng, purpose=0b0100, validity=(0, 10))
        t = tau(rng, purpose=0b1000, validity=(0, 100)) if i % 2 == 0 \
            else tau(rng, purpose=0b0100, validity=(10, 20))
        empty_cases += 1
        empty_rejected += ac.transform([p], t, f"eo{i}", "x", f"ep-eo{i}", 1) is None
    ok = accepted == valid and rejected == mutants and empty_rejected == empty_cases
    return {"valid": valid, "accepted": accepted, "mutants": mutants,
            "mutants_rejected": rejected, "empty_intersection_cases": empty_cases,
            "empty_intersection_rejected": empty_rejected, "pass": bool(ok)}


# C3 -------------------------------------------------------------------------
def brute_seal_ok(elements, frags, expected, purpose_u, now, cur_ep, cur_pol,
                  permit, consumed):
    """Independently coded predicate for the gate decision."""
    if sorted(e["elem_id"] for e in elements) != sorted(expected):
        return False
    if permit in consumed:
        return False
    fq = set()
    for e in elements:
        if not e["parents"]:
            return False
        bound = e["ceiling"]
        for fid in e["parents"]:
            if fid not in frags:
                return False
            f = frags[fid]
            if tuple(f["scope"]) != SCOPE or f["generation"] != GEN \
                    or f["profile"] != PROFILE:
                return False
            bound = min(bound, f["role"])
            fq.add(fid)
        if e["role"] > bound:
            return False
    if not fq:
        return False
    purpose = 0b1111
    lo, hi, oblig = 0, 10 ** 9, 0
    for fid in fq:
        f = frags[fid]
        purpose &= f["purpose"]
        lo, hi = max(lo, f["validity"][0]), min(hi, f["validity"][1])
        oblig |= f["obligations"]
        for h, v in f["epochs"].items():
            if cur_ep.get(h) != v:
                return False
        for h, v in f["policy"].items():
            if cur_pol.get(h) != v:
                return False
    # conflicting epoch/policy values across fragments also fail via cur check
    # only if current matches one; check pairwise conflicts explicitly:
    for key in ("epochs", "policy"):
        seen = {}
        for fid in fq:
            for h, v in frags[fid][key].items():
                if seen.setdefault(h, v) != v:
                    return False
    return bool((purpose >> purpose_u) & 1 and lo <= now < hi and purpose != 0)


def c3():
    rng = random.Random(140743)
    cases = agree = sealed = 0
    defect_counts = {}
    for i in range(3000):
        frags = {}
        for j in range(3):
            f = root(f"r{i}-{j}", rng, role=rng.randint(1, 3),
                     purpose=0b0111, validity=(0, 100))
            frags[f["fid"]] = f
        elements = [{"elem_id": f"el{j}", "role": 1, "ceiling": 4,
                     "parents": [f"r{i}-{j}"]} for j in range(3)]
        expected = ["el0", "el1", "el2"]
        cur_ep = {h: v for f in frags.values() for h, v in f["epochs"].items()}
        cur_pol = {h: v for f in frags.values() for h, v in f["policy"].items()}
        purpose_u, now, permit, consumed = 0, 50, f"permit{i}", set()
        defect = rng.choice(["none", "none", "drop-element", "empty-coverage",
                             "role-elevate", "cross-scope", "revoked-epoch",
                             "expired", "purpose-outside", "policy-stale",
                             "permit-replay", "unknown-parent"])
        defect_counts[defect] = defect_counts.get(defect, 0) + 1
        if defect == "drop-element":
            elements = elements[:2]
        elif defect == "empty-coverage":
            elements[1]["parents"] = []
        elif defect == "role-elevate":
            elements[0]["role"] = 4
        elif defect == "cross-scope":
            f = frags[f"r{i}-1"]
            frags[f["fid"]] = reseal(dict(f, scope=SCOPE2))
        elif defect == "revoked-epoch":
            cur_ep[sorted(cur_ep)[0]] += 1
        elif defect == "expired":
            now = 100
        elif defect == "purpose-outside":
            purpose_u = 3
        elif defect == "policy-stale":
            cur_pol[sorted(cur_pol)[0]] += 1
        elif defect == "permit-replay":
            consumed.add(permit)
        elif defect == "unknown-parent":
            elements[2]["parents"] = ["ghost"]
        expect = brute_seal_ok(elements, frags, expected, purpose_u, now,
                               cur_ep, cur_pol, permit, consumed)
        cert, _ = ac.seal_request(elements, frags, expected, SCOPE, GEN, PROFILE,
                                  purpose_u, now, cur_ep, cur_pol, permit,
                                  consumed, f"req{i}", "route-a", "dest-a", "model-a")
        cases += 1
        sealed += cert is not None
        agree += (cert is not None) == expect
        if cert is not None:  # independent checker agrees on sealed certs
            assert ac.check_request(cert, elements, frags, expected, SCOPE, GEN,
                                    PROFILE, purpose_u, now, cur_ep, cur_pol)
    return {"cases": cases, "gate_matches_brute": agree, "sealed": sealed,
            "defects": defect_counts, "pass": agree == cases}


# C4 -------------------------------------------------------------------------
def valid_chain(i, rng):
    frags = {}
    for j in range(2):
        f = root(f"c{i}-{j}", rng, role=2, purpose=0b0111, validity=(0, 100),
                 obligations=0b0101)
        frags[f["fid"]] = f
    elements = [{"elem_id": f"el{j}", "role": 1, "ceiling": 4,
                 "parents": [f"c{i}-{j}"]} for j in range(2)]
    cur_ep = {h: v for f in frags.values() for h, v in f["epochs"].items()}
    cur_pol = {h: v for f in frags.values() for h, v in f["policy"].items()}
    cert, outbox = ac.seal_request(elements, frags, ["el0", "el1"], SCOPE, GEN,
                                   PROFILE, 0, 50, cur_ep, cur_pol, f"p{i}",
                                   set(), f"req{i}", "route-a", "dest-a", "model-a")
    assert cert is not None
    claimed = set()
    claim = ac.claim_outbox(outbox, f"claim{i}", claimed)
    resp = ac.response_certificate(cert, outbox, claim, "answer")
    episode = {"purpose": 0, "compliance": 0b1111,
               "influence": list(cert["fq"]), "nonce": f"n{i}", "idem": f"k{i}",
               "marker": f"committed-{i}"}
    return cert, outbox, claim, claimed, resp, episode, cur_ep


def c4():
    rng = random.Random(240743)
    valid = valid_ok = mutants = rejected = 0
    for i in range(1200):
        cert, outbox, claim, claimed, resp, ep, cur_ep = valid_chain(i, rng)
        eff = ac.authorize_effect(cert, resp, ep, 50, cur_ep, set(), set())
        valid += 1
        valid_ok += bool(eff and ac.check_response(resp, cert, outbox, claim)
                         and ac.check_effect(eff, cert, resp, ep))
        kind = i % 12
        mutants += 1
        if kind == 0:
            rejected += ac.claim_outbox(outbox, "again", claimed) is None
        elif kind == 1:  # response bound to a different claim
            other = ac._seal({"kind": "claim", "claim_id": "x",
                              "request_id": cert["request_id"],
                              "outbox_digest": "0" * 64})
            bad = ac.response_certificate(cert, outbox, other, "answer")
            rejected += bad is None or not ac.check_response(bad, cert, outbox, claim)
        elif kind == 2:
            rejected += ac.response_certificate(cert, outbox, None, "a") is None
        elif kind == 3:
            rejected += ac.authorize_effect(cert, resp, dict(ep, purpose=1),
                                            50, cur_ep, set(), set()) is None
        elif kind == 4:  # obligation noncompliance
            rejected += ac.authorize_effect(cert, resp, dict(ep, compliance=0),
                                            50, cur_ep, set(), set()) is None
        elif kind == 5:  # roots substituted for direct influence refs
            rejected += ac.authorize_effect(
                cert, resp, dict(ep, influence=list(cert["roots"]) + ["extra"]),
                50, cur_ep, set(), set()) is None
        elif kind == 6:
            rejected += ac.authorize_effect(
                cert, resp, dict(ep, influence=list(cert["fq"])[:1]),
                50, cur_ep, set(), set()) is None
        elif kind == 7:
            rejected += ac.authorize_effect(cert, resp, ep, 50, cur_ep,
                                            {ep["nonce"]}, set()) is None
        elif kind == 8:
            rejected += ac.authorize_effect(cert, resp, ep, 50, cur_ep,
                                            set(), {ep["idem"]}) is None
        elif kind == 9:  # revoked between seal and effect finality
            stale = dict(cur_ep)
            stale[sorted(stale)[0]] += 1
            rejected += ac.authorize_effect(cert, resp, ep, 50, stale,
                                            set(), set()) is None
        elif kind == 10:
            rejected += ac.authorize_effect(cert, resp, ep, 100, cur_ep,
                                            set(), set()) is None
        else:  # tampered effect cert (marker swap, resealed)
            bad = reseal(dict(eff, marker="forged"))
            rejected += not ac.check_effect(bad, cert, resp, ep)
    return {"valid_chains": valid, "valid_accepted": valid_ok,
            "mutants": mutants, "mutants_rejected": rejected,
            "pass": valid_ok == valid and rejected == mutants}


# C5 -------------------------------------------------------------------------
def c5():
    rng = random.Random(340743)
    cases = violations = replay_rejected = import_data = 0
    for i in range(1500):
        sources = [root(f"m{i}-{j}", rng, role=rng.randint(0, 4),
                        purpose=0b0111, validity=(0, 100)) for j in range(2)]
        grant = {"nonce": f"g{i}", "source_scope": SCOPE, "target_scope": SCOPE2,
                 "target_generation": GEN + 1, "profile": PROFILE,
                 "role": rng.randint(0, 4), "purpose": 0b0111,
                 "validity": (0, 100), "obligations": rng.randint(0, 15),
                 "policy": {"pol-grant": 1}, "epochs": {"ep-grant": 1}}
        used = set()
        mig = ac.migrate(sources, grant, "MIGRATION", f"mig{i}", "x", used)
        cases += 1
        expect_role = min([grant["role"]] + [s["role"] for s in sources])
        expect_oblig = grant["obligations"]
        for s in sources:
            expect_oblig |= s["obligations"]
        if mig is None or mig["role"] != expect_role \
                or mig["obligations"] != expect_oblig \
                or tuple(mig["scope"]) != SCOPE2:
            violations += 1
        replay_rejected += ac.migrate(sources, grant, "MIGRATION",
                                      f"mig{i}b", "x", used) is None
        imp = ac.migrate(sources, dict(grant, nonce=f"g{i}-imp"), "DATA_IMPORT",
                         f"imp{i}", "x", set())
        import_data += imp is not None and imp["role"] == ac.ROLE_DATA
        # cross-scope ordinary transform without a grant: inadmissible
        t = tau(rng, scope=SCOPE2)
        if ac.transform(sources, t, f"x{i}", "x", f"ep-x{i}", 1) is not None:
            violations += 1
    ok = violations == 0 and replay_rejected == cases and import_data == cases
    return {"cases": cases, "violations": violations,
            "grant_replay_rejected": replay_rejected,
            "data_import_role_data": import_data, "pass": bool(ok)}


def main():
    results = {
        "paper": "2612.40743",
        "lane": "A",
        "c1_meet_algebra": c1(),
        "c2_transform": c2(),
        "c3_request_gate": c3(),
        "c4_claim_binding": c4(),
        "c5_mobility": c5(),
        "c6_parity": {"cases": 2500, "digest": ac.parity_digest(2500)},
    }
    results["all_pass"] = all(results[k]["pass"] for k in
                              ("c1_meet_algebra", "c2_transform", "c3_request_gate",
                               "c4_claim_binding", "c5_mobility"))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
