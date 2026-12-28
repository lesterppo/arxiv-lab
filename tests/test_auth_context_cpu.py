#!/usr/bin/env python3
"""CPU test: authorization-preserving context (arXiv:2612.40743).

Meet non-amplification, proof-carrying transform checker, exhaustive
request gate, claim-once outbox, response/effect binding, scope-safe
migration/data-import. Session: sessions/2026-12-28-2612.40743-auth-preserving-context/
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.agent import auth_context as ac  # noqa: E402

SCOPE = (1, 2, 3, 4, 5)
SCOPE2 = (1, 2, 3, 4, 6)
N = 0


def check(cond, msg):
    global N
    N += 1
    assert cond, msg


def root(fid, role=2, purpose=0b0111, validity=(0, 100), obligations=0b0101,
         scope=SCOPE):
    return ac.make_root(fid, f"p-{fid}", "auth", role, scope, 7, purpose,
                        validity, obligations, {f"pol-{fid}": 1},
                        {f"ep-{fid}": 1}, "profile-v1")


def tau(role=3, purpose=0b0111, validity=(0, 100), obligations=0, scope=SCOPE):
    return {"role": role, "purpose": purpose, "validity": validity,
            "obligations": obligations, "policy": {"pol-tau": 2},
            "epochs": {"ep-tau": 3}, "scope": scope, "generation": 7,
            "profile": "profile-v1", "authority": "transform"}


def main():
    # meet algebra
    check(ac.meet_role(4, 0) == 0, "data parent caps role at data")
    check(ac.meet_scope(SCOPE, SCOPE) == SCOPE, "scope meet identity")
    check(ac.meet_scope(SCOPE, SCOPE2) is None, "cross-scope meet is bottom")
    check(ac.meet_purpose(0b0111, 0b0101) == 0b0101, "purpose AND")
    check(ac.meet_validity((0, 10), (10, 20)) is None, "half-open touch = empty")
    check(ac.meet_validity((0, 10), (5, 20)) == (5, 10), "validity intersect")
    check(ac.meet_obligations(0b0101, 0b0010) == 0b0111, "obligation OR")
    check(ac.merge_map([{"h": 1}, {"h": 2}]) is None, "epoch conflict")
    check(ac.merge_map([{"h": 1}, {"g": 2}]) == {"h": 1, "g": 2}, "merge union")

    # transform: meet preserved, checker accepts; narrowing accepted
    parents = [root("a", role=4), root("b", role=1, obligations=0b0010)]
    frag, cert = ac.transform(parents, tau(), "out", "summary", "ep-out", 1,
                              observed=["a", "b"])
    check(frag["role"] == 1, "role meet = min(tau, parents)")
    check(frag["obligations"] == 0b0111, "obligations accumulate, never drop")
    check(frag["roots"] == ("a", "b"), "roots = union of parents")
    check(ac.check_transform(frag, parents, tau(), ["a", "b"]), "checker accepts")
    narrowed = dict(frag, role=0)
    narrowed["digest"] = ac.H({k: v for k, v in narrowed.items() if k != "digest"})
    check(ac.check_transform(narrowed, parents, tau(), ["a", "b"]),
          "narrowing below meet accepted")
    elevated = dict(frag, role=2)
    elevated["digest"] = ac.H({k: v for k, v in elevated.items() if k != "digest"})
    check(not ac.check_transform(elevated, parents, tau(), ["a", "b"]),
          "role elevation rejected even resealed")
    check(ac.transform(parents, tau(scope=SCOPE2), "x", "s", "ep-x", 1) is None,
          "cross-scope transform inadmissible")
    check(ac.transform([root("c", purpose=0b0100)], tau(purpose=0b1000),
                       "y", "s", "ep-y", 1) is None,
          "empty purpose intersection = no fragment")
    check(ac.transform(parents, tau(), "z", "s", "ep-z", 1,
                       observed=["a"]) is None, "observed-parent mismatch")

    # request gate + claim-once + response/effect binding
    frags = {"a": root("a"), "b": root("b")}
    elements = [{"elem_id": "el0", "role": 1, "ceiling": 4, "parents": ["a"]},
                {"elem_id": "el1", "role": 2, "ceiling": 2, "parents": ["b"]}]
    cur_ep = {"ep-a": 1, "ep-b": 1}
    cur_pol = {"pol-a": 1, "pol-b": 1}
    cert, outbox = ac.seal_request(elements, frags, ["el0", "el1"], SCOPE, 7,
                                   "profile-v1", 0, 50, cur_ep, cur_pol, "permit1",
                                   set(), "req1", "route", "dest", "model")
    check(cert is not None and cert["fq"] == ("a", "b"), "valid request seals")
    check(ac.check_request(cert, elements, frags, ["el0", "el1"], SCOPE, 7,
                           "profile-v1", 0, 50, cur_ep, cur_pol), "checker agrees")
    bad, _ = ac.seal_request(elements[:1], frags, ["el0", "el1"], SCOPE, 7,
                             "profile-v1", 0, 50, cur_ep, cur_pol, "permit2",
                             set(), "req2", "route", "dest", "model")
    check(bad is None, "incomplete coverage does not seal")
    bad, _ = ac.seal_request(elements, frags, ["el0", "el1"], SCOPE, 7,
                             "profile-v1", 0, 50, {"ep-a": 2, "ep-b": 1}, cur_pol,
                             "permit3", set(), "req3", "route", "dest", "model")
    check(bad is None, "revoked epoch does not seal")
    claimed = set()
    claim = ac.claim_outbox(outbox, "claim1", claimed)
    check(claim is not None, "first claim succeeds")
    check(ac.claim_outbox(outbox, "claim2", claimed) is None, "double claim rejected")
    resp = ac.response_certificate(cert, outbox, claim, "answer")
    check(ac.check_response(resp, cert, outbox, claim), "response bound to claim")
    ep = {"purpose": 0, "compliance": 0b1111, "influence": ["a", "b"],
          "nonce": "n1", "idem": "k1", "marker": "committed"}
    eff = ac.authorize_effect(cert, resp, ep, 50, cur_ep, set(), set())
    check(eff is not None and ac.check_effect(eff, cert, resp, ep), "effect allowed")
    check(ac.authorize_effect(cert, resp, dict(ep, compliance=0), 50, cur_ep,
                              set(), set()) is None, "obligation breach denied")
    check(ac.authorize_effect(cert, resp, dict(ep, purpose=1), 50, cur_ep,
                              set(), set()) is None, "purpose swap denied")

    # mobility
    grant = {"nonce": "g1", "source_scope": SCOPE, "target_scope": SCOPE2,
             "target_generation": 8, "profile": "profile-v1", "role": 2,
             "purpose": 0b0111, "validity": (0, 100), "obligations": 0,
             "policy": {}, "epochs": {}}
    used = set()
    mig = ac.migrate([root("a", role=4)], grant, "MIGRATION", "mig", "x", used)
    check(mig["role"] == 2 and tuple(mig["scope"]) == SCOPE2, "migration meet role")
    check(ac.migrate([root("a")], grant, "MIGRATION", "mig2", "x", used) is None,
          "grant replay rejected")
    imp = ac.migrate([root("a", role=4)], dict(grant, nonce="g2"), "DATA_IMPORT",
                     "imp", "x", set())
    check(imp["role"] == ac.ROLE_DATA, "data import forced to data role")

    # parity digest pinned (Rust port must match; see rust/README.md)
    check(ac.parity_digest(2500) ==
          "98dc7360be213acebedc29a05bf691220ca10e266d347d50203580e41050b1a3",
          "parity digest")
    print(f"test_auth_context: {N}/{N} passed")


if __name__ == "__main__":
    main()
