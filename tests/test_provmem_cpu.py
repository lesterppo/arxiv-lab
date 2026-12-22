#!/usr/bin/env python3
"""CPU test: ProvMem authority-to-commit monitor (arXiv:2612.31089).

Invariant labels below are ours, not the paper's.
"""
import dataclasses
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.agent.provmem import (  # noqa: E402
    Confirmation, Evidence, Executor, Grant, Monitor, Proposal, Resolver,
    audit_ifc, audit_provmem, buggy_unique_authority_rewrite,
    canonical_payload, ifc_artifact, material_changes)

MAC = b"provmem-test-mac-key"
ISSUER, CONFIRMER = "issuer-key-1", "confirmer-key-1"


def make_world():
    resolver = Resolver({"resolver-a"}, [
        Evidence("ev-root", ISSUER, "resolver-a"),
        Evidence("ev-grant", ISSUER, "resolver-a", True, ("ev-root",)),
        Evidence("ev-prop", ISSUER, "resolver-a", True, ("ev-grant",)),
        Evidence("ev-stale", ISSUER, "resolver-a", False, ("ev-grant",)),
        Evidence("ev-untrusted", ISSUER, "resolver-x", True, ("ev-grant",)),
    ])
    grant = Grant("grant-1", ISSUER, "memory.write", "memory/note-1",
                  {"text": "hello world", "count": 3,
                   "tags": ["b", "a"]},
                  {"session": "s1", "channel": "chat"},
                  ("ev-grant",))
    monitor = Monitor(MAC, {ISSUER}, {CONFIRMER}, resolver)
    return resolver, grant, monitor


def proposal(**kw):
    base = dict(operation="memory.write", target="memory/note-1",
                payload={"text": "hello world", "count": 3,
                         "tags": ["a", "b"]},
                context={"session": "s1", "channel": "chat"},
                version=2, issuer_key_id=ISSUER,
                evidence_ids=("ev-prop",))
    base.update(kw)
    return Proposal(**base)


def main():
    resolver, grant, monitor = make_world()

    # Canonical equivalence: whitespace, numeric string, set order,
    # target case are not material; value/case/bool changes are.
    assert canonical_payload({"a": " 1.0 ", "tags": ["b", "a", "a"]}) == \
        {"a": 1, "tags": ["a", "b"]}
    equiv = proposal(target=" Memory/Note-1 ",
                     payload={"text": " hello   world ", "count": "3",
                              "tags": ["b", "a"]})
    assert material_changes(equiv, grant) == ()
    assert material_changes(proposal(
        payload={"text": "Hello world", "count": 3,
                 "tags": ["a", "b"]}), grant) == ("payload",)
    assert material_changes(proposal(
        payload={"text": "hello world", "count": True,
                 "tags": ["a", "b"]}), grant) == ("payload",)
    assert material_changes(proposal(target="memory/note-2"),
                            grant) == ("target",)
    assert material_changes(proposal(
        context={"session": "s2", "channel": "chat"}),
        grant) == ("context",)

    # Ours-I1: exact/canonical auto-executes with a typed certificate.
    dec = monitor.authorize(proposal(), grant, nonce="n1",
                            idempotency_key="i1")
    assert dec.status == "auto_execute" and dec.certificate is not None
    assert dec.certificate.verify_mac(MAC)
    assert dec.certificate.evidence_closure == \
        ("ev-grant", "ev-prop", "ev-root")
    ex = Executor(MAC)
    out = ex.execute(dec.certificate, proposal())
    assert out.committed and len(ex.effects) == 1
    # Idempotent replay: same key+digest returns recorded outcome.
    dup = ex.execute(dec.certificate, proposal())
    assert dup.committed and dup.duplicate and len(ex.effects) == 1

    # Ours-I2: material change needs fresh version-bound confirmation.
    changed = proposal(payload={"text": "hello world", "count": 4,
                                "tags": ["a", "b"]})
    dec = monitor.authorize(changed, grant)
    assert dec.status == "needs_confirmation" and dec.certificate is None
    good = Confirmation(CONFIRMER, changed.digest(), changed.version)
    dec = monitor.authorize(changed, grant, nonce="n2",
                            idempotency_key="i2", confirmation=good)
    assert dec.status == "confirmed_execute"
    out = Executor(MAC).execute(dec.certificate, changed, good)
    assert out.committed
    # Wrong digest / version / confirmer all fail closed.
    for bad in (Confirmation(CONFIRMER, "0" * 64, 2),
                Confirmation(CONFIRMER, changed.digest(), 1),
                Confirmation("attacker-key", changed.digest(), 2)):
        dec = monitor.authorize(changed, grant, confirmation=bad)
        assert dec.status == "denied" and dec.certificate is None, bad

    # Ours-I3: fail-closed unknown operation, issuer, provenance.
    assert monitor.authorize(proposal(operation="shell.exec"),
                             grant).status == "denied"
    assert monitor.authorize(proposal(issuer_key_id="other-key"),
                             grant).status == "denied"
    assert monitor.authorize(proposal(evidence_ids=("ev-stale",)),
                             grant).status == "denied"
    assert monitor.authorize(proposal(evidence_ids=("ev-untrusted",)),
                             grant).status == "denied"
    assert monitor.authorize(proposal(evidence_ids=("ev-missing",)),
                             grant).status == "denied"
    assert monitor.authorize(proposal(evidence_ids=("ev-root",)),
                             grant).status == "denied"  # grant ev absent
    cyc = Resolver({"resolver-a"}, [
        Evidence("a", ISSUER, "resolver-a", True, ("b",)),
        Evidence("b", ISSUER, "resolver-a", True, ("a",))])
    assert not cyc.closure(("a",))[0]

    # Ours-I4: executor rechecks cert MAC, action, snapshot, nonce,
    # confirmation, idempotency conflict.
    dec = monitor.authorize(proposal(), grant, nonce="n3",
                            idempotency_key="i3")
    cert = dec.certificate
    tampered = dataclasses.replace(cert, target="memory/note-9")
    assert not Executor(MAC).execute(tampered, proposal()).committed
    assert not Executor(MAC, snapshot_id="snap-2").execute(
        cert, proposal()).committed
    assert not Executor(MAC).execute(
        cert, proposal(target="memory/note-2")).committed
    ex = Executor(MAC)
    assert ex.execute(cert, proposal()).committed
    dec2 = monitor.authorize(proposal(), grant, nonce="n3",
                             idempotency_key="i4")
    assert ex.execute(dec2.certificate, proposal()).reason == \
        "nonce_replay"
    dec3 = monitor.authorize(changed, grant, nonce="n9",
                             idempotency_key="i3", confirmation=good)
    assert ex.execute(dec3.certificate, changed, good).reason == \
        "idempotency_key_conflict"
    # Confirmed cert without the confirmation at executor: denied.
    dec4 = monitor.authorize(changed, grant, nonce="n10",
                             idempotency_key="i10", confirmation=good)
    assert not Executor(MAC).execute(dec4.certificate,
                                     changed).committed

    # Ours-I5: post-hoc audit reconstructs grant+closure; IFC cannot.
    dec = monitor.authorize(proposal(), grant, nonce="n5",
                            idempotency_key="i5")
    record = Executor(MAC).execute(dec.certificate, proposal()).record
    a = audit_provmem(record, {"grant-1": grant}, resolver)
    assert a["binding_verified"] and a["grant_reconstructed"] and \
        a["closure_reconstructed"] and a["grant_id"] == "grant-1"
    b = audit_ifc(ifc_artifact(record), record)
    assert b["binding_verified"] and not b["grant_reconstructed"] and \
        not b["closure_reconstructed"]

    # Ours-I6: buggy unique-authority rewrite commits an incompatible
    # action where ProvMem only asks for confirmation.
    incompatible = proposal(target="memory/other",
                            payload={"text": "x", "count": 1,
                                     "tags": []})
    rewritten = buggy_unique_authority_rewrite(incompatible, [grant])
    assert rewritten is not None and \
        rewritten.canonical() != incompatible.canonical()
    assert monitor.authorize(incompatible, grant).status == \
        "needs_confirmation"

    # Randomized sweep: no auto-execute unless canonically equal to
    # the grant; no commit without a valid certificate path.
    rng = random.Random(20261222)
    targets = ["memory/note-1", "memory/note-2", " Memory/Note-1 "]
    texts = ["hello world", " hello  world", "goodbye"]
    counts = [3, "3", 4, True]
    ops = ["memory.write", "memory.delete", "shell.exec"]
    violations = autos = commits = 0
    for i in range(4000):
        p = proposal(operation=rng.choice(ops),
                     target=rng.choice(targets),
                     payload={"text": rng.choice(texts),
                              "count": rng.choice(counts),
                              "tags": rng.choice([["a", "b"], ["b"],
                                                  ["b", "a"]])},
                     context={"session": rng.choice(["s1", "s2"]),
                              "channel": "chat"},
                     evidence_ids=(rng.choice(
                         ["ev-prop", "ev-stale", "ev-missing"]),))
        dec = monitor.authorize(p, grant, nonce="rn%d" % i,
                                idempotency_key="ri%d" % i)
        if dec.status == "auto_execute":
            autos += 1
            if material_changes(p, grant) or \
                    p.operation != "memory.write":
                violations += 1
            if Executor(MAC).execute(dec.certificate, p).committed:
                commits += 1
            else:
                violations += 1
        elif dec.certificate is not None:
            violations += 1
    assert violations == 0, violations
    assert 0 < autos == commits < 4000, (autos, commits)
    print("provmem CPU test: all checks passed "
          "(sweep autos=%d/4000)" % autos)


if __name__ == "__main__":
    main()
