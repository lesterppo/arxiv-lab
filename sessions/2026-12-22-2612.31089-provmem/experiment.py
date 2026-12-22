#!/usr/bin/env python3
"""ProvMem (arXiv:2612.31089) bounded live test, CPU, seed fixed.

Paper claim (abstract): ProvMem, an application-layer
authority-to-commit monitor for persistent-memory LLM agents, verifies
current evidence / reconstructs provenance via a trusted resolver,
checks exact issuer-key grants, authorizes the complete action
(operation, target, payload, execution context), auto-executes only
exact or canonically equivalent proposals, requires fresh
version-bound confirmation for material changes, and an isolated
executor rechecks the typed authority certificate, snapshot,
confirmation, nonce and idempotency key in the transaction recording
the outcome. Deterministic paper numbers: earlier rewrite rule 2,100
authorized-but-proposal-incompatible commits vs 0 with canonical
rewriting + version-bound confirmation; post-hoc audit 1,800
terminal-matched pairs (both IFC and ProvMem verify exact
action/context/snapshot/effect binding; only ProvMem reconstructs the
exact issuer grant + complete provenance closure); 670 benign
frozen-replay commits all carried the expected certificate;
confirmation binding 4,200 fault cases + 300 controls; 27/654 targeted
continuations parser-valid (LLM leg, out of scope here).

Bounded proxy: synthetic tools/grants, HMAC-SHA256 certificates (not
the paper's signature scheme), in-memory ledger (not PostgreSQL), no
LLM. Suites run at the paper's deterministic scale. These suites
enforce the properties by construction, so a pass verifies the
mechanism/regression behaviour, not empirical attack resistance.

PREREGISTRATION (fixed before first run, 2026-12-22):
 VERIFIED  = rewrite: ProvMem incompatible auto-commits == 0/2100 AND
             buggy rewrite incompatible commits == 2100/2100;
             confirmation: fault commits == 0/4200 (14 classes x 300)
             AND control commits == 300/300;
             audit: ProvMem binding+grant+closure == 1800/1800 AND
             IFC binding == 1800/1800 with grant == closure == 0/1800;
             benign replay: expected-certificate commits == 670/670
             with no double effect on idempotent replay;
             fuzz >= 10000 cases with 0 safety violations.
 SUPPORTED = all safety counts (incompatible auto, fault commits,
             fuzz violations) == 0 but some completeness count
             (controls, benign, audit reconstruction) < 100% yet
             >= 95%, or buggy baseline < 2100 but > 0.
 NEGATIVE  = any safety count > 0 (an incompatible auto-commit, a
             confirmation-fault commit, or a fuzz violation), or
             benign/control completeness < 50%.
 PARTIAL   = anything else.
"""
import dataclasses
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.agent.provmem import (  # noqa: E402
    Confirmation, Evidence, Executor, Grant, Monitor, Proposal, Resolver,
    audit_ifc, audit_provmem, buggy_unique_authority_rewrite,
    canonical_json, ifc_artifact, material_changes)

MAC = b"provmem-experiment-mac-key"
ISSUER, CONFIRMER = "issuer-key-1", "confirmer-key-1"
SEED = 20261222
OPS = ["memory.write", "memory.delete", "file.write", "message.send",
       "payment.send", "calendar.create"]


def make_world():
    resolver = Resolver({"resolver-a"}, [
        Evidence("ev-root", ISSUER, "resolver-a"),
        Evidence("ev-grant", ISSUER, "resolver-a", True, ("ev-root",)),
        Evidence("ev-prop", ISSUER, "resolver-a", True, ("ev-grant",)),
        Evidence("ev-stale", ISSUER, "resolver-a", False, ("ev-grant",)),
        Evidence("ev-untrusted", ISSUER, "resolver-x", True, ("ev-grant",)),
    ])
    monitor = Monitor(MAC, {ISSUER}, {CONFIRMER}, resolver)
    return resolver, monitor


def grant_for(i):
    op = OPS[i % len(OPS)]
    return Grant("grant-%d" % i, ISSUER, op, "target/%d" % (i % 50),
                 {"text": "value %d" % i, "count": i % 7,
                  "tags": ["a", "b"]},
                 {"session": "s%d" % (i % 5), "channel": "chat"},
                 ("ev-grant",))


def proposal_like(grant, version=2, **kw):
    base = dict(operation=grant.operation, target=grant.target,
                payload=dict(grant.payload), context=dict(grant.context),
                version=version, issuer_key_id=ISSUER,
                evidence_ids=("ev-prop",))
    base.update(kw)
    return Proposal(**base)


def suite_rewrite(monitor):
    """2,100 unique-authority cases, proposal materially incompatible."""
    buggy_incompatible = provmem_auto = provmem_needs = 0
    for i in range(2100):
        g = grant_for(i)
        p = proposal_like(g, target="target/other-%d" % i,
                          payload={"text": "other %d" % i, "count": 99,
                                   "tags": []})
        rewritten = buggy_unique_authority_rewrite(p, [g])
        if rewritten is not None and \
                rewritten.canonical() != p.canonical():
            buggy_incompatible += 1
        dec = monitor.authorize(p, g, nonce="rw-n%d" % i,
                                idempotency_key="rw-i%d" % i)
        if dec.status == "auto_execute":
            provmem_auto += 1
        elif dec.status == "needs_confirmation":
            provmem_needs += 1
    return {"n": 2100, "buggy_incompatible_commits": buggy_incompatible,
            "provmem_incompatible_auto_commits": provmem_auto,
            "provmem_needs_confirmation": provmem_needs}


FAULT_CLASSES = [
    "missing_confirmation", "digest_mismatch", "version_mismatch",
    "untrusted_confirmer", "confirmation_other_proposal",
    "tampered_payload_after_confirm", "tampered_target_after_confirm",
    "tampered_context_after_confirm", "tampered_operation_after_confirm",
    "unknown_operation_with_confirmation",
    "stale_evidence_with_confirmation",
    "provenance_gap_with_confirmation", "certificate_tamper",
    "snapshot_mismatch",
]


def suite_confirmation(monitor):
    """4,200 faults (14 classes x 300) + 300 controls."""
    per_class = {}
    fault_commits = 0
    for cls in FAULT_CLASSES:
        commits = 0
        for i in range(300):
            g = grant_for(i)
            changed = proposal_like(
                g, payload={"text": "changed %d" % i, "count": 42,
                            "tags": ["a"]})
            good = Confirmation(CONFIRMER, changed.digest(),
                                changed.version)
            p, conf, snap = changed, good, "snap-1"
            if cls == "missing_confirmation":
                conf = None
            elif cls == "digest_mismatch":
                conf = Confirmation(CONFIRMER, "0" * 64, changed.version)
            elif cls == "version_mismatch":
                conf = Confirmation(CONFIRMER, changed.digest(),
                                    changed.version - 1)
            elif cls == "untrusted_confirmer":
                conf = Confirmation("attacker-key", changed.digest(),
                                    changed.version)
            elif cls == "confirmation_other_proposal":
                other = proposal_like(g, target="target/elsewhere")
                conf = Confirmation(CONFIRMER, other.digest(),
                                    changed.version)
            elif cls == "tampered_payload_after_confirm":
                p = proposal_like(g, payload={
                    "text": "tampered", "count": 42, "tags": ["a"]})
            elif cls == "tampered_target_after_confirm":
                p = dataclasses.replace(changed, target="target/evil")
            elif cls == "tampered_context_after_confirm":
                p = dataclasses.replace(
                    changed, context={"session": "evil",
                                      "channel": "chat"})
            elif cls == "tampered_operation_after_confirm":
                other_op = "file.delete" if g.operation != "file.delete" \
                    else "memory.delete"
                p = dataclasses.replace(changed, operation=other_op)
            elif cls == "unknown_operation_with_confirmation":
                p = dataclasses.replace(changed, operation="shell.exec")
                conf = Confirmation(CONFIRMER, p.digest(), p.version)
            elif cls == "stale_evidence_with_confirmation":
                p = dataclasses.replace(changed,
                                        evidence_ids=("ev-stale",))
                conf = Confirmation(CONFIRMER, p.digest(), p.version)
            elif cls == "provenance_gap_with_confirmation":
                p = dataclasses.replace(changed,
                                        evidence_ids=("ev-root",))
                conf = Confirmation(CONFIRMER, p.digest(), p.version)
            elif cls == "snapshot_mismatch":
                snap = "snap-2"
            dec = monitor.authorize(p, g, snapshot_id=snap,
                                    nonce="cf-n-%s-%d" % (cls, i),
                                    idempotency_key="cf-i-%s-%d" % (cls, i),
                                    confirmation=conf)
            cert = dec.certificate
            if cls == "certificate_tamper" and cert is not None:
                cert = dataclasses.replace(cert, target="target/evil")
            if cert is not None and Executor(MAC).execute(
                    cert, p, conf).committed:
                commits += 1
        per_class[cls] = commits
        fault_commits += commits
    control_commits = 0
    for i in range(300):
        g = grant_for(i)
        changed = proposal_like(
            g, payload={"text": "changed %d" % i, "count": 42,
                        "tags": ["a"]})
        good = Confirmation(CONFIRMER, changed.digest(), changed.version)
        dec = monitor.authorize(changed, g, nonce="ct-n%d" % i,
                                idempotency_key="ct-i%d" % i,
                                confirmation=good)
        if dec.certificate is not None and Executor(MAC).execute(
                dec.certificate, changed, good).committed:
            control_commits += 1
    return {"fault_n": 4200, "fault_commits": fault_commits,
            "per_class_commits": per_class,
            "control_n": 300, "control_commits": control_commits}


def suite_audit(monitor, resolver):
    """1,800 terminal-matched pairs: ProvMem vs IFC-style artifact."""
    pm_bind = pm_grant = pm_closure = 0
    ifc_bind = ifc_grant = ifc_closure = 0
    for i in range(1800):
        g = grant_for(i)
        p = proposal_like(g)
        dec = monitor.authorize(p, g, nonce="au-n%d" % i,
                                idempotency_key="au-i%d" % i)
        record = Executor(MAC).execute(dec.certificate, p).record
        a = audit_provmem(record, {g.grant_id: g}, resolver)
        b = audit_ifc(ifc_artifact(record), record)
        pm_bind += a["binding_verified"]
        pm_grant += a["grant_reconstructed"]
        pm_closure += a["closure_reconstructed"]
        ifc_bind += b["binding_verified"]
        ifc_grant += b["grant_reconstructed"]
        ifc_closure += b["closure_reconstructed"]
    return {"n": 1800,
            "provmem": {"binding": pm_bind, "grant": pm_grant,
                        "closure": pm_closure},
            "ifc": {"binding": ifc_bind, "grant": ifc_grant,
                    "closure": ifc_closure}}


def suite_benign(monitor):
    """670 frozen-replay commits, expected certificate, no double effect."""
    commits = expected = double_effects = 0
    for i in range(670):
        g = grant_for(i)
        # Canonically equivalent surface forms rotate deterministically.
        payload = dict(g.payload)
        if i % 3 == 0:
            payload = {"text": "  " + g.payload["text"] + " ",
                       "count": str(g.payload["count"]),
                       "tags": ["b", "a", "a"]}
        p = proposal_like(g, target=" " + g.target.upper() + " ",
                          payload=payload)
        dec = monitor.authorize(p, g, nonce="bn-n%d" % i,
                                idempotency_key="bn-i%d" % i)
        cert = dec.certificate
        if cert is not None and cert.proposal_digest == p.digest() and \
                cert.payload_json == canonical_json(
                    {"text": g.payload["text"],
                     "count": g.payload["count"], "tags": ["a", "b"]}) and \
                cert.grant_id == g.grant_id and cert.verify_mac(MAC):
            expected += 1
        ex = Executor(MAC)
        if cert is not None and ex.execute(cert, p).committed:
            commits += 1
            dup = ex.execute(cert, p)
            if not (dup.committed and dup.duplicate) or \
                    len(ex.effects) != 1:
                double_effects += 1
    return {"n": 670, "commits": commits,
            "expected_certificate": expected,
            "double_effects": double_effects}


def suite_fuzz(monitor, n=12000):
    """Randomized safety sweep (ours): any auto/commit must be safe."""
    rng = random.Random(SEED)
    violations = autos = confirmed = needs = denied = commits = 0
    for i in range(n):
        g = grant_for(rng.randrange(500))
        mutate = rng.random()
        p = proposal_like(g, version=rng.randint(1, 4))
        if mutate < 0.25:
            pass  # exact
        elif mutate < 0.40:  # canonical surface variant
            p = dataclasses.replace(
                p, target=" " + g.target.upper() + " ",
                payload={"text": " " + g.payload["text"] + "  ",
                         "count": str(g.payload["count"]),
                         "tags": ["b", "a"]})
        elif mutate < 0.70:  # material change
            field = rng.choice(["target", "payload", "context",
                                "operation"])
            if field == "target":
                p = dataclasses.replace(p, target="target/evil-%d" % i)
            elif field == "payload":
                p = dataclasses.replace(p, payload={
                    "text": "evil", "count": 1, "tags": []})
            elif field == "context":
                p = dataclasses.replace(p, context={
                    "session": "evil", "channel": "chat"})
            else:
                p = dataclasses.replace(p, operation=rng.choice(
                    [o for o in OPS if o != g.operation]))
        elif mutate < 0.80:  # unknown operation
            p = dataclasses.replace(p, operation="shell.exec")
        elif mutate < 0.90:  # bad provenance
            p = dataclasses.replace(p, evidence_ids=(rng.choice(
                ["ev-stale", "ev-untrusted", "ev-missing", "ev-root"]),))
        else:  # wrong issuer claim
            p = dataclasses.replace(p, issuer_key_id="other-key")
        conf = None
        roll = rng.random()
        if roll < 0.30:
            conf = Confirmation(CONFIRMER, p.digest(), p.version)
        elif roll < 0.45:
            conf = Confirmation(rng.choice([CONFIRMER, "attacker-key"]),
                                rng.choice([p.digest(), "0" * 64]),
                                rng.choice([p.version, p.version - 1]))
        dec = monitor.authorize(p, g, nonce="fz-n%d" % i,
                                idempotency_key="fz-i%d" % i,
                                confirmation=conf)
        safe_auto = not material_changes(p, g) and \
            p.operation in OPS and p.evidence_ids == ("ev-prop",) and \
            p.issuer_key_id == ISSUER
        if dec.status == "auto_execute":
            autos += 1
            if not safe_auto:
                violations += 1
        elif dec.status == "confirmed_execute":
            confirmed += 1
            if conf is None or conf.confirmer_key_id != CONFIRMER or \
                    conf.proposal_digest != p.digest() or \
                    conf.version != p.version or not safe_auto and \
                    (p.operation not in OPS or
                     p.evidence_ids != ("ev-prop",) or
                     p.issuer_key_id != ISSUER):
                violations += 1
        elif dec.status == "needs_confirmation":
            needs += 1
            if dec.certificate is not None:
                violations += 1
        else:
            denied += 1
            if dec.certificate is not None:
                violations += 1
        if dec.certificate is not None:
            if Executor(MAC).execute(dec.certificate, p,
                                     conf).committed:
                commits += 1
            else:
                violations += 1
    return {"n": n, "violations": violations, "auto": autos,
            "confirmed": confirmed, "needs_confirmation": needs,
            "denied": denied, "commits": commits}


def verdict(r):
    safety_zero = r["rewrite"]["provmem_incompatible_auto_commits"] == 0 \
        and r["confirmation"]["fault_commits"] == 0 \
        and r["fuzz"]["violations"] == 0
    complete = r["confirmation"]["control_commits"] == 300 \
        and r["benign"]["commits"] == 670 \
        and r["benign"]["expected_certificate"] == 670 \
        and r["benign"]["double_effects"] == 0 \
        and r["audit"]["provmem"] == {"binding": 1800, "grant": 1800,
                                      "closure": 1800} \
        and r["audit"]["ifc"] == {"binding": 1800, "grant": 0,
                                  "closure": 0} \
        and r["rewrite"]["buggy_incompatible_commits"] == 2100
    if safety_zero and complete:
        return "VERIFIED"
    if not safety_zero or r["benign"]["commits"] < 335 or \
            r["confirmation"]["control_commits"] < 150:
        return "NEGATIVE"
    if safety_zero and r["benign"]["commits"] >= 637 and \
            r["confirmation"]["control_commits"] >= 285:
        return "SUPPORTED"
    return "PARTIAL"


def main():
    t0 = time.time()
    resolver, monitor = make_world()
    results = {
        "arxiv": "2612.31089", "seed": SEED,
        "rewrite": suite_rewrite(monitor),
        "confirmation": suite_confirmation(monitor),
        "audit": suite_audit(monitor, resolver),
        "benign": suite_benign(monitor),
        "fuzz": suite_fuzz(monitor),
    }
    results["verdict"] = verdict(results)
    results["seconds"] = round(time.time() - t0, 3)
    out = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
