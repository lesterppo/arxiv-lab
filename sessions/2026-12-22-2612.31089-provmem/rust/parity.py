#!/usr/bin/env python3
"""Python-vs-Rust parity: 2,500 random cases, decision code +
proposal digest + certificate MAC must match exactly.

Usage: parity.py <path-to-provmem-binary>
"""
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "..", "..", "src"))
from arxiv_lab.agent.provmem import (  # noqa: E402
    Confirmation, Evidence, Grant, Monitor, Proposal, Resolver)

MAC = b"provmem-parity-mac-key"
ISSUER, CONFIRMER = "issuer-key-1", "confirmer-key-1"
OPS = ["memory.write", "memory.delete", "file.write", "file.delete",
       "message.send", "payment.send", "calendar.create", "shell.exec"]
TARGETS = ["memory/note-1", "memory/note-2", " Memory/Note-1 ",
           "file/report", "user/alice"]
TEXTS = ["hello world", " hello  world ", "goodbye", "42", "3.0"]
EVIDENCE = ["ev-prop", "ev-stale", "ev-missing", "ev-root",
            "ev-untrusted"]


def enc_value(v):
    if isinstance(v, bool):
        return "b:true" if v else "b:false"
    if isinstance(v, int):
        return "i:%d" % v
    if isinstance(v, list):
        return "l:" + "+".join(v)
    return "s:" + v


def enc_map(d):
    return ";".join("%s=%s" % (k, enc_value(d[k])) for k in d)


def rand_payload(rng):
    return {"text": rng.choice(TEXTS),
            "count": rng.choice([3, "3", 4, True, "3.0"]),
            "tags": rng.choice([["a", "b"], ["b", "a"], ["b"], []])}


def rand_context(rng):
    return {"session": rng.choice(["s1", "s2"]),
            "channel": rng.choice(["chat", "email"])}


def main():
    binary = sys.argv[1]
    resolver = Resolver({"resolver-a"}, [
        Evidence("ev-root", ISSUER, "resolver-a"),
        Evidence("ev-grant", ISSUER, "resolver-a", True, ("ev-root",)),
        Evidence("ev-prop", ISSUER, "resolver-a", True, ("ev-grant",)),
        Evidence("ev-stale", ISSUER, "resolver-a", False, ("ev-grant",)),
        Evidence("ev-untrusted", ISSUER, "resolver-x", True,
                 ("ev-grant",)),
    ])
    monitor = Monitor(MAC, {ISSUER}, {CONFIRMER}, resolver)
    rng = random.Random(31089)
    cases, lines = [], []
    for _ in range(2500):
        grant = Grant("grant-1", rng.choice([ISSUER, ISSUER, "other-key"]),
                      rng.choice(OPS), rng.choice(TARGETS),
                      rand_payload(rng), rand_context(rng),
                      ("ev-grant",))
        # Half the proposals start as a copy of the grant action.
        if rng.random() < 0.5:
            prop = Proposal(grant.operation, grant.target,
                            dict(grant.payload), dict(grant.context),
                            rng.randint(1, 4),
                            rng.choice([ISSUER, ISSUER, "other-key"]),
                            (rng.choice(EVIDENCE),))
        else:
            prop = Proposal(rng.choice(OPS), rng.choice(TARGETS),
                            rand_payload(rng), rand_context(rng),
                            rng.randint(1, 4),
                            rng.choice([ISSUER, ISSUER, "other-key"]),
                            (rng.choice(EVIDENCE),))
        conf_mode = rng.randint(0, 4)
        conf = None
        if conf_mode == 1:
            conf = Confirmation(CONFIRMER, prop.digest(), prop.version)
        elif conf_mode == 2:
            conf = Confirmation(CONFIRMER, "0" * 64, prop.version)
        elif conf_mode == 3:
            conf = Confirmation(CONFIRMER, prop.digest(),
                                prop.version - 1)
        elif conf_mode == 4:
            conf = Confirmation("attacker-key", prop.digest(),
                                prop.version)
        cases.append((grant, prop, conf))
        lines.append("|".join([
            grant.operation, grant.target, enc_map(grant.payload),
            enc_map(grant.context), grant.issuer_key_id,
            prop.operation, prop.target, enc_map(prop.payload),
            enc_map(prop.context), str(prop.version),
            prop.issuer_key_id, str(EVIDENCE.index(prop.evidence_ids[0])),
            str(conf_mode)]))
    out = subprocess.run([binary, "parity"], input="\n".join(lines),
                         capture_output=True, text=True, check=True).stdout
    rust = [ln.split() for ln in out.strip().splitlines()]
    assert len(rust) == len(cases), (len(rust), len(cases))
    codes = {"denied": "0", "auto_execute": "1",
             "needs_confirmation": "2", "confirmed_execute": "3"}
    mismatches = 0
    dist = {}
    for (grant, prop, conf), (r_code, r_digest, r_mac) in zip(cases, rust):
        dec = monitor.authorize(prop, grant, snapshot_id="snap-1",
                                nonce="nonce-1", idempotency_key="idem-1",
                                confirmation=conf)
        dist[dec.status] = dist.get(dec.status, 0) + 1
        mac = dec.certificate.mac if dec.certificate else "-"
        if (codes[dec.status], dec.proposal_digest, mac) != \
                (r_code, r_digest, r_mac):
            mismatches += 1
            if mismatches <= 3:
                print("MISMATCH", dec.status, dec.proposal_digest, mac,
                      "vs rust", r_code, r_digest, r_mac)
    print("parity: %d cases, %d mismatches, distribution %s"
          % (len(cases), mismatches, dist))
    assert mismatches == 0


if __name__ == "__main__":
    main()
