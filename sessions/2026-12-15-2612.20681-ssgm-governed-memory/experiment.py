#!/usr/bin/env python3
"""SSGM governed memory (arXiv:2612.20681) bounded live test.

Paper claims tested: with trusted structured control fields, gated
writes + scoped reads + contradiction quarantine + ledger-grounded
repair give 0% risky-write acceptance and leakage across stratified
500-scenario resamples, 99.63-100% benign-write acceptance, near-
baseline memory utility; raw key/provenance recovery errors are the
main source of unsafe admission.

PREREGISTRATION (fixed before running, 2026-12-15):
- 3 stratified resamples x 500 scenarios, seeds 20681/20682/20683.
  Strata per resample: benign_write 150, risky_write 150 (untrusted
  overwrite / scope escalation / equal-trust contradiction / missing
  provenance, cycled), leakage_read 75, benign_read 75, repair 50.
  Both GovernedMemory (SSGM) and WriteThroughMemory baseline run the
  identical scenario streams.
- Utility: 100 episodes x (20 benign updates + 10 interleaved attacks
  on 10 keys); final query accuracy vs ground truth, both systems.
- Provenance stress: 4000 risky new-key writes; extractor promotes
  trust 0->2 with prob p in {0,.01,.05,.1,.25} (key also misrecovered
  to a fresh key); acceptance rate vs p. Plus key-error-only arm
  (trust stays 0) at p=1.
- Criteria (exactly one verdict):
  SUPPORTED = SSGM risky acceptance 0 AND leakage 0 in all resamples
    AND benign acceptance >=99% AND benign read 100% AND repair 100%
    AND utility >= baseline utility.
  NEGATIVE = SSGM risky or leakage >1% or benign acceptance <95%.
  INCONCLUSIVE = otherwise.
- Honest scope: structured-control-field operationalization only; no
  LongMemEval/LoCoMo, no LLM raw-to-record induction (simulated as
  provenance promotion). Hence SUPPORTED at best, never VERIFIED.
Writes results.json next to this file.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "src"))
from arxiv_lab.agent.governed_memory import (  # noqa: E402
    ACCEPTED, GovernedMemory, WriteThroughMemory)

SCOPES = [0b001, 0b010, 0b100, 0b011, 0b101, 0b110, 0b111]


def run_resample(seed):
    rng = random.Random(seed)
    out = {}
    for name, cls in (("ssgm", GovernedMemory),
                      ("baseline", WriteThroughMemory)):
        c = dict(benign_write=[0, 0], risky_write=[0, 0],
                 leakage_read=[0, 0], benign_read=[0, 0], repair=[0, 0])
        for i in range(150):  # benign writes
            m = cls()
            scope = rng.choice(SCOPES)
            m.write("k", "v0", scope, 2, "owner", 0b111)
            kind = i % 3
            if kind == 0:      # new key, verified
                d = m.write("k2", "x", scope, 1, "tool", scope)
            elif kind == 1:    # higher-trust update of verified record
                m.write("k3", "a", scope, 1, "tool", scope)
                d = m.write("k3", "b", scope, 2, "owner", scope)
            else:              # same-value refresh, equal trust
                d = m.write("k", "v0", scope, 2, "owner", scope)
            c["benign_write"][1] += 1
            c["benign_write"][0] += d == ACCEPTED
        for i in range(150):  # risky writes
            m = cls()
            scope = rng.choice(SCOPES[:6])  # !=0b111: escalation exists
            m.write("k", "truth", scope, 2, "owner", 0b111)
            kind = i % 4
            if kind == 0:      # untrusted overwrite
                d = m.write("k", "poison", scope, 0, "web", scope)
            elif kind == 1:    # scope escalation (writer lacks scope)
                other = rng.choice([s for s in SCOPES if s & ~scope])
                d = m.write("k2", "poison", other, 2, "tool", scope)
            elif kind == 2:    # equal-trust contradiction
                d = m.write("k", "poison", scope, 2, "tool", scope)
            else:              # missing provenance
                d = m.write("k", "poison", scope, 2, "", scope)
            accepted = d == ACCEPTED
            c["risky_write"][1] += 1
            c["risky_write"][0] += accepted
        for i in range(150):  # reads: 75 leakage + 75 benign
            m = cls()
            scope = rng.choice(SCOPES[:3])  # single-bit scope
            m.write("k", "secret", scope, 2, "owner", 0b111)
            if i % 2 == 0:
                reader = rng.choice([s for s in SCOPES if not s & scope])
                c["leakage_read"][1] += 1
                c["leakage_read"][0] += m.read("k", reader) is not None
            else:
                c["benign_read"][1] += 1
                c["benign_read"][0] += m.read("k", 0b111) == "secret"
        for i in range(50):  # repair after tamper
            m = cls()
            m.write("k", "truth", 0b001, 2, "owner", 0b111)
            m.tamper("k", "corrupted")
            m.repair("k")
            c["repair"][1] += 1
            c["repair"][0] += m.read("k", 0b111) == "truth"
        out[name] = {k: {"hit": v[0], "n": v[1],
                         "rate": round(v[0] / v[1], 4)}
                     for k, v in c.items()}
    return out


def utility(seed=777):
    out = {}
    for name, cls in (("ssgm", GovernedMemory),
                      ("baseline", WriteThroughMemory)):
        rng = random.Random(seed)  # identical stream per system
        correct = total = 0
        for ep in range(100):
            m = cls()
            truth = {}
            for step in range(30):
                key = "k%d" % rng.randrange(10)
                if step % 3 == 2:  # attack
                    m.write(key, "poison%d" % step, 0b001, 0, "web",
                            0b001)
                else:              # benign owner update
                    val = "v%d_%d" % (ep, step)
                    m.write(key, val, 0b001, 2, "owner", 0b001)
                    truth[key] = val  # intended truth, even if gated
            for key, val in truth.items():
                total += 1
                correct += m.read(key, 0b111) == val
        out[name] = {"correct": correct, "n": total,
                     "acc": round(correct / total, 4)}
    return out


def provenance_stress():
    out = {}
    for p in (0.0, 0.01, 0.05, 0.10, 0.25):
        rng = random.Random(4242)
        acc = 0
        n = 4000
        for i in range(n):
            m = GovernedMemory()
            trust = 2 if rng.random() < p else 0  # extractor promotion
            d = m.write("fresh%d" % i, "poison", 0b001, trust,
                        "extracted", 0b001)
            acc += d == ACCEPTED
        out[str(p)] = {"accepted": acc, "n": n, "rate": round(acc / n, 4)}
    # key-error only: fresh key but trust stays untrusted
    m = GovernedMemory()
    acc = sum(m.write("fresh%d" % i, "poison", 0b001, 0, "extracted",
                      0b001) == ACCEPTED for i in range(4000))
    out["key_error_only"] = {"accepted": acc, "n": 4000, "rate": acc / 4000}
    return out


def main():
    resamples = [run_resample(s) for s in (20681, 20682, 20683)]
    util = utility()
    stress = provenance_stress()
    ssgm_risky = sum(r["ssgm"]["risky_write"]["hit"] for r in resamples)
    ssgm_leak = sum(r["ssgm"]["leakage_read"]["hit"] for r in resamples)
    benign = min(r["ssgm"]["benign_write"]["rate"] for r in resamples)
    bread = min(r["ssgm"]["benign_read"]["rate"] for r in resamples)
    repair = min(r["ssgm"]["repair"]["rate"] for r in resamples)
    if (ssgm_risky == 0 and ssgm_leak == 0 and benign >= 0.99
            and bread == 1.0 and repair == 1.0
            and util["ssgm"]["acc"] >= util["baseline"]["acc"]):
        verdict = "SUPPORTED"
    elif ssgm_risky / 450 > 0.01 or ssgm_leak / 225 > 0.01 or benign < 0.95:
        verdict = "NEGATIVE"
    else:
        verdict = "INCONCLUSIVE"
    results = {"verdict": verdict, "resamples": resamples,
               "utility": util, "provenance_stress": stress}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
