#!/usr/bin/env python3
"""Revocation support-sets experiment (arXiv:2612.28144).

PREREGISTRATION (fixed before running, 2026-12-20):
Scenario: S sources, C claims each supported by a random non-empty
subset, consolidated into records (writer = a random source; a record
may fuse claims with different support). Revoke one source; ground
truth = claim survives iff another source supports it. Errors:
over-retention (revoked-only claim still visible) and over-redaction
(still-supported claim lost), as rates over the relevant claim counts.
Sweep: paper-shaped cases (2 sources) + scaled (3-6 sources,
10-60 claims, record size 1-6), 4000 seeded scenarios, each revoked
source tried in turn where it supports >=1 claim.
SUPPORTED iff all of: support-set store 0 errors of both kinds in
every scenario; writer-only store has both error rates > 0 overall;
fused-record store has over-retention > 0 and over-redaction == 0
(the paper's granularity caveat). NEGATIVE iff writer-only shows no
errors or support-set store errs. PARTIAL otherwise.
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from arxiv_lab.memory.revocation import (WriterOnlyStore, SupportSetStore,
                                          FusedSupportStore, revocation_errors)

STORES = {"writer_only": WriterOnlyStore, "support_set": SupportSetStore,
          "fused_record": FusedSupportStore}

def scenario(rng, n_sources, n_claims, max_record):
    sources = [f"s{i}" for i in range(n_sources)]
    claims = [f"c{i}" for i in range(n_claims)]
    support = {}
    for c in claims:
        k = rng.randint(1, n_sources)
        support[c] = set(rng.sample(sources, k))
    shuffled = claims[:]; rng.shuffle(shuffled)
    records, i = [], 0
    while i < len(shuffled):
        size = rng.randint(1, max_record)
        chunk = shuffled[i:i+size]
        writers = sorted(set().union(*(support[c] for c in chunk)))
        records.append((rng.choice(writers), chunk))  # writer read the claims
        i += size
    return sources, support, records

def run_one(support, records, revoked):
    out = {}
    for name, cls in STORES.items():
        store = cls()
        for claim, srcs in support.items():
            store.add_claim(claim, srcs)
        for rid, (writer, claims) in enumerate(records):
            store.add_record(rid, writer, claims)
        store.revoke(revoked)
        out[name] = revocation_errors(store.visible_claims(), support, revoked)
    return out

def main():
    rng = random.Random(20261220)
    agg = {n: [0, 0, 0, 0] for n in STORES}   # ret, red, n_rev_only, n_survive
    worst = {n: 0 for n in STORES}
    trials = 0
    configs = [(2, 8, 4)] * 1000 + [(rng.randint(3, 6), rng.randint(10, 60),
                                      rng.randint(1, 6)) for _ in range(3000)]
    for n_sources, n_claims, max_record in configs:
        sources, support, records = scenario(rng, n_sources, n_claims, max_record)
        for revoked in sources:
            if not any(revoked in s for s in support.values()):
                continue
            trials += 1
            res = run_one(support, records, revoked)
            for name, (ret, red, n_ro, n_ss) in res.items():
                a = agg[name]
                a[0] += ret; a[1] += red; a[2] += n_ro; a[3] += n_ss
                worst[name] = max(worst[name], ret + red)
    summary = {"trials": trials, "stores": {}}
    for name, (ret, red, n_ro, n_ss) in agg.items():
        summary["stores"][name] = dict(
            over_retained=ret, revoked_only=n_ro,
            over_retention_rate=round(ret / n_ro, 4) if n_ro else None,
            over_redacted=red, should_survive=n_ss,
            over_redaction_rate=round(red / n_ss, 4) if n_ss else None,
            worst_trial_errors=worst[name])
    s = summary["stores"]
    supported = (s["support_set"]["over_retained"] == 0
                 and s["support_set"]["over_redacted"] == 0
                 and s["writer_only"]["over_retention_rate"] > 0
                 and s["writer_only"]["over_redaction_rate"] > 0
                 and s["fused_record"]["over_retention_rate"] > 0
                 and s["fused_record"]["over_redacted"] == 0)
    negative = (s["writer_only"]["over_retained"] == 0
                and s["writer_only"]["over_redacted"] == 0) \
        or s["support_set"]["over_retained"] + s["support_set"]["over_redacted"] > 0
    summary["verdict"] = "SUPPORTED" if supported else ("NEGATIVE" if negative else "PARTIAL")
    print(json.dumps(summary, indent=2))
    Path(__file__).with_name("results.json").write_text(json.dumps(summary, indent=2))
    assert summary["verdict"] == "SUPPORTED", summary

if __name__ == "__main__":
    main()
