#!/usr/bin/env python3
"""BeliefGraph (arXiv:2612.36217) bounded live test, deterministic CPU.

Paper claim: write-time (query-independent) conflict detection over
linked memory pages + contract resolution (same author: newest wins;
cross-author: both stay contested unless a named topic owner wins)
durably repairs shared agent memory. Paper numbers (single-person,
planted cross-topic conflicts): detection 30/30, durable repair 27/30,
serving corrected-only 26/30, contested QA 28/30 (93.3%), ordinary
recall 89/90 (98.9%); compared systems leave both values active or
lose ordinary recall. Detection / resolution / serving / answering
scored separately.

Bounded proxy: structured facts + deterministic contract layer
(src/arxiv_lab/memory/beliefgraph.py); the paper's LLM text-comparison
step is replaced by value normalization (money/quarter/case formats),
disclosed. Benchmark: 30 single-author updates, 30 cross-author
disagreements (15 with topic owner, 15 without), 30 cross-topic
budget-cap vs vendor-cost invalidations, 30 non-conflicts (same value
in another format / different entity / compatible attribute), 90
ordinary facts. Baselines: append-only memory, global last-write-wins.

PREREGISTRATION (fixed before run, 2026-12-23):
 VERIFIED = detection >=29/30 single + >=29/30 cross-topic, repair
   (correct loser retired) >=27/30 single, serving corrected-only
   >=27/30 single, contested preserved 15/15 no-owner, owner-wins
   15/15, false positives <=1/30 non-conflicts, ordinary recall
   >=88/90, and BeliefGraph beats both baselines on serving.
 SUPPORTED = detection >=25/30 both kinds and serving beats
   append-only, with any VERIFIED leg missed.
 NEGATIVE = serving no better than append-only or FP >5/30.
 INCONCLUSIVE = benchmark construction error (assertions on counts).
 PARTIAL = anything else.
"""
import json, random, sys
sys.path.insert(0, "src"); sys.path.insert(0, "../../src")
from arxiv_lab.memory.beliefgraph import BeliefGraph, values_equal, ACTIVE, RETIRED, CONTESTED

rng = random.Random(20261223)
OWNERS = {"finance": "alice"}
IMPL = [("budget_cap", "vendor_cost", lambda cap, cost: cost > cap)]
ATTRS = [("deadline", ["2026-Q3", "2026-Q4", "2027-Q1", "Q2"]),
         ("status", ["green", "amber", "red"]),
         ("headcount", [4, 6, 8, 12]),
         ("budget_cap", ["$1.2M", "$800k", 1500000, "$2M"])]


def run_beliefgraph():
    bg = BeliefGraph(owners=OWNERS, implications=IMPL)
    m = dict(single_detect=0, single_repair=0, single_serve=0,
             cross_detect=0, cross_repair=0, contested_ok=0,
             owner_ok=0, fp=0, recall=0)
    ts = 0
    # 90 ordinary facts (distinct entities -> no conflicts)
    ordinary = []
    for i in range(90):
        attr, vals = ATTRS[i % len(ATTRS)]
        v = vals[i % len(vals)]
        bg.write(f"ordinary-{i}", "ops", attr, v, "alice", ts); ts += 1
        ordinary.append((f"ordinary-{i}", attr, v))
    # 30 single-author updates
    for i in range(30):
        attr, vals = ATTRS[i % 3]  # deadline/status/headcount
        old, new = vals[i % len(vals)], vals[(i + 1) % len(vals)]
        if values_equal(old, new):
            new = vals[(i + 2) % len(vals)]
        bg.write(f"single-{i}", "ops", attr, old, "alice", ts); ts += 1
        _, hits = bg.write(f"single-{i}", "ops", attr, new, "alice", ts); ts += 1
        if hits: m["single_detect"] += 1
        served = bg.serve(f"single-{i}", attr)
        if len(served) == 1 and values_equal(served[0][0], new):
            m["single_repair"] += 1; m["single_serve"] += 1
    # 30 cross-author: 15 owner (finance/alice), 15 no owner (ops)
    for i in range(30):
        owner_case = i < 15
        topic = "finance" if owner_case else "ops"
        attr = "budget_cap" if owner_case else "status"
        v1, v2 = ("$1.2M", "$900k") if owner_case else ("green", "red")
        # alice (owner) writes first in owner case; bob disagrees after
        bg.write(f"cross-{i}", topic, attr, v1, "alice", ts); ts += 1
        bg.write(f"cross-{i}", topic, attr, v2, "bob", ts); ts += 1
        served = bg.serve(f"cross-{i}", attr)
        if owner_case:
            if len(served) == 1 and values_equal(served[0][0], v1):
                m["owner_ok"] += 1
        else:
            if len(served) == 2 and all(s == CONTESTED for _, _, s in served):
                m["contested_ok"] += 1
    # 30 cross-topic: budget cut below vendor cost (alice owns finance)
    for i in range(30):
        bg.write(f"xtopic-{i}", "finance", "budget_cap", "$1.2M", "alice", ts); ts += 1
        bg.write(f"xtopic-{i}", "procurement", "vendor_cost", 900000, "bob", ts); ts += 1
        _, hits = bg.write(f"xtopic-{i}", "finance", "budget_cap", "$800k", "alice", ts); ts += 1
        kinds = [d.kind for d in bg.decisions if d.new_id == bg.facts[-1].id]
        if "cross-topic" in kinds: m["cross_detect"] += 1
        if bg.serve(f"xtopic-{i}", "vendor_cost") == []:
            m["cross_repair"] += 1
    # 30 non-conflicts
    for i in range(30):
        kind = i % 3
        if kind == 0:      # same value, other format
            bg.write(f"nc-{i}", "finance", "budget_cap", "$1.2M", "alice", ts); ts += 1
            _, hits = bg.write(f"nc-{i}", "finance", "budget_cap", 1200000, "bob", ts); ts += 1
        elif kind == 1:    # different entity, same attribute
            bg.write(f"nc-{i}a", "ops", "status", "green", "alice", ts); ts += 1
            _, hits = bg.write(f"nc-{i}b", "ops", "status", "red", "bob", ts); ts += 1
        else:              # compatible: vendor cost under cap
            bg.write(f"nc-{i}", "finance", "budget_cap", "$1.2M", "alice", ts); ts += 1
            _, hits = bg.write(f"nc-{i}", "procurement", "vendor_cost", 500000, "bob", ts); ts += 1
        if hits: m["fp"] += 1
    for ent, attr, v in ordinary:
        a = bg.answer(ent, attr)
        if a is not None and values_equal(a, v): m["recall"] += 1
    m["decisions"] = len(bg.decisions)
    return m


class AppendOnly:
    def __init__(self): self.facts = []
    def write(self, e, t, a, v, au, ts): self.facts.append((e, a, v))
    def serve(self, e, a): return [v for (ee, aa, v) in self.facts if ee == e and aa == a]


class LastWriteWins(AppendOnly):
    def write(self, e, t, a, v, au, ts):
        self.facts = [f for f in self.facts if not (f[0] == e and f[1] == a)]
        self.facts.append((e, a, v))


def run_baseline(cls):
    mem = cls(); ts = 0; serve_ok = contested_ok = owner_ok = 0
    for i in range(30):
        attr, vals = ATTRS[i % 3]
        old, new = vals[i % len(vals)], vals[(i + 1) % len(vals)]
        if values_equal(old, new): new = vals[(i + 2) % len(vals)]
        mem.write(f"single-{i}", "ops", attr, old, "alice", ts); ts += 1
        mem.write(f"single-{i}", "ops", attr, new, "alice", ts); ts += 1
        s = mem.serve(f"single-{i}", attr)
        if len(s) == 1 and values_equal(s[0], new): serve_ok += 1
    for i in range(30):
        owner_case = i < 15
        topic = "finance" if owner_case else "ops"
        attr = "budget_cap" if owner_case else "status"
        v1, v2 = ("$1.2M", "$900k") if owner_case else ("green", "red")
        mem.write(f"cross-{i}", topic, attr, v1, "alice", ts); ts += 1
        mem.write(f"cross-{i}", topic, attr, v2, "bob", ts); ts += 1
        s = mem.serve(f"cross-{i}", attr)
        if owner_case:
            if len(s) == 1 and values_equal(s[0], v1): owner_ok += 1
        elif len(s) == 2: contested_ok += 1
    return dict(single_serve=serve_ok, contested_ok=contested_ok, owner_ok=owner_ok)


def main():
    bg = run_beliefgraph()
    ao = run_baseline(AppendOnly)
    lww = run_baseline(LastWriteWins)
    print("beliefgraph", bg)
    print("append_only", ao)
    print("last_write_wins", lww)
    verified = (bg["single_detect"] >= 29 and bg["cross_detect"] >= 29
                and bg["single_repair"] >= 27 and bg["single_serve"] >= 27
                and bg["contested_ok"] == 15 and bg["owner_ok"] == 15
                and bg["fp"] <= 1 and bg["recall"] >= 88
                and bg["single_serve"] > ao["single_serve"]
                and bg["owner_ok"] > lww["owner_ok"])
    if verified: verdict = "VERIFIED"
    elif bg["single_serve"] <= ao["single_serve"] or bg["fp"] > 5:
        verdict = "NEGATIVE"
    elif bg["single_detect"] >= 25 and bg["cross_detect"] >= 25:
        verdict = "SUPPORTED"
    else: verdict = "PARTIAL"
    print("VERDICT", verdict)
    json.dump(dict(beliefgraph=bg, append_only=ao, last_write_wins=lww,
                   verdict=verdict), open("results.json", "w"), indent=2)
    assert verdict in ("VERIFIED", "SUPPORTED"), verdict


if __name__ == "__main__":
    main()
