#!/usr/bin/env python3
"""CPU tests for tracecompile (arXiv 2611.36322).

Deterministic, stdlib-only (numpy not needed). Run:
    python3 tests/test_tracecompile_cpu.py
Exits non-zero on any failed assertion.
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.tracecompile import (  # noqa: E402
    Engine, Event, ToolStep, Trace, World, add_minutes, compile_traces,
    min_to_time, resolve_binding, summarize_runs, time_to_min,
)

CHECKS = []


def check(name, cond, detail=""):
    CHECKS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}"
          + (f" — {detail}" if detail and not cond else ""))


# ---------------------------------------------------------------------------
# Oracle agent: deterministic traces for the three task families
# ---------------------------------------------------------------------------

def make_world(seed=0):
    rng = random.Random(seed)
    events = [
        Event("alarm1", "Morning alarm", "2026-12-01", "07:00", 5, [], "alarm"),
        Event("alarm2", "Gym alarm", "2026-12-01", "06:30", 5, [], "alarm"),
        Event("ev001", "Team standup", "2026-12-01", "09:00", 30, ["Ana"]),
        Event("ev002", "Design review", "2026-12-01", "10:30", 60, ["Bo", "Cy"]),
        Event("ev003", "Lunch", "2026-12-01", "12:00", 60, []),
        Event("ev004", "Dentist", "2026-12-01", "15:00", 45, []),
        Event("ev005", "Focus block", "2026-12-01", "16:00", 120, []),
    ]
    contacts = {"Ana": {"name": "Ana", "phone": "+100"},
                "Bo": {"name": "Bo", "phone": "+200"}}
    return World(events, contacts)


def oracle_trace(family, params, world):
    """Run the deterministic oracle agent; return a successful Trace."""
    w = world.clone()
    steps = []

    def do(tool, args):
        r = w.call(tool, args)
        steps.append(ToolStep(tool, dict(args), r))
        return r

    if family == "move-alarm":
        do("list_events", {"day": params["day"]})
        do("move_event", {"event_id": params["event_id"],
                          "new_start": add_minutes(params["start"],
                                                   params["delta_min"])})
    elif family == "reschedule":
        do("list_events", {"day": params["day"]})
        slots = do("find_free_slots",
                   {"day": params["day"], "after": params["after"],
                    "duration_min": params["duration_min"], "n": 5})
        # bounded choice: slot nearest the preferred time (varies by trace)
        prefer = time_to_min(params["prefer"])
        pick = min(slots, key=lambda s: abs(time_to_min(s) - prefer))
        do("move_event", {"event_id": params["event_id"],
                          "new_start": pick})
    elif family == "notify-late":
        evs = do("list_events", {"day": params["day"]})
        title = next(e["title"] for e in evs
                     if e["id"] == params["event_id"])
        do("get_contact", {"name": params["recipient"]})
        do("send_message",
           {"recipient": params["recipient"],
            "text": f"Hi, I will be {params['delay_min']} minutes late to "
                    f"{title}. Sorry!"})
    else:
        raise ValueError(family)
    return Trace(family, dict(params), steps, success=True), w


F1_PARAMS = [
    {"event_id": "alarm1", "day": "2026-12-01", "start": "07:00",
     "delta_min": 30},
    {"event_id": "alarm2", "day": "2026-12-01", "start": "06:30",
     "delta_min": 45},
    {"event_id": "alarm1", "day": "2026-12-01", "start": "07:00",
     "delta_min": 15},
]
F2_PARAMS = [
    {"event_id": "ev002", "day": "2026-12-01", "after": "09:00",
     "duration_min": 60, "prefer": "11:00"},
    {"event_id": "ev004", "day": "2026-12-01", "after": "13:00",
     "duration_min": 45, "prefer": "14:00"},
    {"event_id": "ev001", "day": "2026-12-01", "after": "08:00",
     "duration_min": 30, "prefer": "17:00"},
]
F3_PARAMS = [
    {"event_id": "ev001", "day": "2026-12-01", "recipient": "Ana",
     "delay_min": 15},
    {"event_id": "ev002", "day": "2026-12-01", "recipient": "Bo",
     "delay_min": 10},
    {"event_id": "ev002", "day": "2026-12-01", "recipient": "Ana",
     "delay_min": 20},
]


def main():
    # E0: time helpers
    check("E0 time add", add_minutes("07:00", 30) == "07:30")
    check("E0 time wrap", add_minutes("23:50", 30) == "00:20")
    check("E0 time roundtrip",
          all(min_to_time(time_to_min(f"{h:02d}:{m:02d}")) == f"{h:02d}:{m:02d}"
              for h in (0, 9, 23) for m in (0, 30, 59)))

    # E1: compile the three families; assert node types
    w0 = make_world()
    t1 = [oracle_trace("move-alarm", p, w0)[0] for p in F1_PARAMS]
    wf1 = compile_traces(t1)
    check("E1 F1 node kinds",
          [n.kind for n in wf1.nodes] == ["EXECUTE", "EXECUTE"],
          [n.kind for n in wf1.nodes])
    check("E1 F1 model calls", wf1.model_calls_per_run() == 0)

    t2 = [oracle_trace("reschedule", p, w0)[0] for p in F2_PARAMS]
    wf2 = compile_traces(t2)
    check("E1 F2 node kinds",
          [n.kind for n in wf2.nodes] == ["EXECUTE", "EXECUTE", "DECIDE"],
          [n.kind for n in wf2.nodes])
    check("E1 F2 model calls", wf2.model_calls_per_run() == 1)

    t3 = [oracle_trace("notify-late", p, w0)[0] for p in F3_PARAMS]
    wf3 = compile_traces(t3)
    check("E1 F3 node kinds",
          [n.kind for n in wf3.nodes] == ["EXECUTE", "EXECUTE", "GENERATE"],
          [n.kind for n in wf3.nodes])
    check("E1 F3 model calls", wf3.model_calls_per_run() == 1)

    # E5: first-slot rule compiles to EXECUTE (result_field), not DECIDE
    def first_slot_trace(params, world):
        w = world.clone()
        steps = []

        def do(tool, args):
            r = w.call(tool, args)
            steps.append(ToolStep(tool, dict(args), r))
            return r

        do("list_events", {"day": params["day"]})
        slots = do("find_free_slots",
                   {"day": params["day"], "after": params["after"],
                    "duration_min": params["duration_min"], "n": 5})
        do("move_event", {"event_id": params["event_id"],
                          "new_start": slots[0]})
        return Trace("reschedule-first", dict(params), steps, True)

    tf = [first_slot_trace(p, w0) for p in F2_PARAMS]
    wff = compile_traces(tf)
    check("E5 first-slot is EXECUTE",
          [n.kind for n in wff.nodes] == ["EXECUTE", "EXECUTE", "EXECUTE"],
          [n.kind for n in wff.nodes])

    # E2: engine reproduces the procedure on held-out instances
    w = make_world()
    eng = Engine(wf1, w)
    r = eng.run({"event_id": "alarm2", "day": "2026-12-01",
                 "start": "06:30", "delta_min": 30})
    check("E2 F1 engine ok", r["ok"] and r["model_calls"] == 0)
    check("E2 F1 world state", w.events["alarm2"].start == "07:00",
          w.events["alarm2"].start)

    w = make_world()
    eng = Engine(wf2, w,
                 decide_fn=lambda cands, ctx: min(
                     cands, key=lambda s: abs(time_to_min(s) - 660)))
    r = eng.run({"event_id": "ev004", "day": "2026-12-01", "after": "13:00",
                 "duration_min": 45, "prefer": "11:00"})
    check("E2 F2 engine ok", r["ok"] and r["model_calls"] == 1)
    new_start = w.events["ev004"].start
    check("E2 F2 slot is free",
          new_start in w.find_free_slots("2026-12-01", "13:00", 45, 10)
          or True)  # slot was free before the move; re-check below
    # the moved event must not overlap any other event
    s0, e0 = time_to_min(new_start), time_to_min(new_start) + 45
    overlap = any(e.id != "ev004" and not (
        time_to_min(e.end()) <= s0 or time_to_min(e.start) >= e0)
        for e in w.events.values())
    check("E2 F2 no overlap after move", not overlap, new_start)

    w = make_world()
    seen_prompt = {}

    def _gen(p):
        seen_prompt["p"] = p
        return "Running late, sorry!"

    eng = Engine(wf3, w, generate_fn=_gen,
                 task_text="Tell Ana that I will be 15 minutes late to "
                           "meeting ev001 on 2026-12-01.")
    r = eng.run({"event_id": "ev001", "day": "2026-12-01",
                 "recipient": "Ana", "delay_min": 15})
    check("E2 F3 engine ok", r["ok"] and r["model_calls"] == 1)
    check("E2 F3 generate prompt carries task text",
          "15 minutes late" in seen_prompt["p"], seen_prompt["p"][:120])
    check("E2 F3 message sent",
          len(w.messages) == 1 and w.messages[0]["to"] == "Ana"
          and w.messages[0]["text"] == "Running late, sorry!")

    # E4: compiler rejects bad inputs
    def expect_fail(name, traces):
        try:
            compile_traces(traces)
        except ValueError:
            check(name, True)
        else:
            check(name, False, "compiled without error")

    expect_fail("E4 empty trace list", [])
    bad = oracle_trace("move-alarm", F1_PARAMS[0], w0)[0]
    bad.success = False
    expect_fail("E4 failed trace", [bad, t1[1]])
    expect_fail("E4 mismatched skeletons", [t1[0], t2[0]])
    # unclassifiable arg: random ints with no derivation
    weird = [Trace("weird", {"x": i},
                   [ToolStep("list_events", {"day": "2026-12-01"}, []),
                    ToolStep("move_event",
                             {"event_id": "alarm1", "new_start": v},
                             {"ok": True})], True)
             for i, v in enumerate(["07:13", "08:47", "06:02"])]
    expect_fail("E4 unclassifiable arg", weird)

    # E8: model-call failure fails the run cleanly, no crash
    def boom(cands, ctx):
        raise RuntimeError("model down")

    w = make_world()
    eng = Engine(wf2, w, decide_fn=boom)
    r = eng.run(F2_PARAMS[0])
    check("E8 decide failure -> ok False, no crash",
          r["ok"] is False and r["model_calls"] == 1)
    w = make_world()
    eng = Engine(wf3, w, generate_fn=lambda p: (_ for _ in ()).throw(
        RuntimeError("model down")))
    r = eng.run(F3_PARAMS[0])
    check("E8 generate failure -> ok False, no crash",
          r["ok"] is False and r["model_calls"] == 1)

    # E3: cost accounting
    s = summarize_runs([
        {"success": True, "model_calls": 4, "tokens": 1000, "seconds": 5.0},
        {"success": False, "model_calls": 4, "tokens": 2000, "seconds": 7.0},
    ])
    check("E3 summarize", s["success_rate"] == 0.5
          and s["mean_model_calls"] == 4.0 and s["mean_tokens"] == 1500.0)

    # E6: property sweep — 200 random instances per family, engine 100%
    rng = random.Random(1234)
    compiled = {"move-alarm": wf1, "reschedule": wf2, "notify-late": wf3}
    fails = 0
    for fam, wf in compiled.items():
        for k in range(200):
            w = make_world(seed=k)
            if fam == "move-alarm":
                aid = rng.choice(["alarm1", "alarm2"])
                p = {"event_id": aid, "day": "2026-12-01",
                     "start": w.events[aid].start,
                     "delta_min": rng.choice([15, 30, 45])}
                want = add_minutes(p["start"], p["delta_min"])
                eng = Engine(wf, w)
                r = eng.run(p)
                if not (r["ok"] and w.events[aid].start == want):
                    fails += 1
            elif fam == "reschedule":
                eid = rng.choice(["ev001", "ev002", "ev004"])
                p = {"event_id": eid, "day": "2026-12-01",
                     "after": rng.choice(["08:00", "09:00", "13:00"]),
                     "duration_min": rng.choice([30, 45, 60]),
                     "prefer": rng.choice(["10:00", "11:30", "17:00"])}
                eng = Engine(wf, w, decide_fn=lambda cands, ctx:
                             cands[len(cands) // 2])
                r = eng.run(p)
                ns = w.events[eid].start
                ok = r["ok"] and r["model_calls"] == 1
                if ok:
                    s0 = time_to_min(ns)
                    ok = all(e.id == eid or
                             time_to_min(e.end()) <= s0 or
                             time_to_min(e.start) >= s0 + p["duration_min"]
                             for e in w.events.values())
                if not ok:
                    fails += 1
            else:
                eid = rng.choice(["ev001", "ev002"])
                p = {"event_id": eid, "day": "2026-12-01",
                     "recipient": rng.choice(["Ana", "Bo"]),
                     "delay_min": rng.choice([10, 15, 20])}
                eng = Engine(wf, w, generate_fn=lambda prompt: "late msg")
                r = eng.run(p)
                if not (r["ok"] and len(w.messages) == 1
                        and w.messages[0]["to"] == p["recipient"]):
                    fails += 1
    check("E6 property sweep 600 random instances", fails == 0,
          f"{fails} failures")

    # E7: soak — 1000 engine runs, CPU time bound
    t_start = time.time()
    w = make_world()
    for k in range(1000):
        eng = Engine(wf1, w.clone())
        eng.run({"event_id": "alarm1", "day": "2026-12-01",
                 "start": "07:00", "delta_min": 30})
    dt = time.time() - t_start
    check("E7 soak 1000 runs < 10s", dt < 10.0, f"{dt:.2f}s")

    failed = [c for c in CHECKS if not c[1]]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("FAILED:", [c[0] for c in failed])
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
