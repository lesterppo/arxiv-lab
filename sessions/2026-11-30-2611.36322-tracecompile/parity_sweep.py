#!/usr/bin/env python3
"""Python-vs-Rust parity sweep for tracecompile (arXiv 2611.36322).

Generates N random cases (seeded), computes the Python signature for
each with the real module, writes the case file, runs the Rust `parity`
binary, and requires 0 mismatches. A mismatch means the Rust port
diverged from the Python mechanism.

Case line format (tab-separated):
  family \\t params(k=v;k=v) \\t events(id,title,day,start,dur,parts+...;...)
  \\t contacts(name=phone;...) \\t decide_mode \\t gen_text
Signature (both sides print identically):
  family|workflow_canon|engine_ok|model_calls|starts|messages
"""
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

SESSION = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home() / "workspace/arxiv-lab-build/src"))
sys.path.insert(0, str(Path.home() / "workspace/arxiv-lab-build/tests"))

from arxiv_lab.agent.tracecompile import (  # noqa: E402
    Engine, World, compile_traces,
)

_spec = importlib.util.spec_from_file_location(
    "tcu", str(Path.home() / "workspace/arxiv-lab-build/tests/test_tracecompile_cpu.py"))
tcu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tcu)

RUST_BIN = SESSION / "rust/target/release/tracecompile"
N_CASES = 150

GEN_TEXTS = [
    "I will be late, sorry!",
    "Running late, see you soon.",
    "Heads up, delayed by a few minutes.",
    "Sorry, running behind schedule today.",
]


def canon_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return '"%s"' % v
    if isinstance(v, list):
        return "[" + ",".join(canon_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(f"{k}:{canon_value(x)}" for k, x in v.items()) + "}"
    raise ValueError(v)


def canon_binding(b):
    kind = b[0]
    if kind == "const":
        return "const:" + canon_value(b[1])
    if kind == "param":
        return "param:" + b[1]
    if kind == "param_time_add":
        return f"param_time_add:{b[1]}:{b[2]}"
    if kind == "param_time_add_param":
        return f"param_time_add_param:{b[1]}:{b[2]}"
    if kind == "result_field":
        segs = ".".join(
            (f"[{s}]" if isinstance(s, int) else s) for s in b[2])
        return f"result_field:{b[1]}:{segs}"
    if kind == "first_of":
        return f"first_of:{b[1]}"
    if kind == "decide":
        return f"decide:{b[1]}"
    if kind == "generate":
        return "generate"
    raise ValueError(b)


def canon_workflow(wf):
    parts = []
    for node in wf.nodes:
        b = ";".join(f"{k}={canon_binding(v)}"
                     for k, v in sorted(node.bindings.items()))
        parts.append(f"{node.kind}:{node.tool}:{b}")
    return "|".join(parts)


def python_signature(family, params, world, decide_mode, gen_text, workflows):
    wf = workflows[family]
    w = world.clone()

    def decide(cands, ctx):
        if not cands:
            raise ValueError("no candidates")
        if decide_mode == "first":
            return cands[0]
        if decide_mode == "last":
            return cands[-1]
        if decide_mode == "middle":
            return cands[len(cands) // 2]
        prefer = decide_mode.split(":", 1)[1]
        from arxiv_lab.agent.tracecompile import time_to_min
        return min(cands, key=lambda s: abs(time_to_min(s) - time_to_min(prefer)))

    eng = Engine(wf, w, decide_fn=decide,
                 generate_fn=lambda p: gen_text, task_text=None)
    out = eng.run(params)
    starts = sorted(f"{e.id}={e.start}" for e in w.events.values())
    msgs = ";".join(f"{m['to']}:{m['text']}" for m in w.messages)
    ok = "true" if out["ok"] else "false"
    return (f"{family}|{canon_workflow(wf)}|{ok}|{out['model_calls']}"
            f"|{','.join(starts)}|{msgs}")


def gen_world(rng):
    """Random world on 2026-12-01; returns (World, event list)."""
    from arxiv_lab.agent.tracecompile import Event
    titles = ["Team standup", "Design review", "Lunch", "Dentist",
              "Focus block", "Morning alarm", "Gym alarm", "Call with Ana"]
    kinds = ["meeting"] * 6 + ["alarm"] * 2
    events = []
    starts = rng.sample(
        [f"{h:02d}:{m:02d}" for h in range(6, 20) for m in (0, 30)], 7)
    for i in range(7):
        eid = f"alarm{i+1}" if kinds[i] == "alarm" else f"ev{i+1:03d}"
        dur = rng.choice([5, 30, 45, 60, 120]) if kinds[i] == "alarm" \
            else rng.choice([30, 45, 60, 120])
        parts = rng.sample(["Ana", "Bo", "Cy"], rng.randint(0, 2))
        events.append(Event(eid, titles[i], "2026-12-01", starts[i], dur,
                            parts, kinds[i]))
    contacts = {"Ana": "+100", "Bo": "+200"}
    return World(events, contacts), events


def serialize_case(family, params, world, decide_mode, gen_text):
    p = ";".join(f"{k}={v}" for k, v in params.items())
    evs = ";".join(
        f"{e.id},{e.title},{e.day},{e.start},{e.duration_min},"
        f"{'+'.join(e.participants)}" for e in world.events.values())
    contacts = ";".join(f"{k}={v}" for k, v in world.contacts.items())
    return "\t".join([family, p, evs, contacts, decide_mode, gen_text])


def main():
    rng = random.Random(20261130)
    # fixed train traces (same base world + train params as the Rust side)
    w0 = tcu.make_world()
    workflows = {}
    for fam, plist in (("move-alarm", tcu.F1_PARAMS),
                       ("reschedule", tcu.F2_PARAMS),
                       ("notify-late", tcu.F3_PARAMS)):
        traces = [tcu.oracle_trace(fam, p, w0)[0] for p in plist]
        workflows[fam] = compile_traces(traces)

    cases, expected = [], []
    per_family = N_CASES // 3
    for fam in ("move-alarm", "reschedule", "notify-late"):
        made = 0
        while made < per_family:
            world, events = gen_world(rng)
            decide_mode = rng.choice(
                ["first", "middle", "last", "nearest:10:00",
                 "nearest:14:30", "nearest:18:00"])
            gen_text = rng.choice(GEN_TEXTS)
            if fam == "move-alarm":
                ev = rng.choice([e for e in events if e.kind == "alarm"])
                params = {"event_id": ev.id, "day": "2026-12-01",
                          "start": ev.start,
                          "delta_min": rng.choice([15, 30, 45])}
            elif fam == "reschedule":
                ev = rng.choice([e for e in events if e.kind == "meeting"])
                params = {"event_id": ev.id, "day": "2026-12-01",
                          "after": rng.choice(["08:00", "09:00", "13:00"]),
                          "duration_min": rng.choice([30, 45, 60]),
                          "prefer": rng.choice(["10:00", "11:30", "17:00"])}
                if not world.find_free_slots(
                        "2026-12-01", params["after"],
                        params["duration_min"], 5):
                    continue  # no free slot: regenerate
            else:
                ev = rng.choice([e for e in events if e.kind == "meeting"])
                params = {"event_id": ev.id, "day": "2026-12-01",
                          "recipient": rng.choice(["Ana", "Bo"]),
                          "delay_min": rng.choice([10, 15, 20])}
            cases.append(serialize_case(fam, params, world, decide_mode,
                                         gen_text))
            expected.append(python_signature(
                fam, params, world, decide_mode, gen_text, workflows))
            made += 1

    case_file = SESSION / "rust/parity_cases.txt"
    case_file.write_text("\n".join(cases) + "\n")
    proc = subprocess.run([str(RUST_BIN), "parity", str(case_file)],
                          capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        print("RUST PARITY BINARY FAILED:", proc.stderr[-2000:])
        sys.exit(1)
    got = [l for l in proc.stdout.splitlines() if l.strip()]
    print(f"cases: {len(cases)}, rust lines: {len(got)}")
    mismatches = 0
    for i, (e, g) in enumerate(zip(expected, got)):
        if e != g:
            mismatches += 1
            print(f"MISMATCH case {i}:\n  py: {e}\n  rs: {g}")
            if mismatches >= 5:
                break
    print(f"parity mismatches: {mismatches}/{len(expected)}")
    if mismatches:
        sys.exit(1)
    print("PARITY VERIFIED: 0 mismatches")


if __name__ == "__main__":
    main()
