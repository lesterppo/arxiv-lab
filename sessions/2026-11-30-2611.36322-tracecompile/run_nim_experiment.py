#!/usr/bin/env python3
"""Live trace-compile experiment (arXiv 2611.36322) via NVIDIA NIM.

Generator: nvidia/nemotron-3-nano-omni-30b-a3b-reasoning.

Design:
  Phase train:   full ReAct agent (NIM) on 3 training instances per
                 family (move-alarm / reschedule / notify-late); the
                 successful traces are compiled into typed workflows.
  Phase heldout: the SAME 6 held-out instances per family are solved
                 twice — once by the full ReAct agent, once by the
                 compiled-workflow engine — and compared on success
                 rate, model calls, tokens and wall time (paper claims
                 98x cheaper / 76x faster on AppWorld; ours is a small
                 synthetic world, so the honest comparison is the
                 per-run model-call and token ratio).
State is saved to live_state.json after every instance, so the run is
resumable: re-run with the same args to continue. The NIM client is NOT
part of this session (surrogate credentials must never be committed):
it is imported from $NIM_CLIENT_PATH (default /tmp/tracecompile).
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.expanduser("~/workspace/arxiv-lab-build/src"))
sys.path.insert(0, os.environ.get("NIM_CLIENT_PATH", "/tmp/tracecompile"))

from arxiv_lab.agent.tracecompile import (  # noqa: E402
    Engine, Event, Node, ToolStep, Trace, World, Workflow, add_minutes,
    compile_traces, summarize_runs, time_to_min,
)
from nim_client import generate  # noqa: E402  (surrogate client, /tmp only)

SESSION = Path(__file__).resolve().parent
STATE_FILE = SESSION / "live_state.json"
MAX_TOKENS = 8192
MAX_STEPS = 8

TOOL_DOCS = """You have these tools (call exactly one per turn):
- list_events(day): list events on a day. Args: {"day": "YYYY-MM-DD"}
- find_free_slots(day, after, duration_min, n): free start times on a day at/after a time. Args: {"day": ..., "after": "HH:MM", "duration_min": <int>, "n": 5}
- move_event(event_id, new_start): move an event. Args: {"event_id": ..., "new_start": "HH:MM"}
- get_contact(name): look up a contact. Args: {"name": ...}
- send_message(recipient, text): send a message. Args: {"recipient": ..., "text": ...}
Reply with exactly one line per turn, either:
ACTION: {"tool": "<name>", "args": {...}}
or, when the task is fully done:
FINAL: done
Conventions: always pass n=5 to find_free_slots; pass duration_min exactly as stated in the task; never invent event ids — use the ids list_events returns."""

FAMILIES = ("move-alarm", "reschedule", "notify-late")

TRAIN_PARAMS = {
    "move-alarm": [
        {"event_id": "alarm1", "day": "2026-12-01", "start": "07:00",
         "delta_min": 30},
        {"event_id": "alarm2", "day": "2026-12-01", "start": "06:30",
         "delta_min": 45},
        {"event_id": "alarm1", "day": "2026-12-01", "start": "07:00",
         "delta_min": 15},
    ],
    "reschedule": [
        {"event_id": "ev002", "day": "2026-12-01", "after": "09:00",
         "duration_min": 60, "prefer": "11:00"},
        {"event_id": "ev004", "day": "2026-12-01", "after": "13:00",
         "duration_min": 45, "prefer": "14:00"},
        {"event_id": "ev001", "day": "2026-12-01", "after": "08:00",
         "duration_min": 30, "prefer": "17:00"},
    ],
    "notify-late": [
        {"event_id": "ev001", "day": "2026-12-01", "recipient": "Ana",
         "delay_min": 15},
        {"event_id": "ev002", "day": "2026-12-01", "recipient": "Bo",
         "delay_min": 10},
        {"event_id": "ev002", "day": "2026-12-01", "recipient": "Ana",
         "delay_min": 20},
    ],
}

HELDOUT_PARAMS = {
    "move-alarm": [
        {"event_id": "alarm2", "day": "2026-12-01", "start": "06:30",
         "delta_min": 30},
        {"event_id": "alarm1", "day": "2026-12-01", "start": "07:00",
         "delta_min": 60},
        {"event_id": "alarm2", "day": "2026-12-01", "start": "06:30",
         "delta_min": 20},
        {"event_id": "alarm1", "day": "2026-12-01", "start": "07:00",
         "delta_min": 10},
        {"event_id": "alarm2", "day": "2026-12-01", "start": "06:30",
         "delta_min": 45},
        {"event_id": "alarm1", "day": "2026-12-01", "start": "07:00",
         "delta_min": 25},
    ],
    "reschedule": [
        {"event_id": "ev003", "day": "2026-12-01", "after": "11:00",
         "duration_min": 60, "prefer": "13:30"},
        {"event_id": "ev001", "day": "2026-12-01", "after": "09:30",
         "duration_min": 30, "prefer": "10:00"},
        {"event_id": "ev004", "day": "2026-12-01", "after": "14:00",
         "duration_min": 45, "prefer": "16:30"},
        {"event_id": "ev002", "day": "2026-12-01", "after": "10:00",
         "duration_min": 60, "prefer": "12:30"},
        {"event_id": "ev005", "day": "2026-12-01", "after": "15:00",
         "duration_min": 60, "prefer": "18:00"},
        {"event_id": "ev003", "day": "2026-12-01", "after": "12:30",
         "duration_min": 30, "prefer": "15:00"},
    ],
    "notify-late": [
        {"event_id": "ev003", "day": "2026-12-01", "recipient": "Bo",
         "delay_min": 5},
        {"event_id": "ev001", "day": "2026-12-01", "recipient": "Bo",
         "delay_min": 25},
        {"event_id": "ev002", "day": "2026-12-01", "recipient": "Ana",
         "delay_min": 30},
        {"event_id": "ev004", "day": "2026-12-01", "recipient": "Ana",
         "delay_min": 10},
        {"event_id": "ev003", "day": "2026-12-01", "recipient": "Ana",
         "delay_min": 20},
        {"event_id": "ev001", "day": "2026-12-01", "recipient": "Ana",
         "delay_min": 15},
    ],
}


def base_world() -> World:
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


def task_text(family, p):
    if family == "move-alarm":
        return (f"Move the alarm {p['event_id']} (currently {p['start']}) "
                f"{p['delta_min']} minutes later, on {p['day']}.")
    if family == "reschedule":
        return (f"Reschedule meeting {p['event_id']} on {p['day']} to a "
                f"free {p['duration_min']}-minute slot at or after "
                f"{p['after']}, preferably near {p['prefer']}.")
    return (f"Tell {p['recipient']} that I will be {p['delay_min']} minutes "
            f"late to meeting {p['event_id']} on {p['day']}.")


def check_success(family, params, world_before, world_after):
    """World-state success check (deterministic, not model self-report)."""
    if family == "move-alarm":
        want = add_minutes(params["start"], params["delta_min"])
        return world_after.events[params["event_id"]].start == want
    if family == "reschedule":
        ev = world_after.events[params["event_id"]]
        if time_to_min(ev.start) < time_to_min(params["after"]):
            return False
        # the moved slot must not overlap any other event
        s0 = time_to_min(ev.start)
        return all(e.id == ev.id or
                   time_to_min(e.end()) <= s0 or
                   time_to_min(e.start) >= s0 + params["duration_min"]
                   for e in world_after.events.values())
    # notify-late: the agent may address the message to the recipient's
    # name or to the phone number get_contact returned for them — both
    # reach the same person, so both count.
    if len(world_after.messages) != 1:
        return False
    m = world_after.messages[0]
    contact = world_before.contacts.get(params["recipient"], {})
    ok_to = {params["recipient"], contact.get("phone")}
    return (m["to"] in ok_to and len(m["text"].strip()) > 0
            and ("late" in m["text"].lower()))


def extract_action(text):
    """Find ACTION: {...} in a model reply; return (tool, args) or None."""
    if not text:
        return None
    m = re.search(r"ACTION\s*:", text)
    if not m:
        return None
    start = text.find("{", m.end())
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        return None
                    if isinstance(obj, dict) and "tool" in obj:
                        return obj["tool"], obj.get("args", {})
                    return None
    return None


def run_agent(family, params):
    """Full ReAct agent on one instance. Returns (trace_dict, world)."""
    world = base_world()
    before = world.clone()
    messages = [
        {"role": "system", "content": TOOL_DOCS},
        {"role": "user", "content": task_text(family, params)},
    ]
    steps, calls, tokens, t0 = [], 0, 0, time.time()
    raw_replies = []
    for _ in range(MAX_STEPS):
        out = generate(messages, temperature=0.0, max_tokens=MAX_TOKENS)
        if not (out["content"] or "").strip():
            out = generate(messages, temperature=0.0, max_tokens=16384)
        calls += 1
        tokens += (out["usage"].get("prompt_tokens", 0)
                   + out["usage"].get("completion_tokens", 0))
        raw_replies.append((out["content"] or "")[:2000])
        text = out["content"] or ""
        if re.search(r"^\s*FINAL\s*:", text, re.M):
            break
        parsed = extract_action(text)
        if parsed is None:
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content":
                             "OBSERVATION: error: no ACTION line found. "
                             "Reply with exactly one ACTION: {...} line."})
            continue
        tool, args = parsed
        try:
            result = world.call(tool, args)
        except Exception as e:  # noqa: BLE001
            result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        steps.append({"tool": tool, "args": args, "result": result})
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content":
                         f"OBSERVATION: {json.dumps(result)[:1500]}"})
    success = check_success(family, params, before, world)
    rec = {"family": family, "params": params, "steps": steps,
           "success": success, "model_calls": calls, "tokens": tokens,
           "seconds": round(time.time() - t0, 1),
           "raw_replies": raw_replies}
    return rec, world


def trace_from_record(rec):
    return Trace(rec["family"], rec["params"],
                 [ToolStep(s["tool"], s["args"], s["result"])
                  for s in rec["steps"]], rec["success"])


def compile_family(family, records):
    """Compile the largest same-skeleton group of successful traces.
    Drops traces that break compilation, recording why."""
    good = [r for r in records if r["success"] and r["steps"]]
    groups = {}
    for r in good:
        skel = tuple(s["tool"] for s in r["steps"])
        groups.setdefault(skel, []).append(r)
    if not groups:
        return None, "no successful traces"
    skel, members = max(groups.items(), key=lambda kv: len(kv[1]))
    dropped = [r for r in good if tuple(s["tool"] for s in r["steps"]) != skel]
    traces = [trace_from_record(r) for r in members]
    # drop traces whose args the compiler cannot derive, one at a time
    while traces:
        try:
            wf = compile_traces(traces)
            return wf, {"compiled_from": len(traces),
                        "dropped_skeleton": len(dropped),
                        "dropped_uncompilable": len(members) - len(traces)}
        except ValueError as e:
            traces = traces[:-1]
    return None, f"compile failed on all subsets of skeleton {skel}"


def workflow_from_dict(d):
    nodes = [Node(n["kind"], n["tool"],
                  {k: tuple(v) for k, v in n["bindings"].items()})
             for n in d["nodes"]]
    return Workflow(d["family"], nodes, d["source_traces"])


def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"train": {}, "workflows": {}, "compile_notes": {},
            "heldout_agent": {}, "heldout_engine": {}}


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=1))


ENGINE_TOKENS = {"n": 0}


def decide_via_model(cands, ctx):
    prefer = ctx["params"].get("prefer", "")
    prompt = ("Choose one time from this list of free slots: "
              f"{', '.join(cands)}. The user prefers times near {prefer}. "
              "Reply with ONLY the chosen time, in HH:MM format, nothing else.")
    for _ in range(2):
        out = generate([{"role": "user", "content": prompt}],
                       temperature=0.0, max_tokens=256)
        ENGINE_TOKENS["n"] += (out["usage"].get("prompt_tokens", 0)
                               + out["usage"].get("completion_tokens", 0))
        m = re.search(r"(\d{1,2}:\d{2})", out["content"] or "")
        if m:
            val = m.group(1)
            if val in cands:
                return val
    # last resort: nearest to the preference (still a valid candidate)
    return min(cands, key=lambda s: abs(time_to_min(s)
                                        - time_to_min(prefer or cands[0])))


def generate_via_model(prompt):
    out = generate([{"role": "user", "content":
                     prompt + " Reply with only the message text, no "
                     "quotes, no explanation."}],
                   temperature=0.0, max_tokens=512)
    ENGINE_TOKENS["n"] += (out["usage"].get("prompt_tokens", 0)
                           + out["usage"].get("completion_tokens", 0))
    text = (out["content"] or "").strip().strip('"').strip()
    return text or "I will be late, sorry."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="train,heldout-agent,heldout-engine")
    args = ap.parse_args()
    phases = set(args.phases.split(","))
    state = load_state()

    if "train" in phases:
        for fam in FAMILIES:
            for i, p in enumerate(TRAIN_PARAMS[fam]):
                key = f"{fam}:{i}"
                if key in state["train"]:
                    continue
                rec, _ = run_agent(fam, p)
                state["train"][key] = rec
                save_state(state)
                print(f"train {key} success={rec['success']} "
                      f"calls={rec['model_calls']} "
                      f"tokens={rec['tokens']}", flush=True)
            recs = [state["train"][f"{fam}:{i}"]
                    for i in range(len(TRAIN_PARAMS[fam]))]
            wf, note = compile_family(fam, recs)
            if wf is not None:
                state["workflows"][fam] = wf.to_dict()
                state["compile_notes"][fam] = note
                print(f"compiled {fam}: "
                      f"{[n.kind for n in wf.nodes]} "
                      f"model_calls/run={wf.model_calls_per_run()} "
                      f"note={note}", flush=True)
            else:
                state["compile_notes"][fam] = {"error": note}
                print(f"compile FAILED {fam}: {note}", flush=True)
            save_state(state)

    if "heldout-agent" in phases:
        for fam in FAMILIES:
            for i, p in enumerate(HELDOUT_PARAMS[fam]):
                key = f"{fam}:{i}"
                if key in state["heldout_agent"]:
                    continue
                rec, _ = run_agent(fam, p)
                state["heldout_agent"][key] = rec
                save_state(state)
                print(f"heldout-agent {key} success={rec['success']} "
                      f"calls={rec['model_calls']} "
                      f"tokens={rec['tokens']}", flush=True)

    if "heldout-engine" in phases:
        for fam in FAMILIES:
            if fam not in state["workflows"]:
                print(f"heldout-engine {fam}: no compiled workflow, skip",
                      flush=True)
                continue
            wf = workflow_from_dict(state["workflows"][fam])
            for i, p in enumerate(HELDOUT_PARAMS[fam]):
                key = f"{fam}:{i}"
                if key in state["heldout_engine"]:
                    continue
                world = base_world()
                before = world.clone()
                t0 = time.time()
                ENGINE_TOKENS["n"] = 0
                eng = Engine(wf, world, decide_fn=decide_via_model,
                             generate_fn=generate_via_model,
                             task_text=task_text(fam, p))
                out = eng.run(p)
                # engine ok + world-state check must BOTH hold
                ok = out["ok"] and check_success(fam, p, before, world)
                state["heldout_engine"][key] = {
                    "family": fam, "params": p, "success": ok,
                    "engine_ok": out["ok"], "model_calls": out["model_calls"],
                    "tokens": ENGINE_TOKENS["n"],
                    "seconds": round(time.time() - t0, 1),
                    "steps": out["steps"]}
                save_state(state)
                print(f"heldout-engine {key} success={ok} "
                      f"calls={out['model_calls']}", flush=True)

    # summary
    summary = {}
    for fam in FAMILIES:
        a = [state["heldout_agent"][f"{fam}:{i}"]
             for i in range(len(HELDOUT_PARAMS[fam]))
             if f"{fam}:{i}" in state["heldout_agent"]]
        e = [state["heldout_engine"][f"{fam}:{i}"]
             for i in range(len(HELDOUT_PARAMS[fam]))
             if f"{fam}:{i}" in state["heldout_engine"]]
        summary[fam] = {
            "agent": summarize_runs(a) if a else None,
            "engine": summarize_runs(e) if e else None,
            "workflow": state["workflows"].get(fam),
            "compile_notes": state["compile_notes"].get(fam),
        }
        if a and e:
            sa, se = summary[fam]["agent"], summary[fam]["engine"]
            summary[fam]["call_reduction"] = (
                sa["mean_model_calls"] / se["mean_model_calls"]
                if se["mean_model_calls"] else None)
            summary[fam]["token_reduction"] = (
                sa["mean_tokens"] / se["mean_tokens"]
                if se["mean_tokens"] else None)
    print("SUMMARY " + json.dumps(summary, indent=1, default=str), flush=True)
    (SESSION / "results.json").write_text(json.dumps(summary, indent=1,
                                                     default=str))


if __name__ == "__main__":
    main()
