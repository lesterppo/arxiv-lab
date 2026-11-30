"""Trace compilation — compile successful agent traces into typed workflows.

Paper: arXiv 2611.36322 (2026-11-26), "Compiling Agent Traces into Typed
Workflows for Cheaper and Faster Execution of Recurring Tasks".

Core mechanism, as implemented here:

1. A recurring task family has many instances sharing one procedure with
   different data (e.g. "move alarm X 30 minutes later", "reschedule
   meeting M to a free slot", "tell P I will be 15 minutes late to M").
2. A full agent solves a few TRAINING instances; each successful trace is
   a list of tool calls (tool, args, result).
3. The COMPILER aligns the traces on a common tool-call skeleton and
   classifies every step into one of the paper's three node types:
   - EXECUTE: computation / tool call whose arguments are a deterministic
     function of the task parameters and prior tool results (constant,
     parameter copy, time arithmetic, first-of-list, result-field
     extraction). Runs with NO model call.
   - DECIDE: one bounded choice over candidates a prior tool call
     declared (e.g. pick one free slot from the list). The choice varies
     across traces under (near-)identical inputs, so it is not a
     deterministic function — the engine asks the model once, with the
     candidate list as the whole choice set.
   - GENERATE: open-ended text (e.g. a message body) that no deterministic
     derivation explains. The engine asks the model once, with a prompt
     template.
4. The ENGINE runs the compiled workflow on held-out instances: EXECUTE
   nodes run tools directly, DECIDE/GENERATE nodes make exactly one
   bounded model call each. The claim under test: the compiled workflow
   solves held-out instances at the full agent's success rate while
   making far fewer model calls.

Only deterministic, model-free logic lives in this module (world
simulation, trace alignment, argument-derivation inference, compilation,
engine). The live model calls live in the session driver, not here.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# World: a tiny deterministic calendar / messaging simulator
# ---------------------------------------------------------------------------

_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


def time_to_min(t: str) -> int:
    m = _TIME_RE.match(t.strip())
    if not m:
        raise ValueError(f"bad time {t!r}")
    return int(m.group(1)) * 60 + int(m.group(2))


def min_to_time(mins: int) -> str:
    mins %= 24 * 60
    return f"{mins // 60:02d}:{mins % 60:02d}"


def add_minutes(t: str, delta: int) -> str:
    return min_to_time(time_to_min(t) + delta)


@dataclass
class Event:
    id: str
    title: str
    day: str  # e.g. "2026-12-01"
    start: str  # "HH:MM"
    duration_min: int = 60
    participants: list = field(default_factory=list)
    kind: str = "meeting"  # "meeting" | "alarm"

    def end(self) -> str:
        return min_to_time(time_to_min(self.start) + self.duration_min)

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "day": self.day,
                "start": self.start, "end": self.end(),
                "duration_min": self.duration_min,
                "participants": list(self.participants), "kind": self.kind}


class World:
    """Deterministic world state: events + sent messages + contacts."""

    def __init__(self, events=None, contacts=None):
        self.events = {e.id: copy.deepcopy(e) for e in (events or [])}
        self.contacts = dict(contacts or {})
        self.messages = []  # list of {"to":..., "text":...}

    def clone(self) -> "World":
        w = World()
        w.events = copy.deepcopy(self.events)
        w.contacts = dict(self.contacts)
        w.messages = copy.deepcopy(self.messages)
        return w

    # -- tools ------------------------------------------------------------
    def list_events(self, day: str) -> list:
        return [e.to_dict() for e in sorted(self.events.values(),
                                            key=lambda e: (e.day, e.start))
                if e.day == day]

    def find_free_slots(self, day: str, after: str, duration_min: int,
                        n: int = 5) -> list:
        """Free start times on `day` at/after `after`, 30-min grid, no overlap."""
        busy = [(time_to_min(e.start), time_to_min(e.end()))
                for e in self.events.values() if e.day == day]
        out = []
        t = time_to_min(after)
        # align to the 30-min grid
        t = ((t + 29) // 30) * 30
        while t + duration_min <= 22 * 60 and len(out) < n:
            if all(t + duration_min <= b0 or t >= b1 for b0, b1 in busy):
                out.append(min_to_time(t))
            t += 30
        return out

    def move_event(self, event_id: str, new_start: str) -> dict:
        e = self.events.get(event_id)
        if e is None:
            return {"ok": False, "error": f"no event {event_id}"}
        e.start = new_start
        return {"ok": True, "event": e.to_dict()}

    def create_event(self, title: str, day: str, start: str,
                     duration_min: int = 60, participants=None) -> dict:
        eid = f"ev{len(self.events) + 1:03d}"
        e = Event(eid, title, day, start, duration_min,
                  participants or [], "meeting")
        self.events[eid] = e
        return {"ok": True, "event": e.to_dict()}

    def send_message(self, recipient: str, text: str) -> dict:
        self.messages.append({"to": recipient, "text": text})
        return {"ok": True, "sent_to": recipient}

    def get_contact(self, name: str) -> dict:
        c = self.contacts.get(name)
        if c is None:
            return {"ok": False, "error": f"no contact {name}"}
        return {"ok": True, "contact": c}

    # -- generic dispatch (what the engine / agent call) ------------------
    def call(self, tool: str, args: dict) -> dict:
        fn = {"list_events": lambda: self.list_events(args["day"]),
              "find_free_slots": lambda: self.find_free_slots(
                  args["day"], args["after"], args["duration_min"],
                  args.get("n", 5)),
              "move_event": lambda: self.move_event(args["event_id"],
                                                    args["new_start"]),
              "create_event": lambda: self.create_event(
                  args["title"], args["day"], args["start"],
                  args.get("duration_min", 60),
                  args.get("participants", [])),
              "send_message": lambda: self.send_message(args["recipient"],
                                                        args["text"]),
              "get_contact": lambda: self.get_contact(args["name"])}[tool]
        return fn()


TOOLS = ("list_events", "find_free_slots", "move_event", "create_event",
         "send_message", "get_contact")


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------

@dataclass
class ToolStep:
    tool: str
    args: dict
    result: object = None  # tool return value (JSON-able)

    def to_dict(self) -> dict:
        return {"tool": self.tool, "args": copy.deepcopy(self.args),
                "result": copy.deepcopy(self.result)}


@dataclass
class Trace:
    family: str
    params: dict  # task parameters, e.g. {"event_id":..., "delta_min": 30}
    steps: list  # list[ToolStep]
    success: bool = True

    def skeleton(self) -> tuple:
        return tuple(s.tool for s in self.steps)


# ---------------------------------------------------------------------------
# Argument-derivation inference
# ---------------------------------------------------------------------------
# A binding says how an argument value is produced at run time:
#   ("const", value)                 same value in every trace
#   ("param", name)                  equals task parameter `name`
#   ("param_time_add", name, delta)  time param + delta minutes
#   ("param_time_add_param", name, d) time param + task param `d` minutes
#   ("result_field", step, path)     field of a prior step's result
#   ("first_of", step)               first element of a prior list result
#   ("decide", step, field)          bounded choice among candidates
#                                    listed in a prior step's result
#   ("generate", template)           open-ended text (model call)
# ---------------------------------------------------------------------------

def _get_path(obj, path):
    cur = obj
    for key in path:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        elif isinstance(cur, list) and isinstance(key, int) and key < len(cur):
            cur = cur[key]
        else:
            return None
    return cur


def _is_time(v) -> bool:
    return isinstance(v, str) and bool(_TIME_RE.match(v.strip()))


def _result_lists(step: ToolStep) -> list:
    """Candidate lists a step's result offers for DECIDE (list of scalars
    or list of dicts with an identifying field)."""
    r = step.result
    if isinstance(r, list) and r:
        return [r]
    if isinstance(r, dict):
        return [v for v in r.values() if isinstance(v, list) and v]
    return []


def infer_binding(arg_name: str, values: list, traces: list,
                  step_idx: int) -> tuple:
    """Infer how argument `arg_name` of step `step_idx` is derived, from
    its values across `traces` (one value per trace, same position)."""
    # 1. constant across traces
    if all(v == values[0] for v in values):
        return ("const", values[0])
    # 2. equals a task parameter in every trace
    for pname in traces[0].params:
        if all(v == t.params.get(pname) for v, t in zip(values, traces)):
            return ("param", pname)
    # 3. time arithmetic on a task parameter (HH:MM +/- delta minutes)
    if all(_is_time(v) for v in values):
        for pname, pval in traces[0].params.items():
            if not _is_time(pval):
                continue
            deltas = {time_to_min(v) - time_to_min(t.params[pname])
                      for v, t in zip(values, traces)}
            if len(deltas) == 1:
                return ("param_time_add", pname, deltas.pop())
        # delta itself a task parameter (e.g. start + delta_min)
        for pname, pval in traces[0].params.items():
            if not _is_time(pval):
                continue
            for dname, dval in traces[0].params.items():
                if not isinstance(dval, int):
                    continue
                if all(time_to_min(v) ==
                       time_to_min(t.params[pname]) + t.params[dname]
                       for v, t in zip(values, traces)):
                    return ("param_time_add_param", pname, dname)
    # 4. field of a prior step's result (same field path in every trace)
    for j in range(step_idx):
        r0 = traces[0].steps[j].result
        paths = []

        def _walk(obj, path):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    _walk(v, path + [k])
            elif isinstance(obj, list) and obj:
                _walk(obj[0], path + [0])
            else:
                paths.append(path)

        _walk(r0, [])
        for path in paths:
            if all(_get_path(t.steps[j].result, path) == v
                   for v, t in zip(values, traces)):
                return ("result_field", j, path)
    # 5. first element of a prior list result
    for j in range(step_idx):
        r = traces[0].steps[j].result
        if isinstance(r, list) and r:
            if all(t.steps[j].result and t.steps[j].result[0] == v
                   for v, t in zip(values, traces)):
                return ("first_of", j)
    # 6. bounded choice among candidates a prior step listed, varying
    #    across traces under identical inputs -> DECIDE
    for j in range(step_idx):
        for t_idx, t in enumerate(traces):
            cands = []
            for lst in _result_lists(t.steps[j]):
                cands.extend(lst)
            if values[t_idx] not in cands:
                break
        else:
            # every trace's value is one of its own prior step's candidates
            return ("decide", j, None)
    # 7. free text with no deterministic derivation -> GENERATE.
    #    Only multi-word strings count as open-ended text: a bare time,
    #    id or number the compiler cannot derive is unclassifiable, not
    #    something a GENERATE call should be trusted to produce.
    if all(isinstance(v, str) and " " in v for v in values):
        return ("generate", None)
    # 8. unclassifiable
    return ("unknown", None)


# ---------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------

@dataclass
class Node:
    kind: str  # EXECUTE | DECIDE | GENERATE
    tool: str
    bindings: dict  # arg name -> binding tuple
    decide_from: object = None  # (step_index, ) for DECIDE nodes

    def to_dict(self) -> dict:
        return {"kind": self.kind, "tool": self.tool,
                "bindings": {k: list(v) for k, v in self.bindings.items()}}


@dataclass
class Workflow:
    family: str
    nodes: list  # list[Node]
    source_traces: int = 0

    def to_dict(self) -> dict:
        return {"family": self.family, "source_traces": self.source_traces,
                "nodes": [n.to_dict() for n in self.nodes]}

    def model_calls_per_run(self) -> int:
        """Model calls the engine makes per run: 1 per DECIDE/GENERATE."""
        return sum(1 for n in self.nodes if n.kind in ("DECIDE", "GENERATE"))


def compile_traces(traces: list) -> Workflow:
    """Compile successful traces of one family into a typed workflow.

    Raises ValueError with a reason when compilation is not possible
    (no traces, failed trace, mismatched skeletons, unclassifiable arg).
    """
    if not traces:
        raise ValueError("no traces to compile")
    if any(not t.success for t in traces):
        raise ValueError("a trace failed — compile from successful traces only")
    skel = traces[0].skeleton()
    if any(t.skeleton() != skel for t in traces):
        raise ValueError(
            f"mismatched skeletons: {[t.skeleton() for t in traces]}")
    family = traces[0].family
    if any(t.family != family for t in traces):
        raise ValueError("traces span multiple families")
    nodes = []
    for i, tool in enumerate(skel):
        bindings = {}
        arg_names = list(traces[0].steps[i].args.keys())
        kind = "EXECUTE"
        for name in arg_names:
            values = [t.steps[i].args[name] for t in traces]
            b = infer_binding(name, values, traces, i)
            if b[0] == "unknown":
                raise ValueError(
                    f"step {i} ({tool}) arg {name!r}: no derivation found "
                    f"across values {values}")
            bindings[name] = b
            if b[0] == "decide":
                kind = "DECIDE"
            elif b[0] == "generate":
                kind = "GENERATE"
        nodes.append(Node(kind=kind, tool=tool, bindings=bindings))
    return Workflow(family=family, nodes=nodes, source_traces=len(traces))


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

def resolve_binding(binding: tuple, params: dict, prior_results: list) -> object:
    """Resolve one binding against task params and prior step results."""
    kind = binding[0]
    if kind == "const":
        return copy.deepcopy(binding[1])
    if kind == "param":
        return copy.deepcopy(params[binding[1]])
    if kind == "param_time_add":
        return add_minutes(params[binding[1]], binding[2])
    if kind == "param_time_add_param":
        return add_minutes(params[binding[1]], params[binding[2]])
    if kind == "result_field":
        return copy.deepcopy(_get_path(prior_results[binding[1]], binding[2]))
    if kind == "first_of":
        r = prior_results[binding[1]]
        return copy.deepcopy(r[0])
    raise ValueError(f"binding {binding} is not directly resolvable "
                     "(DECIDE/GENERATE need a model call)")


class Engine:
    """Runs a compiled Workflow on one task instance.

    `decide_fn(candidates, context)` -> chosen value (one bounded model
    call); `generate_fn(prompt)` -> text (one bounded model call).
    Both are injected so the CPU test can use deterministic stubs.
    `task_text` is the instance's task description in plain language; it
    is included in GENERATE prompts so the model knows the message's
    intent (a GENERATE node without the task context produced
    "delayed by N minutes" phrasings that fail a lateness check — see
    the 2026-11-30 session README). Without it, the prompt falls back
    to family + parameters only.
    """

    def __init__(self, workflow: Workflow, world: World,
                 decide_fn=None, generate_fn=None, task_text=None):
        self.workflow = workflow
        self.world = world
        self.decide_fn = decide_fn or (lambda c, ctx: c[0])
        self.generate_fn = generate_fn or (lambda p: "")
        self.task_text = task_text
        self.model_calls = 0
        self.log = []

    def run(self, params: dict) -> dict:
        prior_results = []
        for idx, node in enumerate(self.workflow.nodes):
            args = {}
            try:
                for name, b in node.bindings.items():
                    if b[0] == "decide":
                        src = prior_results[b[1]]
                        if isinstance(src, list):
                            cands = src
                        else:
                            lists = [v for v in src.values()
                                     if isinstance(v, list) and v]
                            if not lists:
                                raise ValueError(
                                    f"DECIDE step {idx}: no candidate list "
                                    f"in prior result {src!r}")
                            cands = lists[0]
                        ctx = {"family": self.workflow.family, "step": idx,
                               "tool": node.tool, "arg": name,
                               "params": params}
                        self.model_calls += 1
                        args[name] = self.decide_fn(list(cands), ctx)
                    elif b[0] == "generate":
                        if self.task_text:
                            prompt = (f"{self.task_text}\nWrite the {name} "
                                      f"for a {node.tool} call.")
                        else:
                            prompt = (f"Task {self.workflow.family} with "
                                      f"parameters {params}: produce the "
                                      f"{name} for a {node.tool} call.")
                        self.model_calls += 1
                        args[name] = self.generate_fn(prompt)
                    else:
                        args[name] = resolve_binding(b, params, prior_results)
                result = self.world.call(node.tool, args)
            except Exception as e:  # noqa: BLE001 - engine must not crash
                result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                prior_results.append(result)
                self.log.append({"tool": node.tool,
                                 "args": copy.deepcopy(args),
                                 "result": copy.deepcopy(result)})
                return {"ok": False, "model_calls": self.model_calls,
                        "steps": self.log}
            prior_results.append(result)
            self.log.append({"tool": node.tool, "args": copy.deepcopy(args),
                             "result": copy.deepcopy(result)})
        return {"ok": all(
            (isinstance(r, dict) and r.get("ok", True) is not False)
            if not isinstance(r, list) else True
            for r in prior_results),
            "model_calls": self.model_calls, "steps": self.log}


# ---------------------------------------------------------------------------
# Cost accounting (paper-style: model calls and tokens per run)
# ---------------------------------------------------------------------------

def summarize_runs(runs: list) -> dict:
    """Aggregate per-run records {success, model_calls, tokens, seconds}."""
    n = len(runs)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "success_rate": sum(1 for r in runs if r["success"]) / n,
        "mean_model_calls": sum(r["model_calls"] for r in runs) / n,
        "mean_tokens": sum(r.get("tokens", 0) for r in runs) / n,
        "mean_seconds": sum(r.get("seconds", 0) for r in runs) / n,
    }
