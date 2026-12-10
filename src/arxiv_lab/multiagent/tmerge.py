"""TMerge: serializable execution for concurrent AI agents at parallel speed.

Reproduction of the core mechanism of arXiv:2612.14219 ("TMerge:
Serializable Execution for Concurrent AI Agents at Parallel Speed").

Claim implemented
-----------------
Concurrent agents each work on a fork of the shared workspace.  Merging by
blindly applying the fork writes (last-writer-wins) is fast but not
serializable: writes computed from stale reads survive.  TMerge instead
*replays* each agent, in serial order, on the latest committed workspace:
the cheap tool calls are re-executed, and each recorded (expensive) model
reply is reused iff the rebuilt model input is unchanged (input-hash
equality); where the input changed, the model is called again on the
rebuilt input.  The merged result equals serial execution, while the
merge phase pays model cost only for steps whose inputs actually moved.

Model of an agent task
----------------------
A workspace is a fixed-size vector of integer cells (files/keys).  An
agent task is a fixed sequence of steps; each step has an instruction
(salt), a read set, and a write key.  A step is:

1. model call (expensive): a deterministic function of its input context
   = (agent, step index, instruction, write key, read keys, the current
   values of the read keys, previous model reply).  The reply is the
   value the tool call will write.
2. tool call (cheap): write the reply value into the write key.

Including the previous reply in the input models the usual agent loop
(the next prompt contains the previous turn), so one changed reply can
cascade into later steps of the same agent.

Costs are simulated: MODEL_COST >> TOOL_COST.  Wall-clock accounting:
serial execution pays model+tool for every step sequentially; concurrent
execution pays the longest agent's steps (agents in parallel); a merge
phase then pays one cheap tool re-execution per step plus MODEL_COST for
each model re-call (TMerge) or nothing extra (naive merge).

Honest scope: exact serializability here rests on two assumptions the
paper also needs -- the model is a deterministic function of a *fully
captured* input, and tool calls are cheaply re-executable.  This module
tests the merge logic and its cost profile under those assumptions, not
whether real model inputs can be captured completely.

Stdlib only, deterministic.
"""
from dataclasses import dataclass, field

MODEL_COST = 100
TOOL_COST = 1
_MOD = 1_000_003


@dataclass(frozen=True)
class Step:
    read_keys: tuple
    write_key: int
    salt: int  # instruction identity


@dataclass(frozen=True)
class AgentTask:
    agent_id: int
    steps: tuple  # tuple[Step]


@dataclass
class RecordedStep:
    input_hash: int
    reply: int
    write_key: int


@dataclass
class Result:
    final: tuple
    model_calls: int = 0          # all model calls charged to this method
    merge_model_calls: int = 0    # model calls in the merge phase only
    reused: int = 0               # recorded replies reused in merge
    tool_calls: int = 0
    wall_cost: int = 0            # simulated wall-clock cost units
    traces: list = field(default_factory=list)


def input_hash(agent_id, step_idx, step, read_values, prev_reply):
    """FNV-1a 64-bit over the canonical model-input encoding.

    Identical encoding in the Rust port (parity-tested).
    """
    parts = [agent_id, step_idx, step.salt, step.write_key, prev_reply]
    parts.extend(step.read_keys)
    parts.append(-777)  # separator between keys and values
    parts.extend(read_values)
    h = 0xCBF29CE484222325
    for p in parts:
        for b in str(p).encode():
            h ^= b
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        h ^= 0x2C  # ',' separator between fields
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def model_reply(agent_id, step_idx, step, read_values, prev_reply):
    """Deterministic expensive model: reply value from input context."""
    total = (step.salt * 17 + agent_id * 131 + step_idx * 7
             + prev_reply * 5 + step.write_key * 3)
    for i, v in enumerate(read_values):
        total += (i + 3) * v
    return total % _MOD


def _run_task(task, workspace):
    """Run one agent on `workspace` (mutated). Returns (trace, calls)."""
    trace = []
    prev = -1
    for idx, step in enumerate(task.steps):
        read_values = tuple(workspace[k] for k in step.read_keys)
        h = input_hash(task.agent_id, idx, step, read_values, prev)
        reply = model_reply(task.agent_id, idx, step, read_values, prev)
        workspace[step.write_key] = reply  # cheap tool call
        trace.append(RecordedStep(h, reply, step.write_key))
        prev = reply
    return trace


def _total_steps(tasks):
    return sum(len(t.steps) for t in tasks)


def _concurrent_wall(tasks):
    return max((len(t.steps) for t in tasks), default=0) * (MODEL_COST + TOOL_COST)


def serial_execute(tasks, initial):
    """Oracle: agents run one after another on the shared workspace."""
    ws = list(initial)
    for task in tasks:
        _run_task(task, ws)
    n = _total_steps(tasks)
    return Result(final=tuple(ws), model_calls=n, tool_calls=n,
                  wall_cost=n * (MODEL_COST + TOOL_COST))


def concurrent_traces(tasks, initial):
    """Each agent runs on its own fork of `initial`; traces recorded."""
    traces = []
    for task in tasks:
        fork = list(initial)
        traces.append(_run_task(task, fork))
    return traces


def naive_merge(tasks, initial):
    """Concurrent forks, then apply recorded writes blindly (LWW)."""
    traces = concurrent_traces(tasks, initial)
    ws = list(initial)
    for trace in traces:
        for rec in trace:
            ws[rec.write_key] = rec.reply
    n = _total_steps(tasks)
    return Result(final=tuple(ws), model_calls=n, merge_model_calls=0,
                  reused=n, tool_calls=2 * n,
                  wall_cost=_concurrent_wall(tasks) + n * TOOL_COST,
                  traces=traces)


def tmerge(tasks, initial):
    """Concurrent forks, then validated replay in serial order.

    For each agent in order, each step's model input is rebuilt from the
    latest committed workspace (and the replay's previous reply).  The
    recorded reply is reused iff the rebuilt input hash equals the
    recorded one; otherwise the model is re-called on the rebuilt input.
    The tool call (write) is re-executed either way.
    """
    traces = concurrent_traces(tasks, initial)
    ws = list(initial)
    recalls = 0
    reused = 0
    for task, trace in zip(tasks, traces):
        prev = -1
        for idx, (step, rec) in enumerate(zip(task.steps, trace)):
            read_values = tuple(ws[k] for k in step.read_keys)
            h = input_hash(task.agent_id, idx, step, read_values, prev)
            if h == rec.input_hash:
                reply = rec.reply
                reused += 1
            else:
                reply = model_reply(task.agent_id, idx, step,
                                    read_values, prev)
                recalls += 1
            ws[step.write_key] = reply  # re-executed cheap tool call
            prev = reply
    n = _total_steps(tasks)
    return Result(
        final=tuple(ws),
        model_calls=n + recalls,       # speculative concurrent + merge
        merge_model_calls=recalls,
        reused=reused,
        tool_calls=2 * n,
        wall_cost=(_concurrent_wall(tasks) + n * TOOL_COST
                   + recalls * MODEL_COST),
        traces=traces,
    )
