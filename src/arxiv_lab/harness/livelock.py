"""Self-induced livelock in LLM agent harnesses (arXiv:2612.29384).

Claim implemented: context compaction can discard a file the model
needs; re-reading it triggers another compaction discarding a
different file, trapping even a scripted agent that reads missing
files and acts as soon as they are all present. Whether the script
finishes is predictable from harness parameters: it finishes iff the
simultaneously-needed working set fits in the space left after the
fixed prompt and the compaction summary (whose completed-steps list
grows per finished step). A novelty monitor -- stop after W turns
with no unseen (tool, args) combination and no novel write -- stops
the loops without stopping progressing runs.

Model: budget C; fixed prompt S; summary = summary0 + a*steps_done;
a task is m steps, each needing the same k files (sizes f_i) present
simultaneously, then a write. Scripted agent reads the first missing
file each turn. After a read, if context > C, compaction drops the
oldest file contents until it fits (the just-read file is newest).
Token cost per turn = current context size (forwarded input tokens).
"""
from collections import deque


def predict_finish(budget, fixed, summary0, per_step, file_sizes, steps):
    """Analytic prediction: every step's working set fits alongside
    fixed prompt + summary at that step. Returns (finish, first_bad_step)."""
    need = sum(file_sizes)
    for j in range(steps):
        if fixed + summary0 + per_step * j + need > budget:
            return False, j
    return True, None


class NoveltyMonitor:
    """Stop after `window` consecutive turns with no novel
    (tool, args) combination (reads of already-seen files and
    repeated writes are not novel; a write for a new step is)."""

    def __init__(self, window):
        self.window = window
        self.seen = set()
        self.stale = 0

    def observe(self, tool, args):
        key = (tool, args)
        if key in self.seen:
            self.stale += 1
        else:
            self.seen.add(key)
            self.stale = 0
        return self.stale >= self.window  # True => stop


def simulate(budget, fixed, summary0, per_step, file_sizes, steps,
             max_turns=400, monitor_window=None):
    """Run the scripted agent. Returns dict with outcome in
    {finished, livelock, monitor_stopped}, turns, tokens forwarded,
    compactions, steps_done."""
    k = len(file_sizes)
    present = deque()          # file indices, oldest first
    present_set = set()
    steps_done = 0
    tokens = 0
    compactions = 0
    monitor = NoveltyMonitor(monitor_window) if monitor_window else None

    def context_size():
        return (fixed + summary0 + per_step * steps_done
                + sum(file_sizes[i] for i in present))

    for turn in range(1, max_turns + 1):
        if len(present_set) == k:
            # act: write for this step, files consumed, summary grows
            tokens += context_size()
            steps_done += 1
            present.clear(); present_set.clear()
            if steps_done == steps:
                return dict(outcome="finished", turns=turn, tokens=tokens,
                            compactions=compactions, steps_done=steps_done)
            if monitor and monitor.observe("write", steps_done):
                return dict(outcome="monitor_stopped", turns=turn,
                            tokens=tokens, compactions=compactions,
                            steps_done=steps_done)
            continue
        missing = next(i for i in range(k) if i not in present_set)
        present.append(missing); present_set.add(missing)
        # compaction: drop oldest file contents until within budget
        while context_size() > budget and present:
            old = present.popleft(); present_set.discard(old)
            compactions += 1
        tokens += context_size()
        if monitor and monitor.observe("read", missing):
            return dict(outcome="monitor_stopped", turns=turn, tokens=tokens,
                        compactions=compactions, steps_done=steps_done)
    return dict(outcome="livelock", turns=max_turns, tokens=tokens,
                compactions=compactions, steps_done=steps_done)
