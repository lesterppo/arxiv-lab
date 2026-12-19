#!/usr/bin/env python3
"""CPU test: livelock prediction + novelty monitor (arXiv:2612.29384)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.harness.livelock import NoveltyMonitor, predict_finish, simulate

# fits exactly -> finishes; one token over -> livelock
c = dict(budget=10000, fixed=2000, summary0=500, per_step=0,
         file_sizes=[2500, 2500, 2500], steps=3)
assert predict_finish(**c) == (True, None)
assert simulate(**c)["outcome"] == "finished"
c2 = dict(c, file_sizes=[2500, 2500, 2501])
assert predict_finish(**c2)[0] is False
assert simulate(**c2, max_turns=50)["outcome"] == "livelock"

# summary growth: early steps fit, later step livelocks at predicted index
c3 = dict(budget=10000, fixed=2000, summary0=500, per_step=400,
          file_sizes=[2000, 2000, 2000], steps=10)
pred, bad = predict_finish(**c3)
assert not pred and bad == 4, (pred, bad)  # 8500+400j<=10000 -> j<=3
sim = simulate(**c3, max_turns=200)
assert sim["outcome"] == "livelock" and sim["steps_done"] == 4, sim

# monitor stops livelock, spares control
g = simulate(**c2, monitor_window=8)
assert g["outcome"] == "monitor_stopped" and g["turns"] < 50, g
assert simulate(**c, monitor_window=8)["outcome"] == "finished"

# monitor unit: novel resets stale counter
m = NoveltyMonitor(3)
assert not m.observe("read", 1)
assert not m.observe("read", 1)
assert not m.observe("write", 1)
assert not m.observe("read", 1)
assert not m.observe("read", 1)
assert m.observe("read", 1)

print("test_harness_livelock_cpu OK")
