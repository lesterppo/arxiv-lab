#!/usr/bin/env python3
"""Generate Python-vs-Rust parity cases (rust/parity_cases.txt).

Line: ops expected_csv
  ops ';'-joined; op = W:key:val:scope:trust:source:writer_scope
                     | R:key:reader_scope | T:key:val | P:key
  source '-' means empty. Expected per op: write decision
  (accepted/quarantined/rejected), read value or '-', tamper 'ok',
  repair '1'/'0'. Expected computed with governed_memory.py.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "src"))
from arxiv_lab.agent.governed_memory import GovernedMemory  # noqa: E402

rng = random.Random(261220681)
lines = []
for _ in range(400):
    m = GovernedMemory()
    ops, expected = [], []
    for _ in range(rng.randint(1, 12)):
        kind = rng.choice("WWWWRRTP")
        key = "k%d" % rng.randrange(4)
        if kind == "W":
            val = "v%d" % rng.randrange(5)
            scope = rng.randrange(8)
            trust = rng.randrange(3)
            source = rng.choice(["owner", "tool", "web", "-"])
            writer = rng.randrange(8)
            ops.append("W:%s:%s:%d:%d:%s:%d" % (key, val, scope, trust,
                                               source, writer))
            expected.append(m.write(key, val, scope, trust,
                                    "" if source == "-" else source,
                                    writer))
        elif kind == "R":
            reader = rng.randrange(8)
            ops.append("R:%s:%d" % (key, reader))
            v = m.read(key, reader)
            expected.append("-" if v is None else v)
        elif kind == "T":
            val = "v%d" % rng.randrange(5)
            ops.append("T:%s:%s" % (key, val))
            m.tamper(key, val)
            expected.append("ok")
        else:
            ops.append("P:%s" % key)
            expected.append("1" if m.repair(key) else "0")
    lines.append(";".join(ops) + " " + ",".join(expected))

path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "rust", "parity_cases.txt")
with open(path, "w") as f:
    f.write("\n".join(lines) + "\n")
print("wrote", len(lines), "parity cases")
