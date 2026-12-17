#!/usr/bin/env python3
"""Generate Python-vs-Rust parity cases (decisions + witness existence).

Line format: old_tool \\t new_tool \\t name,hash,widening,witness
Tool encoding: name|description|additional(0/1)|required_csv|prop;prop
Prop encoding: name:type:enum_csv:min:max:minlen:maxlen  ('-' = absent)
"""
import os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from arxiv_lab.harness.tool_approval import (ApprovalStore,
                                             find_widening_witness)
from experiment import random_tool, mutate


def enc_tool(t):
    sch = t["inputSchema"]
    props = []
    for name in sorted(sch["properties"]):
        s = sch["properties"][name]
        props.append(":".join([
            name, s.get("type", "-"),
            "/".join(s["enum"]) if "enum" in s else "-",
            str(s["minimum"]) if "minimum" in s else "-",
            str(s["maximum"]) if "maximum" in s else "-",
            str(s["minLength"]) if "minLength" in s else "-",
            str(s["maxLength"]) if "maxLength" in s else "-"]))
    return "|".join([t["name"], t["description"],
                     "1" if sch.get("additionalProperties", True) else "0",
                     ",".join(sch.get("required", [])),
                     ";".join(props)])


def main(n=400):
    rng = random.Random(777001)
    kinds = ["widening", "narrowing", "neutral", "description"]
    lines = []
    for i in range(n):
        old = random_tool(rng)
        new = mutate(rng, old, kinds[i % 4])
        decisions = []
        for policy in ("name", "hash", "widening"):
            store = ApprovalStore(policy)
            store.approve(old)
            decisions.append(store.check(new))
        witness = find_widening_witness(old["inputSchema"],
                                        new["inputSchema"]) is not None
        lines.append("\t".join([enc_tool(old), enc_tool(new),
                                ",".join(decisions + [str(int(witness))])]))
    out = os.path.join(os.path.dirname(__file__), "rust", "parity_cases.txt")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} parity cases to {out}")


if __name__ == "__main__":
    main()
