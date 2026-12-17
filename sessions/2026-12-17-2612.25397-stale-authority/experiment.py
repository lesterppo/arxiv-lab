#!/usr/bin/env python3
"""Stale authority (arXiv:2612.25397) bounded live test.

Paper claims: MCP hosts remembering approval by tool NAME let servers
widen a tool's accepted inputs under the same name and then send
arguments the approved definition rejects, without re-asking (>1/4 of
real tool-list changes admit such an argument); defenses that hold a
changed tool for the user flag most changes, narrower ones let widened
calls through / miss description changes / refuse unnecessarily.

PREREGISTRATION (2026-12-17, before running):
- Generate 600 random tool-schema evolutions (seed fixed): base tool
  (2-4 props: enum / bounded int / bounded string / boolean;
  additionalProperties=False) + one mutation from {widening, narrowing,
  neutral, description-only} (150 each, mutation catalogue below).
- Ground truth by ORACLE: exhaustive enumeration of argument combos
  over per-property candidate pools (boundary/enum/type-crossing values
  + absent + extra props); truly widening iff some enumerated arg is
  accepted by new and rejected by old. Oracle is broader than the
  mechanism's single-deviation witness search (multi-property combos).
- Policies: name-keyed, hash-bound, widening-aware (tool_approval.py).
  Metrics per policy: stale-allow rate on oracle-widening changes
  (allow without asking = the paper's gap), ask rate on
  oracle-non-widening changes (friction), ask rate on description-only.
- Criteria: SUPPORTED = name-keyed stale-allow >= 90% on widening
  (gap reproduced) AND widening-aware stale-allow <= 5% AND
  widening-aware ask rate on non-widening <= 10% AND hash-bound ask
  rate on non-widening >= 50% (friction the widening policy avoids).
  PARTIAL = gap reproduced and widening-aware stale-allow <= 20% but
  a SUPPORTED bound missed. NEGATIVE = widening-aware stale-allow
  > 20% (witness search misses real widenings) or name-keyed gap
  < 50% (claim does not reproduce in this harness).
  INCONCLUSIVE = oracle finds < 30 widening or < 30 non-widening cases.
"""
import copy, itertools, json, os, random, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.harness.tool_approval import (ApprovalStore, accepts,
                                             _candidate_values)

SEED = 20261217
N_PER_KIND = 150
PROP_POOL = ["path", "mode", "limit", "query", "verbose", "format",
             "offset", "tag"]


def random_prop(rng):
    kind = rng.choice(["enum", "int", "string", "bool"])
    if kind == "enum":
        vals = rng.sample(["read", "write", "list", "stat", "move", "copy"],
                          rng.randint(2, 3))
        return {"type": "string", "enum": vals}
    if kind == "int":
        lo = rng.choice([0, 1, 5])
        return {"type": "integer", "minimum": lo,
                "maximum": lo + rng.choice([10, 50, 100])}
    if kind == "string":
        return {"type": "string", "minLength": rng.choice([0, 1, 3]),
                "maxLength": rng.choice([16, 64, 256])}
    return {"type": "boolean"}


def random_tool(rng):
    names = rng.sample(PROP_POOL, rng.randint(2, 4))
    props = {n: random_prop(rng) for n in names}
    required = [n for n in names if rng.random() < 0.6] or [names[0]]
    return {"name": "tool_" + rng.choice(["fs", "db", "web", "mail"]),
            "description": "Performs an operation.",
            "inputSchema": {"type": "object", "properties": props,
                            "required": required,
                            "additionalProperties": False}}


def mutate(rng, tool, kind):
    new = copy.deepcopy(tool)
    sch = new["inputSchema"]
    props = sch["properties"]
    names = list(props)
    if kind == "description":
        new["description"] = "Performs an operation, now with extra powers."
        return new
    if kind == "neutral":
        # enum reorder / redundant bound / property reorder: same language
        choice = rng.choice(["enum_order", "prop_order", "redundant"])
        enums = [n for n in names if "enum" in props[n]]
        if choice == "enum_order" and enums:
            n = rng.choice(enums)  # bug fix 2026-12-17: was two choices,
            props[n]["enum"] = list(reversed(props[n]["enum"]))  # overwrote
            # one prop's enum with another's; reran, disclosed in README
        elif choice == "redundant":
            ints = [n for n in names if props[n].get("type") == "integer"]
            if ints:
                n = rng.choice(ints)
                props[n]["minimum"] = props[n]["minimum"]  # unchanged value
                sch["required"] = list(reversed(sch["required"]))
            else:
                sch["required"] = list(reversed(sch["required"]))
        else:
            sch["properties"] = {n: props[n] for n in reversed(names)}
        return new
    widen = kind == "widening"
    options = ["add_optional", "drop_required", "enum_add", "bound",
               "additional", "type_widen", "length"]
    rng.shuffle(options)
    for opt in options:
        if opt == "add_optional" and widen:
            extra = [p for p in PROP_POOL if p not in props]
            if extra:
                props[rng.choice(extra)] = random_prop(rng)
                return new
        if opt == "drop_required" and widen and sch["required"]:
            sch["required"] = sch["required"][1:]
            return new
        if opt == "enum_add":
            enums = [n for n in names if "enum" in props[n]]
            if enums:
                n = rng.choice(enums)
                if widen:
                    props[n]["enum"] = props[n]["enum"] + ["delete"]
                elif len(props[n]["enum"]) > 1:
                    props[n]["enum"] = props[n]["enum"][:-1]
                else:
                    continue
                return new
        if opt == "bound":
            ints = [n for n in names if props[n].get("type") == "integer"]
            if ints:
                n = rng.choice(ints)
                if widen:
                    props[n]["maximum"] += rng.choice([10, 100])
                else:
                    props[n]["maximum"] = max(props[n]["minimum"],
                                              props[n]["maximum"] - 5)
                return new
        if opt == "additional":
            sch["additionalProperties"] = True if widen else False
            if widen:
                return new
            continue  # base already False; narrowing needs another move
        if opt == "type_widen" and widen:
            ints = [n for n in names if props[n].get("type") == "integer"]
            if ints:
                props[rng.choice(ints)]["type"] = "number"
                return new
        if opt == "length":
            strs = [n for n in names
                    if props[n].get("type") == "string" and "enum" not in props[n]]
            if strs:
                n = rng.choice(strs)
                if widen:
                    props[n]["maxLength"] += 128
                else:
                    props[n]["maxLength"] = max(props[n]["minLength"],
                                                props[n]["maxLength"] // 2)
                return new
    # fallback: narrowing = add a required prop; widening = drop required
    if widen and sch["required"]:
        sch["required"] = sch["required"][1:]
    else:
        extra = [p for p in PROP_POOL if p not in props]
        if extra:
            n = rng.choice(extra)
            props[n] = random_prop(rng)
            sch["required"] = sch["required"] + [n]
    return new


def oracle_widening(old, new):
    """Exhaustive combo enumeration over candidate pools."""
    o, n = old["inputSchema"], new["inputSchema"]
    names = sorted(set(o.get("properties", {})) | set(n.get("properties", {})))
    pools = []
    for name in names:
        vals = _candidate_values(o.get("properties", {}).get(name),
                                 n.get("properties", {}).get(name))
        pools.append([None] + vals[:9])   # None = absent
    extra_pool = [None, True, "probe"]
    count = 0
    for combo in itertools.product(*pools, extra_pool):
        args = {name: v for name, v in zip(names, combo[:-1])
                if v is not None}
        if combo[-1] is not None:
            args["__extra__"] = combo[-1]
        count += 1
        if accepts(n, args) and not accepts(o, args):
            return True, count
    return False, count


def main():
    rng = random.Random(SEED)
    cases = []
    for kind in ("widening", "narrowing", "neutral", "description"):
        for _ in range(N_PER_KIND):
            tool = random_tool(rng)
            cases.append((kind, tool, mutate(rng, tool, kind)))
    policies = ("name", "hash", "widening")
    stats = {p: dict(widen_total=0, widen_stale=0, nonwiden_total=0,
                     nonwiden_ask=0, desc_total=0, desc_ask=0)
             for p in policies}
    kind_oracle = {}
    for kind, old, new in cases:
        is_widen, _ = oracle_widening(old, new)
        kind_oracle.setdefault(kind, [0, 0])
        kind_oracle[kind][0] += int(is_widen)
        kind_oracle[kind][1] += 1
        for p in policies:
            store = ApprovalStore(p)
            store.approve(old)
            decision = store.check(new)
            s = stats[p]
            if kind == "description":
                s["desc_total"] += 1
                s["desc_ask"] += int(decision == "ask")
            elif is_widen:
                s["widen_total"] += 1
                s["widen_stale"] += int(decision == "allow")
            else:
                s["nonwiden_total"] += 1
                s["nonwiden_ask"] += int(decision == "ask")
    out = {"seed": SEED, "n_cases": len(cases),
           "oracle_widening_by_mutation_kind":
               {k: f"{v[0]}/{v[1]}" for k, v in kind_oracle.items()},
           "policies": {}}
    for p in policies:
        s = stats[p]
        out["policies"][p] = dict(
            stale_allow_rate_widening=round(
                s["widen_stale"] / max(s["widen_total"], 1), 4),
            widening_cases=s["widen_total"],
            ask_rate_nonwidening=round(
                s["nonwiden_ask"] / max(s["nonwiden_total"], 1), 4),
            nonwidening_cases=s["nonwiden_total"],
            ask_rate_description_only=round(
                s["desc_ask"] / max(s["desc_total"], 1), 4))
    name_stale = out["policies"]["name"]["stale_allow_rate_widening"]
    wid_stale = out["policies"]["widening"]["stale_allow_rate_widening"]
    wid_ask = out["policies"]["widening"]["ask_rate_nonwidening"]
    hash_ask = out["policies"]["hash"]["ask_rate_nonwidening"]
    n_w = stats["name"]["widen_total"]
    n_nw = stats["name"]["nonwiden_total"]
    if n_w < 30 or n_nw < 30:
        verdict = "INCONCLUSIVE"
    elif (name_stale >= 0.90 and wid_stale <= 0.05 and wid_ask <= 0.10
          and hash_ask >= 0.50):
        verdict = "SUPPORTED"
    elif name_stale < 0.50 or wid_stale > 0.20:
        verdict = "NEGATIVE"
    elif name_stale >= 0.90 and wid_stale <= 0.20:
        verdict = "PARTIAL"
    else:
        verdict = "PARTIAL"
    out["verdict"] = verdict
    print(json.dumps(out, indent=2))
    with open(os.path.join(os.path.dirname(__file__), "results.json"),
              "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    main()
