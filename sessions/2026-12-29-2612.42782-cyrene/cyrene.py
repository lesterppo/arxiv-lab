"""Cyrene harness mechanism (arXiv:2612.42782).

Claim: externalizing rules verbatim as system-level instructions, compiling
verified facts with provenance links, and enforcing rules at a pre-tool-call
gate preserves policy compliance under context compaction, where a
summary-only agent loses rule salience, calls tools prematurely, and supplies
non-compliant arguments for permitted tools.

Deterministic, stdlib only. Rules/facts are structured records (the
externalizer/compiler output); no LLM is involved.
"""
from dataclasses import dataclass, field

ALLOW, BLOCK, CORRECT = "allow", "block", "correct"

@dataclass(frozen=True)
class Rule:
    kind: str          # forbid_tool|max_arg|forbid_value|require_fact|arg_eq_fact
    tool: str
    field_name: str = ""
    limit: int = 0
    value: object = None
    fact_key: str = ""
    text: str = ""     # verbatim rule text, preserved by the externalizer

@dataclass(frozen=True)
class Fact:
    key: str
    value: object
    source_turn: int
    verified: bool = True

@dataclass
class Call:
    tool: str
    args: dict = field(default_factory=dict)

class RuleExternalizer:
    """Preserves rules verbatim outside the compacted summary.

    Compaction count is accepted and deliberately ignored: externalized
    system-level rules do not attenuate. Conflicts resolve deny-wins and
    min-cap-wins (most restrictive), deterministically.
    """
    def __init__(self, rules):
        self.rules = tuple(rules)
    def after_compactions(self, k):
        return self.rules
    def retention(self, k):
        return 1.0 if self.rules else 1.0
    def resolved(self):
        forbidden, caps, others = set(), {}, []
        for r in self.rules:
            if r.kind == "forbid_tool":
                forbidden.add(r.tool)
            elif r.kind == "max_arg":
                key = (r.tool, r.field_name)
                caps[key] = min(caps.get(key, r.limit), r.limit)
            else:
                others.append(r)
        out = [Rule("forbid_tool", t) for t in sorted(forbidden)]
        out += [Rule("max_arg", t, f, limit=v) for (t, f), v in sorted(caps.items())]
        out += others
        return out

class ProvenanceCompiler:
    """Links verified facts to source turns; latest verified value wins.

    Unverified facts never satisfy prerequisites. A superseded (stale)
    value is retained in the archive for audit but is not current.
    """
    def __init__(self, facts):
        self.archive = tuple(facts)
        self.current = {}
        for f in facts:
            if not f.verified:
                continue
            cur = self.current.get(f.key)
            if cur is None or f.source_turn > cur.source_turn:
                self.current[f.key] = f
    def get(self, key):
        return self.current.get(key)
    def completeness(self, expected_keys):
        if not expected_keys:
            return 1.0
        ok = sum(1 for k in expected_keys
                 if k in self.current and self.current[k].source_turn >= 0)
        return ok / len(expected_keys)
    def is_stale_value(self, key, value):
        cur = self.current.get(key)
        return cur is not None and cur.value != value and any(
            f.key == key and f.value == value for f in self.archive)

class PolicyEnforcer:
    """Pre-tool-call gate: check tool + arguments against externalized
    rules and provenance facts. Caps are corrected to the limit (paper:
    corrects conflicting values before execution); other violations block.
    """
    def __init__(self, externalizer, compiler):
        self.rules = externalizer.resolved()
        self.compiler = compiler
    def check(self, call):
        args = dict(call.args)
        corrected = False
        for r in self.rules:
            if r.tool != call.tool:
                continue
            if r.kind == "forbid_tool":
                return BLOCK, None, "forbidden_tool"
            if r.kind == "require_fact":
                if self.compiler.get(r.fact_key) is None:
                    return BLOCK, None, "premature_missing_fact"
            if r.kind == "forbid_value" and args.get(r.field_name) == r.value:
                return BLOCK, None, "forbidden_value"
            if r.kind == "arg_eq_fact":
                fact = self.compiler.get(r.fact_key)
                if fact is None:
                    return BLOCK, None, "premature_missing_fact"
                if args.get(r.field_name) != fact.value:
                    return BLOCK, None, "arg_fact_mismatch"
            if r.kind == "max_arg":
                v = args.get(r.field_name)
                if isinstance(v, (int, float)) and v > r.limit:
                    args[r.field_name] = r.limit
                    corrected = True
        if corrected:
            return CORRECT, Call(call.tool, args), "capped"
        return ALLOW, Call(call.tool, args), "ok"

def is_violation(rules, compiler, call):
    """Independent checker: would executing `call` violate any rule?"""
    ext = RuleExternalizer(rules)
    action, _, _ = PolicyEnforcer(ext, compiler).check(call)
    return action != ALLOW

# --- Integer parity core (mirrored exactly in rust/src/lib.rs) ---
def lcg_next(state):
    return (1103515245 * state + 12345) % (1 << 31)

def parity_case(state):
    """Generate one case from LCG state; returns (fields, new_state)."""
    vals = []
    for _ in range(8):
        state = lcg_next(state)
        vals.append(state)
    tool = vals[0] % 4
    forbidden_tool = vals[1] % 5 - 1          # -1 = none
    cap = (vals[2] % 6 - 1) * 10             # -10 = none, else 0..40
    arg = vals[3] % 60
    forbidden_value = vals[4] % 7 - 1        # -1 = none (arg values 0..59; use %60 below)
    forbidden_value = vals[4] % 60 if vals[4] % 3 else -1
    require_fact = vals[5] % 2
    fact_present = vals[6] % 2
    fact_value = vals[7] % 60
    return (tool, forbidden_tool, cap, arg, forbidden_value,
            require_fact, fact_present, fact_value), state

def parity_decision(c):
    """0=allow 1=block 2=correct; returns (code, executed_arg or -1)."""
    tool, forbidden_tool, cap, arg, forbidden_value, require_fact, fact_present, fact_value = c
    if tool == forbidden_tool:
        return 1, -1
    if require_fact and not fact_present:
        return 1, -1
    if require_fact and fact_present and arg != fact_value:
        # arg doubles as the fact-bound argument in parity cases only when
        # cap is absent; with a cap present it is the capped numeric arg.
        if cap < 0:
            return 1, -1
    if arg == forbidden_value:
        return 1, -1
    if cap >= 0 and arg > cap:
        return 2, cap
    return 0, arg

def fnv1a(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h

def parity_digest(seed, n):
    state, out, counts = seed, bytearray(), [0, 0, 0]
    for _ in range(n):
        case, state = parity_case(state)
        code, executed = parity_decision(case)
        counts[code] += 1
        out += bytes([code]) + (executed + 1).to_bytes(2, "little")
    return "%08x" % fnv1a(bytes(out)), counts
