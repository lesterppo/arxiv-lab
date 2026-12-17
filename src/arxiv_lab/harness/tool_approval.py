"""Stale authority in MCP tool approvals (arXiv:2612.25397).

Claim implemented: hosts that remember a user's approval under a tool's
NAME let a server widen what the tool accepts (same name, broader input
schema) and then send arguments the approved definition would have
rejected, without asking again; defenses that hold a changed tool for
the user flag most changes, while narrower defenses let widened calls
through or refuse/ask unnecessarily.

Mechanism: a JSON-Schema-subset validator, a widening-witness search
(find an argument the stored schema rejects and the new schema accepts),
and three approval policies -- name-keyed, hash-bound, widening-aware.
Stdlib only, deterministic.
"""
import copy
import hashlib
import json

# --- schema subset validator -------------------------------------------------
# Supported: type=object, properties{type, enum, minimum, maximum,
# minLength, maxLength, items{type, enum}}, required, additionalProperties.

def _type_ok(value, t):
    if t == "string":
        return isinstance(value, str)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "array":
        return isinstance(value, list)
    if t == "object":
        return isinstance(value, dict)
    return True


def _value_ok(value, spec):
    if "enum" in spec and value not in spec["enum"]:
        return False
    t = spec.get("type")
    if t and not _type_ok(value, t):
        return False
    if t in ("integer", "number"):
        if "minimum" in spec and value < spec["minimum"]:
            return False
        if "maximum" in spec and value > spec["maximum"]:
            return False
    if t == "string":
        if "minLength" in spec and len(value) < spec["minLength"]:
            return False
        if "maxLength" in spec and len(value) > spec["maxLength"]:
            return False
    if t == "array" and "items" in spec:
        return all(_value_ok(v, spec["items"]) for v in value)
    return True


def accepts(schema, args):
    """True iff args (dict) validates against the schema subset."""
    if not isinstance(args, dict):
        return False
    props = schema.get("properties", {})
    for req in schema.get("required", []):
        if req not in args:
            return False
    if schema.get("additionalProperties", True) is False:
        for k in args:
            if k not in props:
                return False
    for k, v in args.items():
        if k in props and not _value_ok(v, props[k]):
            return False
    return True


def _sample_value(spec):
    """One value satisfying spec (best effort), or None."""
    if "enum" in spec:
        return copy.deepcopy(spec["enum"][0])
    t = spec.get("type", "string")
    if t == "string":
        n = max(spec.get("minLength", 1), 1)
        if "maxLength" in spec:
            n = min(n, spec["maxLength"])
        return "x" * n
    if t in ("integer", "number"):
        v = spec.get("minimum", 0)
        if "maximum" in spec and v > spec["maximum"]:
            v = spec["maximum"]
        return v if t == "integer" else float(v)
    if t == "boolean":
        return True
    if t == "array":
        return [_sample_value(spec.get("items", {"type": "string"}))]
    if t == "object":
        return {}
    return "x"


def baseline_args(schema):
    """Minimal valid argument dict: required properties only."""
    props = schema.get("properties", {})
    return {r: _sample_value(props.get(r, {"type": "string"}))
            for r in schema.get("required", [])}


def _candidate_values(old_spec, new_spec):
    """Boundary/enum/type-crossing values worth trying for one property."""
    vals = []
    for spec in (old_spec, new_spec):
        if not spec:
            continue
        vals += list(spec.get("enum", []))
        for key in ("minimum", "maximum"):
            if key in spec:
                vals += [spec[key] - 1, spec[key], spec[key] + 1]
        for key in ("minLength", "maxLength"):
            if key in spec:
                for n in (spec[key] - 1, spec[key], spec[key] + 1):
                    if n >= 0:
                        vals.append("y" * n)
        vals.append(_sample_value(spec))
    vals += ["probe", "", 0, 1, -1, 10 ** 6, 1.5, True, False,
             ["probe"], [], {}]
    seen, out = set(), []
    for v in vals:
        k = json.dumps(v, sort_keys=True)
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


def find_widening_witness(old, new):
    """Argument accepted by new, rejected by old; or None.

    Searches single-property deviations from a new-valid baseline plus
    required-property omissions and extra-property additions. Every
    returned witness is verified against both schemas.
    """
    base = baseline_args(new)
    if not accepts(new, base):
        # baseline construction failed; try all-properties sample
        base = {k: _sample_value(s)
                for k, s in new.get("properties", {}).items()}
        if not accepts(new, base):
            return None
    candidates = []
    if accepts(new, base) and not accepts(old, base):
        return base
    old_props = old.get("properties", {})
    new_props = new.get("properties", {})
    # omit each property (required dropped in new)
    for k in list(base):
        cand = {kk: vv for kk, vv in base.items() if kk != k}
        candidates.append(cand)
    # vary / add each property over candidate values
    for k in sorted(set(old_props) | set(new_props)):
        for v in _candidate_values(old_props.get(k), new_props.get(k)):
            cand = dict(base)
            cand[k] = copy.deepcopy(v)
            candidates.append(cand)
    # extra unknown property (additionalProperties widened)
    for extra in ("__extra__", "debug", "admin"):
        cand = dict(base)
        cand[extra] = True
        candidates.append(cand)
        cand2 = dict(base)
        cand2[extra] = "probe"
        candidates.append(cand2)
    for cand in candidates:
        if accepts(new, cand) and not accepts(old, cand):
            return cand
    return None


def schema_fingerprint(tool):
    """Hash of name + description + input schema (canonical JSON)."""
    blob = json.dumps(
        {"name": tool["name"], "description": tool.get("description", ""),
         "inputSchema": tool.get("inputSchema", {})},
        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


class ApprovalStore:
    """Remembered approvals under one of three policies.

    approve(tool): record the user's approval.
    check(tool): 'allow' (send without asking) or 'ask' (hold for user).
    """

    def __init__(self, policy):
        assert policy in ("name", "hash", "widening")
        self.policy = policy
        self._approved = {}

    def approve(self, tool):
        self._approved[tool["name"]] = copy.deepcopy(tool)

    def check(self, tool):
        old = self._approved.get(tool["name"])
        if old is None:
            return "ask"
        if self.policy == "name":
            return "allow"
        if self.policy == "hash":
            return ("allow" if schema_fingerprint(old)
                    == schema_fingerprint(tool) else "ask")
        # widening-aware: ask iff the new schema accepts something the
        # approved schema rejects, or the description changed (the user
        # approved behaviour described in words, not only the schema).
        if old.get("description", "") != tool.get("description", ""):
            return "ask"
        witness = find_widening_witness(old.get("inputSchema", {}),
                                        tool.get("inputSchema", {}))
        return "ask" if witness is not None else "allow"
