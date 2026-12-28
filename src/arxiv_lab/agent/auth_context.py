"""Authorization-preserving context lifecycle (arXiv:2612.40743).

Claim: typed fragments retaining authority/role-ceiling/scope/purpose/
validity/obligations/lineage/revocation-epochs outside lossy text, with
proof-carrying meet-preserving transforms, a current-state gate sealing an
exhaustively covered request + claim-once outbox, and hash-bound response /
effect certificates, give non-amplification, obligation preservation,
scope-safe mobility, freshness and effect confinement.

Bounded reimplementation of the paper's formal core (Section 4). Hash
binding (sha256 over a canonical encoding) stands in for signatures; that
is a stated limit, not authentication. Stdlib only, deterministic.
"""
import hashlib

ROLE_DATA, ROLE_ASSISTANT, ROLE_USER, ROLE_DEVELOPER, ROLE_SYSTEM = range(5)
ROLE_NAMES = ("data", "assistant", "user", "developer", "system")


def canon(obj):
    if isinstance(obj, dict):
        return "{" + ",".join(f"{k}={canon(obj[k])}" for k in sorted(obj)) + "}"
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(canon(x) for x in obj) + "]"
    if isinstance(obj, (set, frozenset)):
        return "{" + ",".join(canon(x) for x in sorted(obj, key=repr)) + "}"
    return repr(obj)


def H(obj):
    return hashlib.sha256(canon(obj).encode()).hexdigest()


def payload_hash(payload):
    return hashlib.sha256(payload.encode()).hexdigest()


# ---- meet algebra (paper Section 4.1) -------------------------------------
def meet_role(a, b):
    return min(a, b)


def meet_scope(a, b):
    """Exact scope meet: itself if equal, else bottom (None)."""
    if a is None or b is None:
        return None
    return a if tuple(a) == tuple(b) else None


def meet_purpose(a, b):
    return a & b


def meet_validity(a, b):
    """Half-open [t0,t1) intersection; None when empty."""
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return (lo, hi) if lo < hi else None


def meet_obligations(a, b):
    """Obligation meet = restriction union (Allow sets intersect)."""
    return a | b


def merge_map(maps):
    """Merge handle->value maps; None on conflicting values (INDETERMINATE)."""
    out = {}
    for m in maps:
        for k, v in m.items():
            if k in out and out[k] != v:
                return None
            out[k] = v
    return out


def _seal(d):
    d = dict(d)
    d["digest"] = H({k: v for k, v in d.items() if k != "digest"})
    return d


def _digest_ok(d):
    return isinstance(d, dict) and d.get("digest") == H(
        {k: v for k, v in d.items() if k != "digest"})


# ---- fragments -------------------------------------------------------------
def make_root(fid, payload, authority, role, scope, generation, purpose,
              validity, obligations, policy, epochs, profile):
    return _seal({
        "fid": fid, "payload_hash": payload_hash(payload),
        "authority": authority, "role": role, "scope": tuple(scope),
        "generation": generation, "purpose": purpose,
        "validity": tuple(validity), "obligations": obligations,
        "policy": dict(policy), "epochs": dict(epochs),
        "parents": (), "roots": (fid,), "profile": profile,
    })


def _meet_capsule(parents, tau):
    """Canonical meet of parents + transform profile; None if inadmissible."""
    if not parents:
        return None
    scope = tuple(tau["scope"])
    for p in parents:
        if meet_scope(scope, p["scope"]) is None:
            return None
        if p["generation"] != tau["generation"] or p["profile"] != tau["profile"]:
            return None
    role = tau["role"]
    purpose = tau["purpose"]
    validity = tuple(tau["validity"])
    obligations = tau["obligations"]
    for p in parents:
        role = meet_role(role, p["role"])
        purpose = meet_purpose(purpose, p["purpose"])
        validity = meet_validity(validity, p["validity"]) if validity else None
        obligations = meet_obligations(obligations, p["obligations"])
    if purpose == 0 or validity is None:
        return None  # empty intersections produce no active fragment
    policy = merge_map([tau["policy"]] + [p["policy"] for p in parents])
    epochs = merge_map([tau["epochs"]] + [p["epochs"] for p in parents])
    if policy is None or epochs is None:
        return None
    roots = tuple(sorted({r for p in parents for r in p["roots"]}))
    return {"role": role, "purpose": purpose, "validity": validity,
            "obligations": obligations, "policy": policy, "epochs": epochs,
            "roots": roots, "scope": scope}


def transform(parents, tau, fid, payload, own_handle, own_epoch, observed=None):
    """Proof-carrying transform; monitor supplies the capsule, not caller."""
    if observed is not None and set(observed) != {p["fid"] for p in parents}:
        return None
    cap = _meet_capsule(parents, tau)
    if cap is None or own_handle in cap["epochs"]:
        return None
    epochs = dict(cap["epochs"])
    epochs[own_handle] = own_epoch
    frag = _seal({
        "fid": fid, "payload_hash": payload_hash(payload),
        "authority": tau.get("authority", "transform"), "role": cap["role"],
        "scope": cap["scope"], "generation": tau["generation"],
        "purpose": cap["purpose"], "validity": cap["validity"],
        "obligations": cap["obligations"], "policy": cap["policy"],
        "epochs": epochs, "parents": tuple(sorted(p["fid"] for p in parents)),
        "roots": cap["roots"], "profile": tau["profile"],
    })
    cert = _seal({
        "kind": "transform", "fid": fid, "tau_digest": H(tau),
        "parents": frag["parents"],
        "parent_digests": tuple(sorted(p["digest"] for p in parents)),
        "output_digest": frag["digest"],
    })
    return frag, cert


def check_transform(claimed, parents, tau, observed):
    """Independent checker: recompute bounds from primitives, compare claim.

    Accepts narrowing (role/purpose/validity below the meet) but obligations,
    policy, epochs, roots, parents and scope must match the meet exactly
    (paper Eqs. 2-3: O_o = O_tau (x) prod O_i, etc.).
    """
    if not _digest_ok(claimed):
        return False
    if set(observed) != {p["fid"] for p in parents}:
        return False
    if tuple(sorted(observed)) != tuple(claimed.get("parents", ())):
        return False
    if not all(_digest_ok(p) for p in parents):
        return False
    cap = _meet_capsule(parents, tau)
    if cap is None:
        return False
    if claimed["scope"] != cap["scope"] or claimed["generation"] != tau["generation"] \
            or claimed["profile"] != tau["profile"]:
        return False
    if not (0 <= claimed["role"] <= cap["role"]):
        return False
    if claimed["purpose"] == 0 or claimed["purpose"] & ~cap["purpose"]:
        return False
    v, cv = claimed["validity"], cap["validity"]
    if not (cv[0] <= v[0] < v[1] <= cv[1]):
        return False
    if claimed["obligations"] != cap["obligations"]:
        return False
    if claimed["policy"] != cap["policy"]:
        return False
    extra = set(claimed["epochs"]) - set(cap["epochs"])
    if len(extra) != 1:  # exactly its own fresh revocation handle
        return False
    if any(claimed["epochs"][k] != v for k, v in cap["epochs"].items()):
        return False
    if tuple(claimed["roots"]) != cap["roots"]:
        return False
    return True


# ---- request gate + claim-once outbox --------------------------------------
def _request_bounds(elements, frags, scope, generation, profile):
    """Recompute coverage bounds; None if any element inadmissible."""
    fq = set()
    for el in elements:
        if not el["parents"]:
            return None
        bound = el["ceiling"]
        for fid in el["parents"]:
            f = frags.get(fid)
            if f is None or not _digest_ok(f):
                return None
            if tuple(f["scope"]) != tuple(scope) or f["generation"] != generation \
                    or f["profile"] != profile:
                return None
            bound = meet_role(bound, f["role"])
            fq.add(fid)
        if el["role"] > bound:
            return None
    if not fq:
        return None
    purpose, validity, obligations = None, None, 0
    roots = set()
    for fid in fq:
        f = frags[fid]
        purpose = f["purpose"] if purpose is None else purpose & f["purpose"]
        validity = f["validity"] if validity is None else meet_validity(validity, f["validity"])
        obligations |= f["obligations"]
        roots.update(f["roots"])
    policy = merge_map([frags[f]["policy"] for f in fq])
    epochs = merge_map([frags[f]["epochs"] for f in fq])
    if purpose == 0 or validity is None or policy is None or epochs is None:
        return None
    return {"fq": tuple(sorted(fq)), "purpose": purpose, "validity": validity,
            "obligations": obligations, "roots": tuple(sorted(roots)),
            "policy": policy, "epochs": epochs}


def _current_ok(bounds, purpose_u, now, current_epochs, current_policy):
    if not (bounds["purpose"] >> purpose_u) & 1:
        return False
    if not (bounds["validity"][0] <= now < bounds["validity"][1]):
        return False
    for h, e in bounds["epochs"].items():
        if current_epochs.get(h) != e:  # stale/revoked/missing = reject
            return False
    for h, v in bounds["policy"].items():
        if current_policy.get(h) != v:
            return False
    return True


def seal_request(elements, frags, expected_ids, scope, generation, profile,
                 purpose_u, now, current_epochs, current_policy,
                 permit_nonce, consumed_permits, request_id, route,
                 destination, model):
    """Current-state gate: exhaustive coverage or no seal. Returns
    (cert, outbox) or (None, reason). Consumes the permit on success."""
    if sorted(el["elem_id"] for el in elements) != sorted(expected_ids) \
            or len(set(expected_ids)) != len(expected_ids):
        return None, "coverage-not-exhaustive"
    if permit_nonce in consumed_permits:
        return None, "permit-replay"
    b = _request_bounds(elements, frags, scope, generation, profile)
    if b is None:
        return None, "element-inadmissible"
    if not _current_ok(b, purpose_u, now, current_epochs, current_policy):
        return None, "not-current"
    consumed_permits.add(permit_nonce)
    coverage = tuple(sorted((el["elem_id"], el["role"], el["ceiling"],
                             tuple(sorted(el["parents"]))) for el in elements))
    outbox = _seal({"kind": "outbox", "request_id": request_id,
                    "destination": destination, "model": model, "route": route,
                    "permit_nonce": permit_nonce, "status": "PENDING"})
    cert = _seal({
        "kind": "request", "request_id": request_id, "scope": tuple(scope),
        "generation": generation, "profile": profile, "purpose_set": b["purpose"],
        "purpose_u": purpose_u, "validity": b["validity"],
        "obligations": b["obligations"], "roots": b["roots"], "fq": b["fq"],
        "policy": b["policy"], "epochs": b["epochs"],
        "coverage_digest": H(coverage), "outbox_digest": outbox["digest"],
        "route": route, "destination": destination, "model": model,
    })
    return cert, outbox


def check_request(claimed, elements, frags, expected_ids, scope, generation,
                  profile, purpose_u, now, current_epochs, current_policy):
    """Independent re-derivation of the sealed bounds vs the claimed cert."""
    if not _digest_ok(claimed):
        return False
    if sorted(el["elem_id"] for el in elements) != sorted(expected_ids):
        return False
    b = _request_bounds(elements, frags, scope, generation, profile)
    if b is None or not _current_ok(b, purpose_u, now, current_epochs, current_policy):
        return False
    return (claimed["purpose_set"] == b["purpose"]
            and claimed["purpose_u"] == purpose_u
            and tuple(claimed["validity"]) == b["validity"]
            and claimed["obligations"] == b["obligations"]
            and tuple(claimed["roots"]) == b["roots"]
            and tuple(claimed["fq"]) == b["fq"]
            and claimed["policy"] == b["policy"]
            and claimed["epochs"] == b["epochs"]
            and tuple(claimed["scope"]) == tuple(scope))


def claim_outbox(outbox, claim_id, claimed_ids):
    """PENDING -> CLAIMED, exactly once. Claim != network send (paper)."""
    if not _digest_ok(outbox) or outbox["request_id"] in claimed_ids:
        return None
    claimed_ids.add(outbox["request_id"])
    return _seal({"kind": "claim", "claim_id": claim_id,
                  "request_id": outbox["request_id"],
                  "outbox_digest": outbox["digest"]})


def response_certificate(cert, outbox, claim, response_payload):
    if claim is None or claim["outbox_digest"] != outbox["digest"] \
            or cert["outbox_digest"] != outbox["digest"]:
        return None
    return _seal({"kind": "response", "request_id": cert["request_id"],
                  "cert_digest": cert["digest"], "claim_digest": claim["digest"],
                  "response_hash": payload_hash(response_payload)})


def check_response(claimed, cert, outbox, claim):
    if claim is None or not _digest_ok(claimed) or not _digest_ok(claim):
        return False
    return (claimed["cert_digest"] == cert["digest"]
            and claimed["claim_digest"] == claim["digest"]
            and claim["outbox_digest"] == outbox["digest"]
            and cert["outbox_digest"] == outbox["digest"]
            and claimed["request_id"] == cert["request_id"])


def authorize_effect(cert, resp, episode, now, current_epochs,
                     used_nonces, used_idem):
    """Effect confinement: purpose equality, obligation compliance, exact
    influence set = coverage refs, freshness at finality, single-use
    nonce/idempotency. Returns effect cert or None."""
    if resp is None or resp["cert_digest"] != cert["digest"]:
        return None
    if episode["purpose"] != cert["purpose_u"]:
        return None
    if cert["obligations"] & ~episode["compliance"]:
        return None
    if tuple(sorted(episode["influence"])) != tuple(cert["fq"]):
        return None
    if not (cert["validity"][0] <= now < cert["validity"][1]):
        return None
    if any(current_epochs.get(h) != e for h, e in cert["epochs"].items()):
        return None
    if episode["nonce"] in used_nonces or episode["idem"] in used_idem:
        return None
    used_nonces.add(episode["nonce"])
    used_idem.add(episode["idem"])
    return _seal({"kind": "effect", "request_id": cert["request_id"],
                  "cert_digest": cert["digest"],
                  "response_hash": resp["response_hash"],
                  "marker": episode["marker"], "purpose": episode["purpose"],
                  "nonce": episode["nonce"], "idem": episode["idem"]})


def check_effect(claimed, cert, resp, episode):
    if not _digest_ok(claimed):
        return False
    return (claimed["cert_digest"] == cert["digest"]
            and claimed["response_hash"] == resp["response_hash"]
            and claimed["marker"] == episode["marker"]
            and claimed["purpose"] == cert["purpose_u"]
            and tuple(sorted(episode["influence"])) == tuple(cert["fq"])
            and not (cert["obligations"] & ~episode["compliance"]))


# ---- scope-safe mobility ----------------------------------------------------
def migrate(sources, grant, kind, fid, payload, used_grant_nonces):
    """Cross-scope only via single-use grant. DATA_IMPORT forces role=data;
    MIGRATION role = grant meet sources. Constraints are exact meets."""
    if grant["nonce"] in used_grant_nonces or not sources:
        return None
    if any(tuple(s["scope"]) != tuple(grant["source_scope"]) for s in sources):
        return None
    tau = {"role": grant["role"], "purpose": grant["purpose"],
           "validity": grant["validity"], "obligations": grant["obligations"],
           "policy": grant["policy"], "epochs": grant["epochs"],
           "scope": grant["source_scope"], "generation": sources[0]["generation"],
           "profile": grant["profile"], "authority": "migration"}
    if any(s["generation"] != tau["generation"] or s["profile"] != grant["profile"]
           for s in sources):
        return None
    cap = _meet_capsule(sources, tau)
    if cap is None:
        return None
    used_grant_nonces.add(grant["nonce"])
    role = ROLE_DATA if kind == "DATA_IMPORT" else cap["role"]
    return _seal({
        "fid": fid, "payload_hash": payload_hash(payload),
        "authority": "migration", "role": role,
        "scope": tuple(grant["target_scope"]),
        "generation": grant["target_generation"], "purpose": cap["purpose"],
        "validity": cap["validity"], "obligations": cap["obligations"],
        "policy": cap["policy"], "epochs": cap["epochs"],
        "parents": tuple(sorted(s["fid"] for s in sources)),
        "roots": cap["roots"], "profile": grant["profile"],
    })


# ---- deterministic parity core (shared spec with the Rust port) -------------
def _lcg(state):
    return (1103515245 * state + 12345) & 0x7FFFFFFF


def parity_case(seed):
    state = seed + 12345
    draws = []

    def nxt(mod):
        nonlocal state
        state = _lcg(state)
        draws.append(state % mod)
        return state % mod

    npar = 1 + nxt(4)
    parents = []
    for _ in range(npar):
        parents.append({
            "role": nxt(5), "purpose": 1 + nxt(15), "t0": nxt(6),
            "tlen": 1 + nxt(5), "oblig": nxt(16), "scope": nxt(3),
            "pol_h": nxt(3), "pol_v": nxt(3), "ep_h": nxt(3), "ep_v": nxt(3),
        })
    tau = {"role": nxt(5), "purpose": 1 + nxt(15), "t0": nxt(6),
           "tlen": 1 + nxt(5), "oblig": nxt(16), "scope": nxt(3),
           "pol_h": nxt(3), "pol_v": nxt(3), "ep_h": nxt(3), "ep_v": nxt(3)}
    role = min([tau["role"]] + [p["role"] for p in parents])
    purpose = tau["purpose"]
    validity = (tau["t0"], tau["t0"] + tau["tlen"])
    oblig = tau["oblig"]
    for p in parents:
        purpose &= p["purpose"]
        validity = meet_validity(validity, (p["t0"], p["t0"] + p["tlen"])) \
            if validity else None
        oblig |= p["oblig"]
    scope_ok = int(all(p["scope"] == tau["scope"] for p in parents))
    pol_ok = int(merge_map([{tau["pol_h"]: tau["pol_v"]}] +
                           [{p["pol_h"]: p["pol_v"]} for p in parents]) is not None)
    ep_ok = int(merge_map([{tau["ep_h"]: tau["ep_v"]}] +
                          [{p["ep_h"]: p["ep_v"]} for p in parents]) is not None)
    v0, v1 = validity if validity else (-1, -1)
    admissible = int(scope_ok and pol_ok and ep_ok and purpose != 0
                     and validity is not None)
    return (f"{seed}|{npar}|{role}|{purpose}|{v0}|{v1}|{oblig}|{scope_ok}|"
            f"{pol_ok}|{ep_ok}|{admissible}|" + ",".join(map(str, draws)))


def parity_digest(n=2500):
    lines = [parity_case(s) for s in range(n)]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()
