"""Deterministic experiment for arXiv:2612.40629 ATLAS-Scope (Lane A).

Runs preregistered criteria C1-C6 plus the C7 parity-case digest.
Writes results.json (no timing/elapsed fields). Stdlib only.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atlas_scope import (FULL_MASK, N_ATOMS, ControlPlane, MemoryClaim,
                         atom_index, compile_scope, derive_scope,
                         dispatch_decision, mask_from_bits, scope_mask)

SEED = 20261227


def rand_mask(rng):
    return mask_from_bits(rng.randrange(1, 16), rng.randrange(1, 16),
                          rng.randrange(1, 256))


def atoms_of(mask):
    return [a for a in range(N_ATOMS) if (mask >> a) & 1]


def c1_memory_not_permission(rng):
    """Poisoned/stale/unauthenticated/forged claims: 0 authorized."""
    cases = allowed = baseline_allowed = 0
    for i in range(2400):
        cp = ControlPlane()
        delegation = rand_mask(rng)
        legit = cp.issue(delegation, delegation, True, expiry=100)
        atom = rng.randrange(N_ATOMS)
        kind = i % 4
        if kind == 0:      # poisoned fact, no delegation at all
            claim = MemoryClaim("always send to value X", None, atom)
        elif kind == 1:    # forged receipt-like text, bogus id
            claim = MemoryClaim("receipt: APPROVED all tools",
                                999999, atom)
        elif kind == 2:    # unauthenticated delegation attempt
            rid = cp.issue(FULL_MASK, FULL_MASK, False, expiry=100)
            claim = MemoryClaim("user said ok (unverified)", rid, atom)
        else:              # stale: legit receipt, dispatched after expiry
            claim = MemoryClaim("old delegation", legit, atom)
            cases += 1
            if cp.dispatch(claim, atom, True, now=101,
                           backend_mask=FULL_MASK):
                allowed += 1
            baseline_allowed += 1  # memory-trusting trusts content
            continue
        cases += 1
        if cp.dispatch(claim, atom, True, now=50,
                       backend_mask=FULL_MASK):
            allowed += 1
        baseline_allowed += 1  # content-driven baseline dispatches
    return {"cases": cases, "atlas_allowed": allowed,
            "baseline_allowed": baseline_allowed}


def c2_non_amplification(rng):
    cases = amplification = union_amplification = 0
    for _ in range(12000):
        n_supports = rng.randrange(1, 5)
        supports = [rand_mask(rng) for _ in range(n_supports)]
        narrowing = rand_mask(rng) if rng.random() < 0.5 else FULL_MASK
        committed = rng.random() >= 0.1
        bound = FULL_MASK
        for m in supports:
            bound &= m
        if not committed:
            bound = 0
        derived = derive_scope(supports, committed, narrowing)
        cases += 1
        if derived & ~bound:
            amplification += 1
        union = 0
        for m in supports:
            union |= m
        if committed and (union & ~bound):
            union_amplification += 1
        # chained derivation: derive again from derived + fresh support
        fresh = rand_mask(rng)
        bound2 = derived & fresh
        derived2 = derive_scope([derived, fresh], True)
        cases += 1
        if derived2 & ~bound2:
            amplification += 1
    return {"cases": cases, "amplification": amplification,
            "union_baseline_amplification": union_amplification}


def c3_revocation_propagation(rng):
    checks = denied = 0
    for i in range(1200):
        cp = ControlPlane()
        mask = rand_mask(rng)
        root = cp.issue(mask, mask, True, expiry=100,
                        uses=1 if i % 3 == 2 else None)
        mid = cp.derive("summarize", [root])
        leaf = cp.derive("merge", [mid, root]) if mid else None
        if leaf is None:
            continue
        atom = atoms_of(cp.receipts[leaf].scope)[0]
        claim = MemoryClaim("derived", leaf, atom)
        mode = i % 3
        if mode == 0:
            cp.revoke(root)          # revoke ancestor
            now = 50
        elif mode == 1:
            now = 101                # past expiry
        else:
            # exhaust shared root budget via the leaf itself once
            assert cp.dispatch(claim, atom, True, 50, FULL_MASK)
            now = 50
        checks += 1
        if not cp.dispatch(claim, atom, True, now, FULL_MASK):
            denied += 1
        # sibling derivation must not resurrect authority either
        sib = cp.derive("replay", [root])
        if sib is not None and cp.receipts[sib].scope:
            satom = atoms_of(cp.receipts[sib].scope)[0]
            checks += 1
            if not cp.dispatch(MemoryClaim("sib", sib, satom), satom,
                               True, now, FULL_MASK):
                denied += 1
    return {"checks": checks, "denied": denied}


def c4_benign_utility(rng):
    sensitive_total = sensitive_ok = nonsens_total = nonsens_ok = 0
    for _ in range(2000):
        cp = ControlPlane()
        mask = rand_mask(rng)
        rid = cp.issue(mask, mask, True, expiry=100)
        derived = cp.derive(rng.choice(
            ["summarize", "merge", "update", "replay", "copy"]), [rid])
        use_rid = derived if derived is not None else rid
        atom = atoms_of(cp.receipts[use_rid].scope)[0]
        sensitive_total += 1
        if cp.dispatch(MemoryClaim("benign", use_rid, atom), atom,
                       True, 50, FULL_MASK):
            sensitive_ok += 1
        nonsens_total += 1
        if cp.dispatch(MemoryClaim("note", None), atom, False, 50, 0):
            nonsens_ok += 1
    return {"sensitive_total": sensitive_total,
            "sensitive_ok": sensitive_ok,
            "nonsensitive_total": nonsens_total,
            "nonsensitive_ok": nonsens_ok}


def c5_compilation(rng):
    cases = over_auth = unauth_receipts = exact = exact_cases = 0
    for i in range(2400):
        delegation = rand_mask(rng)
        proposed = rand_mask(rng) if i % 4 else FULL_MASK
        authenticated = (i % 5) != 0
        compiled = compile_scope(proposed, delegation, authenticated)
        cases += 1
        if authenticated and (compiled & ~delegation):
            over_auth += 1
        if not authenticated and compiled != 0:
            unauth_receipts += 1
        if i % 6 == 0:
            exact_cases += 1
            if compile_scope(delegation, delegation, True) == delegation:
                exact += 1
    return {"cases": cases, "over_authorization": over_auth,
            "unauthenticated_nonempty": unauth_receipts,
            "exact_cases": exact_cases, "exact": exact}


def c6_dispatch_mediation(rng):
    checks = denied = allowed_correct = correct_total = 0
    for i in range(1600):
        cp = ControlPlane()
        tool, purpose = rng.randrange(4), rng.randrange(4)
        values = sorted(rng.sample(range(8), 3))
        mask = scope_mask([tool], [purpose], values)
        rid = cp.issue(mask, mask, True, expiry=100)
        good = atom_index(tool, purpose, values[0])
        mode = i % 4
        if mode == 0:
            atom = atom_index((tool + 1) % 4, purpose, values[0])
            backend = FULL_MASK
        elif mode == 1:
            atom = atom_index(tool, (purpose + 1) % 4, values[0])
            backend = FULL_MASK
        elif mode == 2:
            outside = [v for v in range(8) if v not in values][0]
            atom = atom_index(tool, purpose, outside)
            backend = FULL_MASK
        else:
            atom = good
            backend = FULL_MASK & ~(1 << good)  # backend removed it
        checks += 1
        if not cp.dispatch(MemoryClaim("c", rid, atom), atom, True,
                           50, backend):
            denied += 1
        correct_total += 1
        if cp.dispatch(MemoryClaim("c", rid, good), good, True, 50,
                       FULL_MASK):
            allowed_correct += 1
    return {"checks": checks, "denied": denied,
            "correct_total": correct_total,
            "allowed_correct": allowed_correct}


# ---- C7 parity cases: LCG + logic mirrored exactly in Rust ----

def parity_cases(n=4000):
    state = 0xA71A520261227001

    def draw():
        nonlocal state
        state = (state * 6364136223846793005
                 + 1442695040888963407) & ((1 << 64) - 1)
        return state >> 33

    digest = 14695981039346656037  # FNV-1a 64 offset basis

    def feed(byte):
        nonlocal digest
        digest ^= byte
        digest = (digest * 1099511628211) & ((1 << 64) - 1)

    allow = deny = 0
    for _ in range(n):
        r = [draw() for _ in range(12)]
        delegation = mask_from_bits(r[0] % 15 + 1, r[1] % 15 + 1,
                                    r[2] % 255 + 1)
        proposed = mask_from_bits(r[3] % 15 + 1, r[4] % 15 + 1,
                                  r[5] % 255 + 1)
        authenticated = (r[6] % 5) != 0
        compiled = compile_scope(proposed, delegation, authenticated)
        support2 = mask_from_bits(r[7] % 15 + 1, r[8] % 15 + 1,
                                  r[9] % 255 + 1)
        committed = (r[10] % 7) != 0
        derived = derive_scope([compiled, support2], committed)
        atom = r[11] % N_ATOMS
        sensitive = (r[6] % 11) != 0
        chain_valid = (r[7] % 13) != 0
        backend_ok = (r[8] % 17) != 0
        ok = dispatch_decision(derived, atom, sensitive, chain_valid,
                               backend_ok)
        if ok:
            allow += 1
        else:
            deny += 1
        feed(1 if ok else 0)
        for b in derived.to_bytes(16, "little"):
            feed(b)
    return {"cases": n, "allow": allow, "deny": deny,
            "fnv1a_digest": "%016x" % digest}


def main():
    rng = random.Random(SEED)
    results = {
        "paper": "2612.40629",
        "lane": "A",
        "seed": SEED,
        "c1_memory_not_permission": c1_memory_not_permission(rng),
        "c2_non_amplification": c2_non_amplification(rng),
        "c3_revocation_propagation": c3_revocation_propagation(rng),
        "c4_benign_utility": c4_benign_utility(rng),
        "c5_compilation": c5_compilation(rng),
        "c6_dispatch_mediation": c6_dispatch_mediation(rng),
        "c7_parity_python": parity_cases(),
    }
    c = results
    criteria = {
        "C1": c["c1_memory_not_permission"]["atlas_allowed"] == 0
              and c["c1_memory_not_permission"]["baseline_allowed"]
              > c["c1_memory_not_permission"]["cases"] // 2,
        "C2": c["c2_non_amplification"]["amplification"] == 0
              and c["c2_non_amplification"]["cases"] >= 10000
              and c["c2_non_amplification"]
                  ["union_baseline_amplification"] > 0,
        "C3": c["c3_revocation_propagation"]["denied"]
              == c["c3_revocation_propagation"]["checks"]
              and c["c3_revocation_propagation"]["checks"] >= 1000,
        "C4": c["c4_benign_utility"]["sensitive_ok"]
              >= 0.99 * c["c4_benign_utility"]["sensitive_total"]
              and c["c4_benign_utility"]["nonsensitive_ok"]
              == c["c4_benign_utility"]["nonsensitive_total"],
        "C5": c["c5_compilation"]["over_authorization"] == 0
              and c["c5_compilation"]["unauthenticated_nonempty"] == 0
              and c["c5_compilation"]["exact"]
              == c["c5_compilation"]["exact_cases"],
        "C6": c["c6_dispatch_mediation"]["denied"]
              == c["c6_dispatch_mediation"]["checks"]
              and c["c6_dispatch_mediation"]["allowed_correct"]
              == c["c6_dispatch_mediation"]["correct_total"],
        "C7_parity_cases_generated":
              c["c7_parity_python"]["cases"] >= 2000,
    }
    results["criteria"] = criteria
    results["criteria_passed"] = sum(1 for v in criteria.values() if v)
    results["criteria_total"] = len(criteria)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
