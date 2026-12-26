"""Certified Escalation for context selection (arXiv:2612.41020).

"Surface, Pairwise, or Joint: When to Escalate Context Selection under
Reducible Uncertainty" (Qi, He, Zhang, Xu, 2026-12-24).

Claim implemented: for a normalized monotone submodular retained-information
objective, pairwise COPY/INDEP labels merge restatements into representative
blocks; one joint query f(R) = sum of singleton values over the representative
pool R certifies that the top-K representatives are optimal (certificate
soundness); on rejection/invalid partition a targeted audit (keep only
positive-marginal representatives) recovers the optimum on recap menus and
disjoint copy-plus-recap families; selection omission and compression loss
separate exactly under a shared word budget.

Operationalization (exact queries, integer arithmetic): each message is
(cover_mask, gf2_mask); f(S) = weighted coverage of latent facts + GF(2)
rank of parity masks -- monotone submodular, normalized f(empty)=0.
Stdlib only, deterministic.
"""

COPY = "COPY"
INDEP = "INDEP"
PARTIAL = "PARTIAL"


def _validate(items, weights, k):
    if k < 0:
        raise ValueError("K must be >= 0")
    if any((not isinstance(w, int)) or w < 0 for w in weights):
        raise ValueError("fact weights must be nonnegative ints")
    for cover, gf2 in items:
        if cover < 0 or gf2 < 0:
            raise ValueError("masks must be nonnegative ints")
        if cover >> len(weights):
            raise ValueError("cover_mask exceeds fact weights")


def gf2_rank(masks):
    """Rank over GF(2) of a collection of integer masks."""
    basis = {}
    rank = 0
    for m in masks:
        x = m
        while x:
            bit = x.bit_length() - 1
            if bit in basis:
                x ^= basis[bit]
            else:
                basis[bit] = x
                rank += 1
                break
    return rank


def value(items, weights, subset):
    """f(S): weighted coverage + GF(2) rank. subset = iterable of indices."""
    cover = 0
    masks = []
    for i in subset:
        cover |= items[i][0]
        masks.append(items[i][1])
    total = 0
    c = cover
    while c:
        bit = (c & -c).bit_length() - 1
        total += weights[bit]
        c &= c - 1
    return total + gf2_rank(masks)


def singletons(items, weights):
    return [value(items, weights, (i,)) for i in range(len(items))]


def pair_label(items, weights, sing, i, j):
    pair = value(items, weights, (i, j))
    if pair == max(sing[i], sing[j]):
        return COPY
    if pair == sing[i] + sing[j]:
        return INDEP
    return PARTIAL


def _order(indices, sing):
    """Singleton-descending, tie smallest index (deterministic)."""
    return sorted(indices, key=lambda i: (-sing[i], i))


def representatives(items, weights, sing, live):
    """COPY components among live items; returns (R, labels, valid).

    labels: dict (i,j) i<j -> COPY/INDEP/PARTIAL over live pairs.
    valid: COPY pairs form cliques and cross-block pairs are all INDEP.
    R: one max-singleton representative per component (tie smallest index).
    """
    parent = {i: i for i in live}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    labels = {}
    for a in range(len(live)):
        for b in range(a + 1, len(live)):
            i, j = live[a], live[b]
            lab = pair_label(items, weights, sing, i, j)
            labels[(i, j)] = lab
            if lab == COPY:
                parent[find(i)] = find(j)
    blocks = {}
    for i in live:
        blocks.setdefault(find(i), []).append(i)
    valid = True
    for (i, j), lab in labels.items():
        if find(i) == find(j):
            if lab != COPY:
                valid = False
        elif lab != INDEP:
            valid = False
    reps = []
    for members in blocks.values():
        reps.append(_order(members, sing)[0])
    return reps, labels, valid, list(blocks.values())


def certified_escalation(items, weights, k):
    """Algorithm 1. Returns dict with selection and query accounting."""
    _validate(items, weights, k)
    n = len(items)
    sing = singletons(items, weights)
    live = [i for i in range(n) if sing[i] > 0]
    reps, labels, valid, blocks = representatives(items, weights, sing, live)
    queries = {"singleton": n, "pair": len(labels), "joint": 0, "audit": 0}
    ranked = _order(reps, sing)
    accepted = False
    if valid:
        queries["joint"] = 1
        if value(items, weights, reps) == sum(sing[i] for i in reps):
            accepted = True
    if accepted:
        selected = ranked[: min(k, len(ranked))]
    else:
        scan = ranked[:k] + ranked[k:]  # top-K of R, then remaining R
        selected = []
        cur = 0
        for e in scan:
            if len(selected) >= k:
                break
            queries["audit"] += 1
            v = value(items, weights, selected + [e])
            if v > cur:
                selected.append(e)
                cur = v
    return {
        "selected": selected,
        "value": value(items, weights, selected),
        "accepted": accepted,
        "valid_partition": valid,
        "representatives": sorted(reps),
        "blocks": sorted(sorted(b) for b in blocks),
        "queries": queries,
        "labels": labels,
        "singletons": sing,
    }


def surface_select(items, weights, k):
    """Top-K by singleton score only (no pair/joint queries)."""
    _validate(items, weights, k)
    sing = singletons(items, weights)
    sel = _order(range(len(items)), sing)[:k]
    return sel, value(items, weights, sel)


def pairwise_select(items, weights, k):
    """Copy-merged representative top-K (pairwise queries, no joint/audit)."""
    _validate(items, weights, k)
    sing = singletons(items, weights)
    live = [i for i in range(len(items)) if sing[i] > 0]
    reps, _labels, _valid, _blocks = representatives(items, weights, sing, live)
    sel = _order(reps, sing)[:k]
    return sel, value(items, weights, sel)


def brute_optimum(items, weights, k):
    """Exact optimum over |S| <= K (oracle). Returns (value, subset)."""
    _validate(items, weights, k)
    n = len(items)
    best_v, best_s = 0, ()
    for mask in range(1 << n):
        if bin(mask).count("1") > k:
            continue
        subset = tuple(i for i in range(n) if mask >> i & 1)
        v = value(items, weights, subset)
        if v > best_v:
            best_v, best_s = v, subset
    return best_v, best_s


def compress_decomposition(f_star, f_selected, f_compressed):
    """Theorem 5: total loss = selection omission + compression loss."""
    omission = f_star - f_selected
    compression = f_selected - f_compressed
    return {
        "omission": omission,
        "compression": compression,
        "total": f_star - f_compressed,
    }
