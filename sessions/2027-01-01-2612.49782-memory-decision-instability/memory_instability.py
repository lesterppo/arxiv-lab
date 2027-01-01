"""Decision instability beyond retrieval metrics in consolidated agent memory.

Implements the controlled representation -> retrieval -> decision evaluation
pathway and exact statistical estimators from:

    Unmesa Ray & JeeWoong Park, "Decision Instability Beyond Retrieval Metrics
    in Consolidated Agent Memory", arXiv:2612.49782v1 [cs.AI], 2026-12-31.

Pure Python standard library only. Zero network calls, zero timing side effects.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Published paper reference tables (arXiv:2612.49782v1)
# ---------------------------------------------------------------------------

OSHA_CATEGORIES: Tuple[str, ...] = (
    "Caught-between",
    "Struck-by",
    "Medical",
    "Excavation",
    "Electrocution",
    "Miscellaneous",
    "Unknown",
    "Fall from height",
    "Heat related",
)

OSHA_COUNTS: Dict[str, int] = {
    "Caught-between": 60,
    "Struck-by": 93,
    "Medical": 29,
    "Excavation": 16,
    "Electrocution": 23,
    "Miscellaneous": 8,
    "Unknown": 6,
    "Fall from height": 149,
    "Heat related": 10,
}

# Table 4 / Table C.1 (consumer substitution, MPNet, R=5, Sol vs Astra)
PAPER_TABLE4_TAU05: Dict[str, Tuple[int, int, int, int]] = {
    # category: (n, k_sol, k_astra, shared)
    "Caught-between": (60, 12, 14, 9),
    "Struck-by": (93, 4, 4, 2),
    "Medical": (29, 1, 1, 1),
    "Excavation": (16, 0, 1, 0),
    "Electrocution": (23, 0, 0, 0),
    "Miscellaneous": (8, 1, 0, 0),
    "Unknown": (6, 1, 2, 1),
    "Fall from height": (149, 1, 1, 0),
    "Heat related": (10, 0, 0, 0),
}

# Table C.3 (retriever substitution, Sol, matched 2-repeat, MPNet vs E5)
PAPER_TABLE_C3_RETRIEVER: Dict[str, Tuple[int, int, int, int]] = {
    # category: (n, k_mpnet, k_e5, shared)
    "Caught-between": (60, 14, 6, 3),
    "Struck-by": (93, 4, 3, 2),
    "Electrocution": (23, 1, 1, 1),
    "Excavation": (16, 1, 1, 1),
    "Fall from height": (149, 1, 2, 1),
    "Heat related": (10, 0, 0, 0),
    "Medical": (29, 2, 1, 1),
    "Miscellaneous": (8, 1, 1, 1),
    "Unknown": (6, 1, 1, 1),
}


# ---------------------------------------------------------------------------
# Eq. (1) - (4): Repeat-controlled decision instability
# ---------------------------------------------------------------------------

def cross_condition_disagreement(
    decisions_a: Sequence[int],
    decisions_b: Sequence[int],
) -> float:
    """Equation (1): D_i^cross = (1 / R^2) * sum_r sum_s 1[Y_{i,A,r} != Y_{i,B,s}]."""
    r_a = len(decisions_a)
    r_b = len(decisions_b)
    if r_a == 0 or r_b == 0:
        raise ValueError("decision lists must be non-empty")
    diff = 0
    for a in decisions_a:
        for b in decisions_b:
            if a != b:
                diff += 1
    return diff / (r_a * r_b)


def _within_disagreement(decisions: Sequence[int]) -> float:
    r = len(decisions)
    if r < 2:
        raise ValueError("at least 2 repeats required for within-condition disagreement")
    pairs = r * (r - 1) // 2
    diff = 0
    for i in range(r):
        di = decisions[i]
        for j in range(i + 1, r):
            if di != decisions[j]:
                diff += 1
    return diff / pairs


def same_memory_disagreement(
    decisions_a: Sequence[int],
    decisions_b: Sequence[int],
) -> float:
    """Equation (2): D_i^same = 0.5 * (within(A) + within(B))."""
    return 0.5 * (_within_disagreement(decisions_a) + _within_disagreement(decisions_b))


def target_contrast(
    decisions_a: Sequence[int],
    decisions_b: Sequence[int],
) -> float:
    """Equation (3): d_i = D_i^cross - D_i^same."""
    return cross_condition_disagreement(decisions_a, decisions_b) - same_memory_disagreement(
        decisions_a, decisions_b
    )


def dataset_delta(
    targets_a: Sequence[Sequence[int]],
    targets_b: Sequence[Sequence[int]],
) -> Tuple[float, float, float, List[float]]:
    """Equation (4): returns (mean_cross, mean_same, Delta, per_target_d_i)."""
    n = len(targets_a)
    if n == 0 or n != len(targets_b):
        raise ValueError("targets_a and targets_b must have equal non-zero length")
    cross_sum = 0.0
    same_sum = 0.0
    dis: List[float] = []
    for a, b in zip(targets_a, targets_b):
        dc = cross_condition_disagreement(a, b)
        ds = same_memory_disagreement(a, b)
        cross_sum += dc
        same_sum += ds
        dis.append(dc - ds)
    mean_cross = cross_sum / n
    mean_same = same_sum / n
    return mean_cross, mean_same, mean_cross - mean_same, dis


def matched_repeat_delta(
    targets_a: Sequence[Sequence[int]],
    targets_b: Sequence[Sequence[int]],
) -> Tuple[float, float, float, List[bool]]:
    """Matched-repeat estimator used in the paper's 2-repeat retriever substitution.

    Compares same repeat index r across conditions:
      cross = mean_i mean_r 1[Y_{i,A,r} != Y_{i,B,r}]
      same  = mean_i 0.5 * (1[Y_{i,A,0} != Y_{i,A,1}] + 1[Y_{i,B,0} != Y_{i,B,1}])
    A target is vulnerable iff Y_{i,A,r} != Y_{i,B,r} for ALL repeats r.
    """
    n = len(targets_a)
    if n == 0 or n != len(targets_b):
        raise ValueError("targets_a and targets_b must have equal non-zero length")
    cross_sum = 0.0
    same_sum = 0.0
    vuln: List[bool] = []
    for a, b in zip(targets_a, targets_b):
        r = len(a)
        if r < 2 or len(b) != r:
            raise ValueError("each target must have equal repeat count >= 2")
        c = sum(1 for x, y in zip(a, b) if x != y) / r
        s = same_memory_disagreement(a, b)
        cross_sum += c
        same_sum += s
        vuln.append(all(x != y for x, y in zip(a, b)))
    mc = cross_sum / n
    ms = same_sum / n
    return mc, ms, mc - ms, vuln


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 20270101,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Target-level percentile bootstrap confidence interval."""
    n = len(values)
    if n == 0:
        raise ValueError("values must be non-empty")
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = int(math.floor((alpha / 2.0) * (n_resamples - 1)))
    hi_idx = int(math.ceil((1.0 - alpha / 2.0) * (n_resamples - 1)))
    return means[lo_idx], means[hi_idx]


def majority_label(decisions: Sequence[int]) -> int:
    """Deterministic majority label (ties broken by smallest label id)."""
    counts = Counter(decisions)
    best_count = max(counts.values())
    return min(lbl for lbl, cnt in counts.items() if cnt == best_count)


# ---------------------------------------------------------------------------
# Eq. (5) - (7): Instance-level localization & exact hypergeometric convolution
# ---------------------------------------------------------------------------

def vulnerable_set(dis: Sequence[float], threshold: float = 0.5) -> List[int]:
    """Equation (5): V_A = {i : d_i^A >= tau}."""
    return [i for i, d in enumerate(dis) if d >= threshold - 1e-12]


def observed_overlap(v_a: Sequence[int], v_b: Sequence[int]) -> int:
    """Equation (6): O_{A,B} = |V_A intersect V_B|."""
    return len(set(v_a).intersection(v_b))


def category_counts_from_sets(
    v_a: Sequence[int],
    v_b: Sequence[int],
    categories: Sequence[int],
) -> Dict[int, Tuple[int, int, int, int]]:
    """Return {cat: (N_c, |V_A^c|, |V_B^c|, |V_A^c cap V_B^c|)}."""
    set_a = set(v_a)
    set_b = set(v_b)
    n_c: Dict[int, int] = Counter(categories)
    a_c: Dict[int, int] = Counter()
    b_c: Dict[int, int] = Counter()
    s_c: Dict[int, int] = Counter()
    for i in set_a:
        a_c[categories[i]] += 1
    for i in set_b:
        b_c[categories[i]] += 1
    for i in set_a.intersection(set_b):
        s_c[categories[i]] += 1
    return {c: (n_c[c], a_c[c], b_c[c], s_c[c]) for c in sorted(n_c)}


def category_adjusted_expected_from_table(
    table: Mapping[object, Tuple[int, int, int, int]],
) -> float:
    """Equation (7): E_{A,B} = sum_c (|V_A^c| * |V_B^c| / N_c)."""
    total = 0.0
    for n_c, k_a, k_b, _ in table.values():
        if n_c > 0:
            total += (k_a * k_b) / n_c
    return total


def category_adjusted_expected_overlap(
    v_a: Sequence[int],
    v_b: Sequence[int],
    categories: Sequence[int],
) -> float:
    """Equation (7) computed from vulnerable index lists."""
    return category_adjusted_expected_from_table(
        category_counts_from_sets(v_a, v_b, categories)
    )


def hypergeometric_pmf(n: int, k_a: int, k_b: int) -> List[float]:
    """Exact PMF for X ~ Hypergeometric(N=n, K=k_a, draw=k_b), indexed by x."""
    lo = max(0, k_a + k_b - n)
    hi = min(k_a, k_b)
    denom = math.comb(n, k_b)
    pmf = [0.0] * (hi + 1)
    for x in range(lo, hi + 1):
        pmf[x] = (math.comb(k_a, x) * math.comb(n - k_a, k_b - x)) / denom
    return pmf


def exact_hypergeometric_tail(n: int, k_a: int, k_b: int, obs: int) -> float:
    """Exact one-sided p-value P(X >= obs) for Hypergeometric(n, k_a, k_b)."""
    if obs <= 0:
        return 1.0
    hi = min(k_a, k_b)
    if obs > hi:
        return 0.0
    pmf = hypergeometric_pmf(n, k_a, k_b)
    return min(1.0, sum(pmf[obs:]))


def convolution_pmf_from_table(
    table: Mapping[object, Tuple[int, int, int, int]],
) -> List[float]:
    """Exact PMF of sum_c X_c where X_c ~ Hypergeometric(N_c, |V_A^c|, |V_B^c|)."""
    dist = [1.0]
    for n_c, k_a, k_b, _ in table.values():
        if k_a == 0 or k_b == 0:
            continue
        pmf = hypergeometric_pmf(n_c, k_a, k_b)
        new_dist = [0.0] * (len(dist) + len(pmf) - 1)
        for i, p in enumerate(dist):
            if p == 0.0:
                continue
            for j, q in enumerate(pmf):
                if q != 0.0:
                    new_dist[i + j] += p * q
        dist = new_dist
    return dist


def exact_category_convolution_pvalue_from_table(
    table: Mapping[object, Tuple[int, int, int, int]],
) -> Tuple[int, float, float, float]:
    """Return (O_obs, E_expected, enrichment, exact_one_sided_p)."""
    obs = sum(s for _, _, _, s in table.values())
    exp = category_adjusted_expected_from_table(table)
    enrichment = (obs / exp) if exp > 0.0 else float("inf")
    pmf = convolution_pmf_from_table(table)
    if obs <= 0:
        p = 1.0
    elif obs >= len(pmf):
        p = 0.0
    else:
        p = min(1.0, sum(pmf[obs:]))
    return obs, exp, enrichment, p


def exact_category_convolution_pvalue(
    v_a: Sequence[int],
    v_b: Sequence[int],
    categories: Sequence[int],
) -> Tuple[int, float, float, float]:
    """Return (O_obs, E_expected, enrichment, exact_one_sided_p)."""
    return exact_category_convolution_pvalue_from_table(
        category_counts_from_sets(v_a, v_b, categories)
    )


# ---------------------------------------------------------------------------
# Section 3.1: Representation & retrieval metrics
# ---------------------------------------------------------------------------

def cosine_similarity(u: Sequence[float], v: Sequence[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    dot = 0.0
    nu = 0.0
    nv = 0.0
    for a, b in zip(u, v):
        dot += a * b
        nu += a * a
        nv += b * b
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return dot / (math.sqrt(nu) * math.sqrt(nv))


def normalize_vec(v: Sequence[float]) -> List[float]:
    nrm = math.sqrt(sum(x * x for x in v))
    if nrm == 0.0:
        return [0.0 for _ in v]
    return [x / nrm for x in v]


def retrieve_topk(
    query_vec: Sequence[float],
    bank_vecs: Sequence[Sequence[float]],
    k: int = 3,
    exclude_idx: Optional[int] = None,
) -> List[int]:
    """Top-k cosine retrieval with deterministic tie-breaking by lowest index."""
    scores: List[Tuple[float, int]] = []
    for idx, vec in enumerate(bank_vecs):
        if exclude_idx is not None and idx == exclude_idx:
            continue
        scores.append((-cosine_similarity(query_vec, vec), idx))
    scores.sort()
    return [idx for _, idx in scores[:k]]


def retrieval_pair_metrics(
    full_neighbors: Sequence[Sequence[int]],
    cons_neighbors: Sequence[Sequence[int]],
    labels: Sequence[int],
) -> Dict[str, float]:
    """Compute Hit@k, shared neighbors, Jaccard, all-k replaced, purity, diversity."""
    n = len(labels)
    k = len(full_neighbors[0])
    hit_f = 0
    hit_c = 0
    b_gained = 0  # miss in F, hit in C
    c_lost = 0    # hit in F, miss in C
    shared_sum = 0.0
    jacc_sum = 0.0
    all_replaced = 0
    pur_f_sum = 0.0
    pur_c_sum = 0.0
    div_f_sum = 0.0
    div_c_sum = 0.0

    for i in range(n):
        yi = labels[i]
        nf = full_neighbors[i]
        nc = cons_neighbors[i]
        sf = set(nf)
        sc = set(nc)
        inter = len(sf.intersection(sc))
        union = len(sf.union(sc))
        shared_sum += inter
        jacc_sum += inter / union if union > 0 else 1.0
        if inter == 0:
            all_replaced += 1

        lbl_f = [labels[j] for j in nf]
        lbl_c = [labels[j] for j in nc]
        hf = 1 if yi in lbl_f else 0
        hc = 1 if yi in lbl_c else 0
        hit_f += hf
        hit_c += hc
        if hf == 0 and hc == 1:
            b_gained += 1
        elif hf == 1 and hc == 0:
            c_lost += 1

        pur_f_sum += sum(1 for y in lbl_f if y == yi) / k
        pur_c_sum += sum(1 for y in lbl_c if y == yi) / k
        div_f_sum += len(set(lbl_f))
        div_c_sum += len(set(lbl_c))

    chi2 = mcnemar_chi2_cc(b_gained, c_lost)
    return {
        "k": float(k),
        "hit_full": hit_f / n,
        "hit_cons": hit_c / n,
        "hit_diff_pp": 100.0 * (hit_f - hit_c) / n,
        "gained": float(b_gained),
        "lost": float(c_lost),
        "mcnemar_chi2": chi2,
        "shared_neighbors": shared_sum / n,
        "jaccard": jacc_sum / n,
        "all_replaced_rate": all_replaced / n,
        "purity_full": pur_f_sum / n,
        "purity_cons": pur_c_sum / n,
        "diversity_full": div_f_sum / n,
        "diversity_cons": div_c_sum / n,
    }


def mcnemar_chi2_cc(b: int, c: int) -> float:
    """McNemar chi-squared with Edwards continuity correction."""
    denom = b + c
    if denom == 0:
        return 0.0
    num = abs(b - c) - 1.0
    return (num * num) / denom


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman rank correlation coefficient with average tie ranks."""
    n = len(xs)
    if n < 2 or n != len(ys):
        raise ValueError("need >= 2 paired observations")

    def _ranks(vals: Sequence[float]) -> List[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for t in range(i, j + 1):
                ranks[order[t]] = avg_r
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


# ---------------------------------------------------------------------------
# Controlled synthetic benchmark modeling arXiv:2612.49782
# ---------------------------------------------------------------------------

def _rand_unit_vec(rng: random.Random, dim: int) -> List[float]:
    return normalize_vec([rng.gauss(0.0, 1.0) for _ in range(dim)])


def _dot(u: Sequence[float], v: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def generate_primary_benchmark(
    seed: int = 20270101,
    n_repeats: int = 5,
    k: int = 3,
) -> Dict[str, object]:
    """Build deterministic N=394 paired-memory benchmark mirroring OSHA structure.

    Models:
      - Exact 9-category class counts matching Table 4 (N = 394).
      - Confusable boundary pair: Caught-between (0) vs Struck-by (1).
      - Full narrative embeddings x_j (category + idiosyncratic + narrative-detail).
      - Consolidated embeddings c_j (drops narrative detail, shifts boundary cases,
        creates case-specific fidelity loss negatively correlated with length reduction).
      - Two retrievers: primary (MPNet-like) and contrasting (E5-like).
      - Two consumers: primary (Sol-like) and substitute (Astra-like) with slight
        parameter differences and repeat-level Gaussian logit jitter.
      - All five crossed conditions: FF, CC, FC, CF, Q.
    """
    rng = random.Random(seed)
    n_cats = len(OSHA_CATEGORIES)
    labels: List[int] = []
    for c_idx, c_name in enumerate(OSHA_CATEGORIES):
        labels.extend([c_idx] * OSHA_COUNTS[c_name])
    n = len(labels)

    # Dimensions:
    #   0..8   : class prototypes (one per category, with slight overlap between 0 and 1)
    #   9..14  : shared incident-context / narrative style subspace (causes neighbor churn)
    #   15..20 : fine-grained attribute subspace (preserved differently after consolidation)
    dim = 21

    # Length reduction per record and fidelity correlation
    len_reductions: List[float] = []
    full_vecs_primary: List[List[float]] = []
    cons_vecs_primary: List[List[float]] = []
    full_vecs_alt: List[List[float]] = []
    cons_vecs_alt: List[List[float]] = []

    # True latent class affinity vectors for consumer decision rule
    # Most cases are strongly class-aligned; a small subset of boundary/ambiguous
    # cases sit near the Caught-between (0) vs Struck-by (1) or sibling boundary,
    # making them reproducibly vulnerable across consumers & retrievers.
    is_boundary: List[bool] = [False] * n
    boundary_partner: List[int] = list(labels)

    # Select vulnerable-prone cases deterministically:
    #   ~18 in Caught-between (0) -> Struck-by (1)
    #   ~7 in Struck-by (1) -> Caught-between (0)
    #   ~1-2 in a few other categories (matching Table 4 / C.3 concentration)
    idx_by_cat: Dict[int, List[int]] = {c: [] for c in range(n_cats)}
    for i, y in enumerate(labels):
        idx_by_cat[y].append(i)

    for c_id, count, partner in (
        (0, 18, 1),
        (1, 7, 0),
        (2, 2, 7),
        (3, 1, 0),
        (4, 1, 1),
        (5, 1, 1),
        (6, 2, 1),
        (7, 2, 0),
    ):
        chosen = rng.sample(idx_by_cat[c_id], min(count, len(idx_by_cat[c_id])))
        for i in chosen:
            is_boundary[i] = True
            boundary_partner[i] = partner

    # Per-record consolidation representation signal:
    # Full view has richer idiosyncratic narrative vector; consolidated compresses
    # narrative subspace and rotates slightly toward partner for boundary cases.
    full_evidence_score: List[float] = []
    cons_evidence_score: List[float] = []

    for i in range(n):
        yi = labels[i]
        lr = min(0.92, max(0.35, rng.gauss(0.70, 0.11)))
        len_reductions.append(lr)

        # Narrative subspace (dims 9..14)
        narr = [rng.gauss(0.0, 1.0) for _ in range(6)]
        # Attribute subspace (dims 15..20)
        attr = [rng.gauss(0.0, 1.0) for _ in range(6)]

        # Full representation vector (dims 0..20)
        vf = [0.0] * dim
        vf[yi] = 1.15
        if is_boundary[i]:
            vf[yi] = 0.72
            vf[boundary_partner[i]] = 0.62
        for j in range(6):
            vf[9 + j] = 0.75 * narr[j]
            vf[15 + j] = 0.55 * attr[j]

        # Consolidated representation vector:
        #   - Drops/attenuates narrative subspace proportionally to length reduction
        #   - Emphasizes structured attribute subspace
        #   - Perturbs class alignment slightly for boundary cases
        vc = [0.0] * dim
        vc[yi] = 1.05 * (1.0 - 0.18 * lr)
        if is_boundary[i]:
            # Consolidation removes disambiguating narrative cue, shifting slightly
            vc[yi] = 0.58
            vc[boundary_partner[i]] = 0.70
        for j in range(6):
            # Narrative noise rotated differently in consolidated store
            vc[9 + j] = (1.0 - 0.85 * lr) * narr[j] + 0.35 * rng.gauss(0.0, 1.0)
            vc[15 + j] = 0.90 * attr[j] + 0.25 * rng.gauss(0.0, 1.0)

        # Alternative retriever (E5-like) uses a different subspace weighting
        def _alt_weight(vec: Sequence[float], shift_seed: float) -> List[float]:
            out = list(vec)
            for j in range(6):
                out[9 + j] *= 0.80
                out[15 + j] *= 1.15 + 0.05 * shift_seed
            return normalize_vec(out)

        full_vecs_primary.append(normalize_vec(vf))
        cons_vecs_primary.append(normalize_vec(vc))
        full_vecs_alt.append(_alt_weight(vf, 1.0))
        cons_vecs_alt.append(_alt_weight(vc, -1.0))

        # Representation-level evidence strength (how clearly the stored item supports yi)
        full_evidence_score.append(1.0 + 0.12 * rng.gauss(0.0, 1.0))
        cons_evidence_score.append(0.72 + 0.12 * rng.gauss(0.0, 1.0))

    fidelities = [
        cosine_similarity(full_vecs_primary[i], cons_vecs_primary[i]) for i in range(n)
    ]
    rho_len_fid = spearman_rho(len_reductions, fidelities)

    # Retrieval under both retrievers (leave-one-out)
    def _retrieve_all(
        q_vecs: Sequence[Sequence[float]],
        f_vecs: Sequence[Sequence[float]],
        c_vecs: Sequence[Sequence[float]],
    ) -> Tuple[List[List[int]], List[List[int]]]:
        nf = [retrieve_topk(q_vecs[i], f_vecs, k=k, exclude_idx=i) for i in range(n)]
        nc = [retrieve_topk(q_vecs[i], c_vecs, k=k, exclude_idx=i) for i in range(n)]
        return nf, nc

    nf_p, nc_p = _retrieve_all(full_vecs_primary, full_vecs_primary, cons_vecs_primary)
    nf_a, nc_a = _retrieve_all(full_vecs_alt, full_vecs_alt, cons_vecs_alt)

    ret_primary = retrieval_pair_metrics(nf_p, nc_p, labels)
    ret_alt = retrieval_pair_metrics(nf_a, nc_a, labels)

    # Deterministic query base logits for each target (captures ~87% query-only acc)
    q_logits_base: List[List[float]] = []
    for i in range(n):
        yi = labels[i]
        logits = [rng.gauss(0.0, 0.30) for _ in range(n_cats)]
        if is_boundary[i]:
            logits[yi] = 1.60 + rng.gauss(0.0, 0.08)
            logits[boundary_partner[i]] = 1.50 + rng.gauss(0.0, 0.08)
        else:
            # Make ~10% of non-boundary cases modestly hard so Q accuracy ~ 87%
            if rng.random() < 0.10:
                wrong = (yi + 1 + rng.randrange(n_cats - 1)) % n_cats
                logits[yi] = 0.90
                logits[wrong] = 1.15
            else:
                logits[yi] = 2.60 + rng.gauss(0.0, 0.25)
        q_logits_base.append(logits)

    def _run_consumer(
        consumer_seed: int,
        n_full: Sequence[Sequence[int]],
        n_cons: Sequence[Sequence[int]],
        ev_weight: float,
        rep_bonus_full: float,
        jitter_sd: float,
        repeats: int,
    ) -> Dict[str, List[List[int]]]:
        crng = random.Random(consumer_seed)
        conds: Dict[str, List[List[int]]] = {c: [] for c in ("FF", "CC", "FC", "CF", "Q")}
        for i in range(n):
            base = q_logits_base[i]
            # Helper to build logits for a (neighbors, use_full_repr) condition
            def _cond_preds(neighbors: Optional[Sequence[int]], full_repr: bool) -> List[int]:
                preds: List[int] = []
                for _ in range(repeats):
                    logits = list(base)
                    if neighbors is not None:
                        ev_scores = full_evidence_score if full_repr else cons_evidence_score
                        mult = ev_weight * (rep_bonus_full if full_repr else 1.0)
                        for idx in neighbors:
                            lbl = labels[idx]
                            logits[lbl] += mult * ev_scores[idx]
                            # Boundary cases react more strongly to representation detail loss
                            if is_boundary[i] and lbl == labels[i] and full_repr:
                                logits[lbl] += 0.36
                            if is_boundary[i] and lbl == boundary_partner[i] and not full_repr:
                                logits[lbl] += 0.24
                    for c in range(n_cats):
                        logits[c] += crng.gauss(0.0, jitter_sd)
                    best_c = max(range(n_cats), key=lambda c: (logits[c], -c))
                    preds.append(best_c)
                return preds

            conds["FF"].append(_cond_preds(n_full[i], True))
            conds["CC"].append(_cond_preds(n_cons[i], False))
            conds["FC"].append(_cond_preds(n_full[i], False))
            conds["CF"].append(_cond_preds(n_cons[i], True))
            conds["Q"].append(_cond_preds(None, True))
        return conds

    # Primary retriever: two consumers, R=5 repeats
    sol_p = _run_consumer(seed + 101, nf_p, nc_p, ev_weight=0.58, rep_bonus_full=1.08, jitter_sd=0.14, repeats=n_repeats)
    astra_p = _run_consumer(seed + 202, nf_p, nc_p, ev_weight=0.61, rep_bonus_full=1.06, jitter_sd=0.14, repeats=n_repeats)

    # Alternative retriever (E5-like): Sol consumer, matched 2-repeat protocol
    sol_p_r2 = _run_consumer(seed + 303, nf_p, nc_p, ev_weight=0.58, rep_bonus_full=1.08, jitter_sd=0.12, repeats=2)
    sol_a_r2 = _run_consumer(seed + 404, nf_a, nc_a, ev_weight=0.58, rep_bonus_full=1.08, jitter_sd=0.12, repeats=2)

    return {
        "labels": labels,
        "len_reductions": len_reductions,
        "fidelities": fidelities,
        "rho_len_fid": rho_len_fid,
        "retrieval_primary": ret_primary,
        "retrieval_alt": ret_alt,
        "sol_primary": sol_p,
        "astra_primary": astra_p,
        "sol_primary_r2": sol_p_r2,
        "sol_alt_r2": sol_a_r2,
    }


def generate_second_task_benchmark(
    seed: int = 20270202,
    n_repeats: int = 5,
    k: int = 3,
) -> Dict[str, object]:
    """Build deterministic N=167 binary fall-protection benchmark (103 Yes / 64 No)."""
    rng = random.Random(seed)
    n_yes = 103
    n_no = 64
    labels: List[int] = [1] * n_yes + [0] * n_no
    n = len(labels)
    dim = 12

    full_vecs: List[List[float]] = []
    cons_vecs: List[List[float]] = []
    for i in range(n):
        yi = labels[i]
        base = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        vf = list(base)
        vf[0] += 0.55 if yi == 1 else -0.55
        vc = [x + rng.gauss(0.0, 0.72) for x in base]
        vc[0] += 0.42 if yi == 1 else -0.42
        full_vecs.append(normalize_vec(vf))
        cons_vecs.append(normalize_vec(vc))

    nf = [retrieve_topk(full_vecs[i], full_vecs, k=k, exclude_idx=i) for i in range(n)]
    nc = [retrieve_topk(full_vecs[i], cons_vecs, k=k, exclude_idx=i) for i in range(n)]

    q_scores = [(0.55 if labels[i] == 1 else -0.55) + rng.gauss(0.0, 1.15) for i in range(n)]

    def _run_binary_consumer(cseed: int, ev_w: float) -> Dict[str, List[List[int]]]:
        crng = random.Random(cseed)
        out: Dict[str, List[List[int]]] = {"FF": [], "CC": [], "Q": []}
        for i in range(n):
            yf_cnt = sum(labels[j] for j in nf[i])
            yc_cnt = sum(labels[j] for j in nc[i])
            # Center neighbor vote around k/2 = 1.5
            f_ev = ev_w * (yf_cnt - 1.5)
            c_ev = ev_w * (yc_cnt - 1.5)
            for key, ev in (("FF", f_ev), ("CC", c_ev), ("Q", 0.0)):
                preds: List[int] = []
                for _ in range(n_repeats):
                    score = q_scores[i] + ev + crng.gauss(0.0, 0.16)
                    preds.append(1 if score >= 0.0 else 0)
                out[key].append(preds)
        return out

    sol = _run_binary_consumer(seed + 11, 0.85)
    astra = _run_binary_consumer(seed + 22, 0.95)

    yes_diffs = [
        abs(sum(labels[j] for j in nf[i]) - sum(labels[j] for j in nc[i]))
        for i in range(n)
    ]

    return {
        "labels": labels,
        "yes_diffs": yes_diffs,
        "sol": sol,
        "astra": astra,
    }


# ---------------------------------------------------------------------------
# Helpers for accuracy & majority flip accounting
# ---------------------------------------------------------------------------

def mean_repeat_accuracy(preds: Sequence[Sequence[int]], labels: Sequence[int]) -> float:
    n = len(labels)
    total = 0.0
    for row, y in zip(preds, labels):
        total += sum(1 for p in row if p == y) / len(row)
    return total / n


def majority_flip_counts(
    preds_f: Sequence[Sequence[int]],
    preds_c: Sequence[Sequence[int]],
    labels: Sequence[int],
) -> Dict[str, int]:
    c_to_i = 0
    i_to_c = 0
    c_to_c = 0
    i_to_i = 0
    for pf, pc, y in zip(preds_f, preds_c, labels):
        mf = majority_label(pf) == y
        mc = majority_label(pc) == y
        if mf and not mc:
            c_to_i += 1
        elif not mf and mc:
            i_to_c += 1
        elif mf and mc:
            c_to_c += 1
        else:
            i_to_i += 1
    return {
        "correct_to_incorrect": c_to_i,
        "incorrect_to_correct": i_to_c,
        "correct_both": c_to_c,
        "incorrect_both": i_to_i,
    }
