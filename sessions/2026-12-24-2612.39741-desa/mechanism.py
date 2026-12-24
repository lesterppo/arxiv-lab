"""DESA delivered-energy spectral allocation (arXiv:2612.39741).

Claim implemented: spectral (TSV-style) merging implicitly allocates
delivered energy in proportion to each expert's retained spectral energy
e_i (supply-determined allocation); DESA replaces that split with an
explicit allocation u_i = e_i^{1-beta} projected under retention floors
t_i >= phi_i alpha_i M (generalized-KL projection, closed form
t_i = max(phi_i alpha_i M, lambda u_i), computed by CLAMPRENORM), then
realises it by block-wise singular-value rescaling
s_alloc_a = sqrt(t_{block(a)} / e_{block(a)}) s_a plus a global
renormalisation restoring ||s_alloc||_2 = ||s||_2, all inside the shared
orthogonal spectral frame Utilde = U Gu^{-1/2}, Vtilde = Gv^{-1/2} V.

Stdlib only. Matrices are list-of-rows of floats.
"""

import math

__all__ = [
    "allocate",
    "clamp_renorm",
    "rescale_blocks",
    "desa_merge",
    "truncated_svd",
    "jacobi_eigh",
    "frobenius_norm",
    "matmul",
    "transpose",
]


# ---------------------------------------------------------------- matrices
def transpose(a):
    return [list(col) for col in zip(*a)] if a else []


def matmul(a, b):
    bt = transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def frobenius_norm(a):
    return math.sqrt(sum(x * x for row in a for x in row))


def _check_matrix(a, name):
    if not a or not a[0]:
        raise ValueError(f"{name}: empty matrix")
    n = len(a[0])
    for row in a:
        if len(row) != n:
            raise ValueError(f"{name}: ragged matrix")
        for x in row:
            if not math.isfinite(x):
                raise ValueError(f"{name}: non-finite entry")


def jacobi_eigh(a, tol=1e-14, max_sweeps=100):
    """Eigendecomposition of a symmetric matrix by cyclic Jacobi rotations.

    Returns (eigenvalues, eigenvectors) with eigenvalues descending;
    eigenvectors[j] is the unit eigenvector (list) for eigenvalues[j].
    """
    _check_matrix(a, "jacobi_eigh")
    n = len(a)
    if any(len(row) != n for row in a):
        raise ValueError("jacobi_eigh: matrix must be square")
    m = [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    scale = max(1.0, frobenius_norm(m))
    for _ in range(max_sweeps):
        off = math.sqrt(sum(m[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off <= tol * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = m[p][q]
                if abs(apq) <= 1e-300:
                    continue
                # rotation that annihilates m[p][q] (Numerical Recipes form)
                theta = (m[q][q] - m[p][p]) / (2.0 * apq)
                t = math.copysign(1.0, theta) / (abs(theta)
                                                 + math.sqrt(theta * theta + 1.0)) \
                    if theta != 0.0 else 1.0
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                for k in range(n):
                    mkp, mkq = m[k][p], m[k][q]
                    m[k][p] = c * mkp - s * mkq
                    m[k][q] = s * mkp + c * mkq
                for k in range(n):
                    mpk, mqk = m[p][k], m[q][k]
                    m[p][k] = c * mpk - s * mqk
                    m[q][k] = s * mpk + c * mqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    order = sorted(range(n), key=lambda j: -m[j][j])
    values = [m[j][j] for j in order]
    vectors = [[v[i][j] for i in range(n)] for j in order]
    return values, vectors


def truncated_svd(a, k):
    """Rank-k truncated SVD A ~= U diag(sigma) V (V is k x n, rows orthonormal).

    Via eigendecomposition of A^T A. Components with sigma <= 1e-8 *
    sigma_max are dropped (Gram-based SVD noise floor) (block may shrink below k; documented).
    Returns (U as m x r rows, sigma list length r, V as r x n rows).
    """
    _check_matrix(a, "truncated_svd")
    if k < 1:
        raise ValueError("truncated_svd: k must be >= 1")
    m, n = len(a), len(a[0])
    gram = matmul(transpose(a), a)
    values, vectors = jacobi_eigh(gram)
    sigma_all = [math.sqrt(max(val, 0.0)) for val in values]
    smax = sigma_all[0] if sigma_all else 0.0
    r = 0
    while r < min(k, n) and sigma_all[r] > 1e-8 * max(smax, 1e-300):
        r += 1
    sigma = sigma_all[:r]
    v_rows = vectors[:r]                       # each length n
    # U columns u_j = A v_j / sigma_j
    u_cols = []
    for j in range(r):
        col = [sum(a[i][t] * v_rows[j][t] for t in range(n)) / sigma[j]
               for i in range(m)]
        u_cols.append(col)
    u = [[u_cols[j][i] for j in range(r)] for i in range(m)] if r else [[] for _ in range(m)]
    return u, sigma, [list(row) for row in v_rows]


def _inv_sqrt_psd(gram):
    """Inverse square root of a PSD matrix; eigenvalues floored at
    1e-12 * lambda_max (documented divergence for singular Gram)."""
    values, vectors = jacobi_eigh(gram)
    n = len(gram)
    lmax = max(values[0], 0.0) if values else 0.0
    floor = 1e-12 * lmax if lmax > 0 else 1e-300
    out = [[0.0] * n for _ in range(n)]
    for val, vec in zip(values, vectors):
        w = 1.0 / math.sqrt(max(val, floor))
        for i in range(n):
            vi = vec[i] * w
            row = out[i]
            for j in range(n):
                row[j] += vi * vec[j]
    return out, values


# ---------------------------------------------------------------- allocation
def _validate_e_beta_phi(e, beta, phi):
    if not e:
        raise ValueError("allocate: e must be non-empty")
    for x in e:
        if not math.isfinite(x) or x <= 0.0:
            raise ValueError("allocate: every e_i must be finite and > 0")
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError("allocate: beta must be finite and >= 0")
    if phi is None:
        phi = [0.0] * len(e)
    if len(phi) != len(e):
        raise ValueError("allocate: phi length must match e")
    for p in phi:
        if not math.isfinite(p) or p < 0.0 or p >= 1.0:
            raise ValueError("allocate: every phi_i must be in [0, 1)")
    return list(phi)


def clamp_renorm(u, floorfrac):
    """Algorithm 2 (CLAMPRENORM): t_i >= floorfrac_i * M, sum t = M = sum u,
    remaining mass proportional to u over unclamped experts.

    Returns (t, iterations, clamped_set). Requires u_i > 0,
    floorfrac_i in [0, 1), sum floorfrac < 1.
    """
    if not u:
        raise ValueError("clamp_renorm: u must be non-empty")
    if len(floorfrac) != len(u):
        raise ValueError("clamp_renorm: length mismatch")
    for x in u:
        if not math.isfinite(x) or x <= 0.0:
            raise ValueError("clamp_renorm: every u_i must be finite and > 0")
    for f in floorfrac:
        if not math.isfinite(f) or f < 0.0 or f >= 1.0:
            raise ValueError("clamp_renorm: floorfrac_i must be in [0, 1)")
    if sum(floorfrac) >= 1.0:
        raise ValueError("clamp_renorm: sum floorfrac must be < 1")
    n = len(u)
    mass = sum(u)
    floors = [f * mass for f in floorfrac]
    t = list(u)
    active = [True] * n
    clamped = set()
    iterations = 0
    while True:
        iterations += 1
        viol = [i for i in range(n) if active[i] and t[i] < floors[i]]
        if not viol:
            break
        for i in viol:
            t[i] = floors[i]
            active[i] = False
            clamped.add(i)
        if not any(active):
            break
        remaining = mass - sum(t[i] for i in range(n) if not active[i])
        z = sum(u[i] for i in range(n) if active[i])
        for i in range(n):
            if active[i]:
                t[i] = remaining * u[i] / z
        if iterations > n + 1:  # paper: terminates in at most N iterations
            raise RuntimeError("clamp_renorm: failed to terminate")
    return t, iterations, clamped


def allocate(e, beta, phi=None):
    """DESA expert-level allocation (Eqs. 2, 3, 5, 6).

    Returns dict with alpha (TSV shares), u, M, floorfrac, t (target
    budgets, sum = M), shares (t / M), iterations, clamped.
    Shares are computed in a shifted log domain so extreme e / beta do
    not overflow; t is in the paper's units (sum M) whenever M is finite.
    """
    phi = _validate_e_beta_phi(e, beta, phi)
    total_e = sum(e)
    alpha = [x / total_e for x in e]
    floorfrac = [phi[i] * alpha[i] for i in range(len(e))]
    if sum(floorfrac) >= 1.0:
        raise ValueError("allocate: sum phi_i alpha_i must be < 1")
    logu = [(1.0 - beta) * math.log(x) for x in e]
    shift = max(logu)
    u_scaled = [math.exp(x - shift) for x in logu]
    t_scaled, iterations, clamped = clamp_renorm(u_scaled, floorfrac)
    mass_scaled = sum(u_scaled)
    shares = [x / mass_scaled for x in t_scaled]
    if shift < 700.0:
        mass = math.exp(shift) * mass_scaled
        u = [math.exp(x) for x in logu]
        t = [s * mass for s in shares]
    else:  # M overflows float64; t reported in scaled units (shares exact)
        mass = float("inf")
        u = u_scaled
        t = t_scaled
    return {
        "alpha": alpha, "u": u, "M": mass, "floorfrac": floorfrac,
        "t": t, "shares": shares, "iterations": iterations,
        "clamped": sorted(clamped),
    }


def rescale_blocks(s, blocks, t, e):
    """Eq. 7 + global renormalisation.

    s: pooled singular values; blocks: expert index per atom;
    t: target budgets; e: retained energies. Returns dict with
    s_alloc_pre (block energy = t_i), gamma, s_alloc (renormalised,
    ||s_alloc||_2 = ||s||_2), rho per expert.
    """
    if not s or len(s) != len(blocks):
        raise ValueError("rescale_blocks: s/blocks length mismatch or empty")
    if len(t) != len(e) or not e:
        raise ValueError("rescale_blocks: t/e length mismatch or empty")
    for x in s:
        if not math.isfinite(x) or x < 0.0:
            raise ValueError("rescale_blocks: singular values must be >= 0")
    for x in e:
        if not math.isfinite(x) or x <= 0.0:
            raise ValueError("rescale_blocks: every e_i must be > 0")
    for x in t:
        if not math.isfinite(x) or x < 0.0:
            raise ValueError("rescale_blocks: every t_i must be >= 0")
    for b in blocks:
        if not isinstance(b, int) or b < 0 or b >= len(e):
            raise ValueError("rescale_blocks: block index out of range")
    rho = [math.sqrt(t[i] / e[i]) for i in range(len(e))]
    pre = [rho[blocks[a]] * s[a] for a in range(len(s))]
    norm_s = math.sqrt(sum(x * x for x in s))
    norm_pre = math.sqrt(sum(x * x for x in pre))
    if norm_pre == 0.0:
        raise ValueError("rescale_blocks: zero allocated norm")
    gamma = norm_s / norm_pre
    return {
        "s_alloc_pre": pre, "gamma": gamma,
        "s_alloc": [gamma * x for x in pre], "rho": rho,
        "norm_s": norm_s, "norm_pre": norm_pre,
    }


# ---------------------------------------------------------------- full operator
def desa_merge(deltas, k, beta, phi=None, s_c=1.0):
    """Algorithm 1 end to end on one weight tensor.

    deltas: list of N task-vector matrices (same shape). Returns
    (Delta, info) where theta_merge = theta_0 + s_c * Delta and info
    carries e, alpha, t, shares, s, s_alloc, gamma, frames' orthonormality
    errors, per-expert delivered energies ||c_i||_F^2, and block sizes.
    """
    if not deltas:
        raise ValueError("desa_merge: need at least one expert")
    if not math.isfinite(s_c):
        raise ValueError("desa_merge: s_c must be finite")
    m, n = len(deltas[0]), len(deltas[0][0]) if deltas[0] else 0
    for d in deltas:
        _check_matrix(d, "desa_merge delta")
        if len(d) != m or len(d[0]) != n:
            raise ValueError("desa_merge: all deltas must share shape")
    if phi is None:
        phi = [0.0] * len(deltas)
    if len(phi) != len(deltas):
        raise ValueError("desa_merge: phi length must match experts")

    us, vs, s, blocks = [], [], [], []
    for i, d in enumerate(deltas):
        u_i, sigma_i, v_i = truncated_svd(d, k)
        if not sigma_i:
            raise ValueError(f"desa_merge: expert {i} has zero retained energy")
        us.append(u_i)
        vs.append(v_i)
        s.extend(sigma_i)
        blocks.extend([i] * len(sigma_i))
    r = len(s)
    # pooled U (m x r), V (r x n)
    pooled_u = []
    for row in range(m):
        pooled_row = []
        for u_i in us:
            pooled_row.extend(u_i[row])
        pooled_u.append(pooled_row)
    pooled_v = [row for v_i in vs for row in v_i]

    gu = matmul(transpose(pooled_u), pooled_u)
    gv = matmul(pooled_v, transpose(pooled_v))
    gu_inv_sqrt, gu_vals = _inv_sqrt_psd(gu)
    gv_inv_sqrt, gv_vals = _inv_sqrt_psd(gv)
    utilde = matmul(pooled_u, gu_inv_sqrt)
    vtilde = matmul(gv_inv_sqrt, pooled_v)

    e = [0.0] * len(deltas)
    for a, b in enumerate(blocks):
        e[b] += s[a] * s[a]
    alloc = allocate(e, beta, phi)
    resc = rescale_blocks(s, blocks, alloc["t"], e)
    s_alloc = resc["s_alloc"]

    # Delta = Utilde diag(s_alloc) Vtilde
    scaled_u = [[utilde[i][a] * s_alloc[a] for a in range(r)] for i in range(m)]
    delta = matmul(scaled_u, vtilde)

    # per-expert delivered energy ||c_i||_F^2, c_i from block atoms only
    delivered = []
    for i in range(len(deltas)):
        idx = [a for a, b in enumerate(blocks) if b == i]
        sub_u = [[utilde[row][a] * s_alloc[a] for a in idx] for row in range(m)]
        sub_v = [vtilde[a] for a in idx]
        delivered.append(frobenius_norm(matmul(sub_u, sub_v)) ** 2)

    def ortho_err_left(frame):  # ||F^T F - I||_F
        g = matmul(transpose(frame), frame)
        return math.sqrt(sum((g[i][j] - (1.0 if i == j else 0.0)) ** 2
                             for i in range(len(g)) for j in range(len(g))))

    def ortho_err_right(frame):  # ||F F^T - I||_F
        g = matmul(frame, transpose(frame))
        return math.sqrt(sum((g[i][j] - (1.0 if i == j else 0.0)) ** 2
                             for i in range(len(g)) for j in range(len(g))))

    info = {
        "e": e, "alpha": alloc["alpha"], "t": alloc["t"],
        "shares": alloc["shares"], "M": alloc["M"],
        "clamped": alloc["clamped"], "iterations": alloc["iterations"],
        "s": s, "blocks": blocks, "s_alloc": s_alloc,
        "s_alloc_pre": resc["s_alloc_pre"], "gamma": resc["gamma"],
        "rho": resc["rho"], "delivered_energy": delivered,
        "delta_frobenius": frobenius_norm(delta),
        "norm_s": resc["norm_s"], "norm_pre": resc["norm_pre"],
        "ortho_err_u": ortho_err_left(utilde),
        "ortho_err_v": ortho_err_right(vtilde),
        "gu_min_eig": min(gu_vals), "gv_min_eig": min(gv_vals),
        "block_sizes": [blocks.count(i) for i in range(len(deltas))],
        "s_c": s_c,
    }
    return delta, info
