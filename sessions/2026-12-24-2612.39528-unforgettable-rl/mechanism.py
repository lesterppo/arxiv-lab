"""PURL mechanism (arXiv:2612.39528): certified parameter boxes for
continual RL — parameter-interval IBP greedy cover, robust finite-horizon
certificate L(Theta) over interval-simplex MDP uncertainty, coordinate
GrowBox search, projected updates, Hoeffding confidence sets.

Claim implemented: every policy with parameters in a certified box Theta
has expected return >= L(Theta) on the old task (Thm 1), so projected
adaptation inside the intersection of certified boxes retains
J_i >= J_i^min on all previous tasks (Cor. 1), without old-task replay.

Stdlib only, deterministic, no network.
"""
import math
import random


# ---------------------------------------------------------------- MDP ----
class MDP:
    """Finite MDP. trans[s][a] = [(s', p), ...]; reward[s][a] = mean
    reward R(s,a); rho = start distribution; terminal = set of states
    with B=0 (zero-reward absorbing)."""

    def __init__(self, nS, nA, horizon, gamma, trans, reward, rho,
                 terminal=()):
        self.nS, self.nA, self.T, self.gamma = nS, nA, horizon, gamma
        self.trans, self.reward, self.rho = trans, reward, rho
        self.terminal = set(terminal)

    def q_values(self, V):
        """Q(s,a) = R(s,a) + gamma * sum p V(s') for all s,a."""
        g = self.gamma
        return [[self.reward[s][a] + g * sum(p * V[sp]
                                              for sp, p in self.trans[s][a])
                 for a in range(self.nA)] for s in range(self.nS)]

    def evaluate_actions(self, actions):
        """Exact finite-horizon return of a deterministic action per state."""
        V = [0.0] * self.nS
        g = self.gamma
        for _ in range(self.T):
            V = [0.0 if s in self.terminal else
                 self.reward[s][actions[s]] + g * sum(
                     p * V[sp] for sp, p in self.trans[s][actions[s]])
                 for s in range(self.nS)]
        return sum(self.rho[s] * V[s] for s in range(self.nS))

    def optimal(self):
        """(J_high, optimal actions at t=0 stage via backward induction).
        Actions returned are the stationary greedy actions w.r.t. the
        final-stage Q used for imitation targets; J_high is exact."""
        V = [0.0] * self.nS
        actions = [0] * self.nS
        for _ in range(self.T):
            Q = self.q_values(V)
            actions = [max(range(self.nA), key=lambda a: Q[s][a])
                       for s in range(self.nS)]
            V = [0.0 if s in self.terminal else Q[s][actions[s]]
                 for s in range(self.nS)]
        return sum(self.rho[s] * V[s] for s in range(self.nS)), actions

    def adversarial_return(self):
        """J_low: return of the min-action (worst) policy, exact DP."""
        V = [0.0] * self.nS
        for _ in range(self.T):
            Q = self.q_values(V)
            V = [0.0 if s in self.terminal else min(Q[s])
                 for s in range(self.nS)]
        return sum(self.rho[s] * V[s] for s in range(self.nS))


# ------------------------------------------------------------- policy ----
# Flat params: W1[H][nIn], b1[H], W2[nA][H], b2[nA].
def param_count(nIn, H, nA):
    return H * nIn + H + nA * H + nA


def offsets(nIn, H, nA):
    o_w1 = 0
    o_b1 = H * nIn
    o_w2 = o_b1 + H
    o_b2 = o_w2 + nA * H
    return o_w1, o_b1, o_w2, o_b2


def hidden(theta, nIn, H, nA, active):
    """active = [(input_index, value), ...]. Returns (pre, h)."""
    o_w1, o_b1, _, _ = offsets(nIn, H, nA)
    pre, h = [], []
    for j in range(H):
        v = theta[o_b1 + j]
        base = o_w1 + j * nIn
        for i, val in active:
            v += val * theta[base + i]
        pre.append(v)
        h.append(v if v > 0.0 else 0.0)
    return pre, h


def logits(theta, nIn, H, nA, active):
    _, h = hidden(theta, nIn, H, nA, active)
    _, _, o_w2, o_b2 = offsets(nIn, H, nA)
    out = []
    for a in range(nA):
        v = theta[o_b2 + a]
        base = o_w2 + a * H
        for j in range(H):
            v += theta[base + j] * h[j]
        out.append(v)
    return out


def greedy_action(theta, nIn, H, nA, active):
    lg = logits(theta, nIn, H, nA, active)
    return max(range(nA), key=lambda a: lg[a]), lg


def init_theta(rng, nIn, H, nA, scale1=0.7, scale2=0.5):
    o_w1, o_b1, o_w2, o_b2 = offsets(nIn, H, nA)
    theta = [0.0] * param_count(nIn, H, nA)
    for j in range(H):
        for i in range(nIn):
            theta[o_w1 + j * nIn + i] = rng.gauss(0.0, scale1)
    for a in range(nA):
        for j in range(H):
            theta[o_w2 + a * H + j] = rng.gauss(0.0, scale2)
    return theta


# ------------------------------------------------- interval machinery ----
def min_interval_simplex(values, lo, hi):
    """min sum p_i v_i s.t. lo<=p<=hi, sum p=1 (paper App. B greedy
    residual allocation). Raises ValueError if infeasible."""
    n = len(values)
    if n == 0 or len(lo) != n or len(hi) != n:
        raise ValueError("bad interval simplex shapes")
    slo, shi = sum(lo), sum(hi)
    if slo > 1.0 + 1e-12 or shi < 1.0 - 1e-12:
        raise ValueError("infeasible interval simplex")
    p = list(lo)
    residual = 1.0 - slo
    for i in sorted(range(n), key=lambda i: values[i]):
        if residual <= 0.0:
            break
        add = min(hi[i] - lo[i], residual)
        p[i] += add
        residual -= add
    return sum(p[i] * values[i] for i in range(n))


def _prod_lo(c_lo, c_hi, h_lo, h_hi):
    # h_lo >= 0 always (post-ReLU interval): min product simplifies.
    return c_lo * h_hi if c_lo < 0.0 else c_lo * h_lo


def hidden_intervals(lo, hi, nIn, H, nA, active):
    o_w1, o_b1, _, _ = offsets(nIn, H, nA)
    h_lo, h_hi = [], []
    for j in range(H):
        a, b = lo[o_b1 + j], hi[o_b1 + j]
        base = o_w1 + j * nIn
        for i, val in active:
            x, y = val * lo[base + i], val * hi[base + i]
            a += min(x, y)
            b += max(x, y)
        h_lo.append(max(0.0, a))
        h_hi.append(max(0.0, b))
    return h_lo, h_hi


def logit_diff_lower(lo, hi, nIn, H, nA, h_lo, h_hi, b_act, a_act):
    """Sound lower bound on logit_b - logit_a over the box (App. B:
    pairwise differences bounded directly, outward padding)."""
    _, _, o_w2, o_b2 = offsets(nIn, H, nA)
    total = lo[o_b2 + b_act] - hi[o_b2 + a_act]
    bb, ba = o_w2 + b_act * H, o_w2 + a_act * H
    for j in range(H):
        c_lo = lo[bb + j] - hi[ba + j]
        c_hi = hi[bb + j] - lo[ba + j]
        total += _prod_lo(c_lo, c_hi, h_lo[j], h_hi[j])
    return total - 1e-10 * (1.0 + abs(total))


def greedy_cover(lo, hi, nIn, H, nA, actives):
    """Per state, actions not proved strictly dominated throughout box.
    actives[s] = [(input_index, value), ...]. Ties retained."""
    # Precompute pairwise coefficient intervals once per box.
    _, _, o_w2, o_b2 = offsets(nIn, H, nA)
    pair_c = {}
    for b in range(nA):
        for a in range(nA):
            if b == a:
                continue
            bb, ba = o_w2 + b * H, o_w2 + a * H
            pair_c[(b, a)] = (
                lo[o_b2 + b] - hi[o_b2 + a],
                [lo[bb + j] - hi[ba + j] for j in range(H)])
    covers = []
    for active in actives:
        h_lo, h_hi = hidden_intervals(lo, hi, nIn, H, nA, active)
        keep = []
        for a in range(nA):
            dominated = False
            for b in range(nA):
                if b == a:
                    continue
                bias, cs = pair_c[(b, a)]
                total = bias
                for j in range(H):
                    c = cs[j]
                    total += c * h_hi[j] if c < 0.0 else c * h_lo[j]
                if total - 1e-10 * (1.0 + abs(total)) > 0.0:
                    dominated = True
                    break
            if not dominated:
                keep.append(a)
        covers.append(keep)
    return covers


# -------------------------------------------------------- certificate ----
class Uncertainty:
    """(s,a)-rectangular uncertainty: trans_unc[s][a] = [(s', plo, phi)]
    (unlisted successors have phi=0), r_lower[s][a], rho intervals."""

    def __init__(self, trans_unc, r_lower, rho_lo, rho_hi):
        self.trans_unc = trans_unc
        self.r_lower = r_lower
        self.rho_lo, self.rho_hi = rho_lo, rho_hi

    @staticmethod
    def known(mdp):
        trans_unc = [[[(sp, p, p) for sp, p in mdp.trans[s][a]]
                      for a in range(mdp.nA)] for s in range(mdp.nS)]
        return Uncertainty(trans_unc,
                           [row[:] for row in mdp.reward],
                           list(mdp.rho), list(mdp.rho))


def certificate(mdp, unc, lo, hi, nIn, H, actives):
    """L(Theta): robust backward induction, eqs. 5-7. Returns (L, cover)."""
    cover = greedy_cover(lo, hi, nIn, H, mdp.nA, actives)
    B = [0.0] * mdp.nS
    g = mdp.gamma
    for _ in range(mdp.T):
        newB = [0.0] * mdp.nS
        for s in range(mdp.nS):
            if s in mdp.terminal:
                continue
            best = None
            for a in cover[s]:
                entries = unc.trans_unc[s][a]
                if all(e[1] == e[2] for e in entries):
                    psum = sum(e[1] for e in entries)
                    q = (unc.r_lower[s][a] * psum
                         + g * sum(e[1] * B[e[0]] for e in entries))
                else:
                    vals = [unc.r_lower[s][a] + g * B[sp]
                            for sp, _, _ in entries]
                    q = min_interval_simplex(
                        vals, [e[1] for e in entries],
                        [e[2] for e in entries])
                if best is None or q < best:
                    best = q
            newB[s] = best
        B = newB
    L = min_interval_simplex(B, unc.rho_lo, unc.rho_hi)
    return L, cover


# ------------------------------------------------------------ boxes ------
def box_around(theta, halfwidths):
    return ([t - w for t, w in zip(theta, halfwidths)],
            [t + w for t, w in zip(theta, halfwidths)])


def intersect_boxes(box1, box2):
    lo = [max(a, b) for a, b in zip(box1[0], box2[0])]
    hi = [min(a, b) for a, b in zip(box1[1], box2[1])]
    return lo, hi


def project(theta, box):
    lo, hi = box
    return [min(max(t, lo[i]), hi[i]) for i, t in enumerate(theta)]


def in_box(theta, box, tol=0.0):
    lo, hi = box
    return all(lo[i] - tol <= t <= hi[i] + tol
               for i, t in enumerate(theta))


def log_volume(box):
    return sum(math.log(max(hi - lo, 1e-300))
               for lo, hi in zip(box[0], box[1]))


def grow_box(mdp, unc, theta, prev_box, j_min, nIn, H, actives,
             w0=1e-4, w_max=2.0, growth=4.0):
    """Coordinate-wise greedy GrowBox variant: starting from halfwidth w0
    (clipped to prev_box), repeatedly multiply each coordinate's
    halfwidth by `growth` (cap w_max), accepting only if the enlarged
    box re-certifies L >= j_min. Soundness rests on final certification,
    as in the paper. Returns (box, L, n_cert_calls)."""
    p = len(theta)
    half = [w0] * p
    calls = [0]

    def make_box(half):
        lo = [max(theta[i] - half[i], prev_box[0][i]) for i in range(p)]
        hi = [min(theta[i] + half[i], prev_box[1][i]) for i in range(p)]
        return lo, hi

    def cert(half):
        calls[0] += 1
        return certificate(mdp, unc, *make_box(half), nIn, H, actives)[0]

    base_L = cert([0.0] * p)
    if base_L < j_min:
        # singleton itself fails (should not happen for zeta<=1 with
        # j_min from eq. 9); return singleton, honestly.
        return (list(theta), list(theta)), base_L, calls[0]
    if cert(half) < j_min:
        half = [0.0] * p
    for i in range(p):
        while half[i] < w_max:
            trial = list(half)
            trial[i] = min(half[i] * growth if half[i] > 0 else w0, w_max)
            if trial[i] == half[i]:
                break
            if cert(trial) >= j_min:
                half = trial
            else:
                break
    box = make_box(half)
    return box, cert(half), calls[0]


def uniform_box(mdp, unc, theta, prev_box, j_min, nIn, H, actives,
                w_max=2.0, iters=40):
    """Largest uniform halfwidth (bisection) passing certification."""
    p = len(theta)

    def cert(w):
        lo = [max(theta[i] - w, prev_box[0][i]) for i in range(p)]
        hi = [min(theta[i] + w, prev_box[1][i]) for i in range(p)]
        return certificate(mdp, unc, lo, hi, nIn, H, actives)[0], (lo, hi)

    if cert(0.0)[0] < j_min:
        return (list(theta), list(theta)), cert(0.0)[0]
    lo_w, hi_w = 0.0, w_max
    if cert(hi_w)[0] >= j_min:
        return cert(hi_w)[1], cert(hi_w)[0]
    for _ in range(iters):
        mid = 0.5 * (lo_w + hi_w)
        if cert(mid)[0] >= j_min:
            lo_w = mid
        else:
            hi_w = mid
    L, box = cert(lo_w)
    return box, L


# ----------------------------------------------------------- training ----
def train_ce(theta, nIn, H, nA, examples, epochs=400, lr=0.03,
             box=None, anchor=None, l2=0.0):
    """Full-batch Adam on cross-entropy to target actions.
    examples = [(active, target_action)]. Projected onto box after every
    step if given; optional L2 pull to anchor (regularisation baseline).
    Returns new theta (input not mutated)."""
    theta = list(theta)
    p = len(theta)
    m = [0.0] * p
    v = [0.0] * p
    o_w1, o_b1, o_w2, o_b2 = offsets(nIn, H, nA)
    n = len(examples)
    for epoch in range(1, epochs + 1):
        grad = [0.0] * p
        for active, target in examples:
            pre, h = hidden(theta, nIn, H, nA, active)
            lg = []
            for a in range(nA):
                val = theta[o_b2 + a]
                base = o_w2 + a * H
                for j in range(H):
                    val += theta[base + j] * h[j]
                lg.append(val)
            mx = max(lg)
            exps = [math.exp(x - mx) for x in lg]
            z = sum(exps)
            dlogits = [exps[a] / z / n for a in range(nA)]
            dlogits[target] -= 1.0 / n
            dh = [0.0] * H
            for a in range(nA):
                grad[o_b2 + a] += dlogits[a]
                base = o_w2 + a * H
                for j in range(H):
                    grad[base + j] += dlogits[a] * h[j]
                    dh[j] += dlogits[a] * theta[base + j]
            for j in range(H):
                if pre[j] <= 0.0:
                    continue
                grad[o_b1 + j] += dh[j]
                base = o_w1 + j * nIn
                for i, val in active:
                    grad[base + i] += dh[j] * val
        if anchor is not None and l2 > 0.0:
            for i in range(p):
                grad[i] += l2 * (theta[i] - anchor[i])
        b1c = 1.0 - 0.9 ** epoch
        b2c = 1.0 - 0.999 ** epoch
        for i in range(p):
            m[i] = 0.9 * m[i] + 0.1 * grad[i]
            v[i] = 0.999 * v[i] + 0.001 * grad[i] * grad[i]
            theta[i] -= lr * (m[i] / b1c) / (math.sqrt(v[i] / b2c) + 1e-8)
        if box is not None:
            theta = project(theta, box)
    return theta


# ------------------------------------------------------ confidence set ---
def hoeffding_eps(n, m_intervals, delta, value_range=1.0):
    return value_range * math.sqrt(
        math.log(2.0 * m_intervals / delta) / (2.0 * n))


def _binomial(rng, n, p):
    if hasattr(rng, "binomialvariate"):
        return rng.binomialvariate(n, p)
    return sum(1 for _ in range(n) if rng.random() < p)


def sample_counts(rng, mdp, n_per_sa):
    """counts[s][a] = {s': count} from n_per_sa draws per (s,a)."""
    counts = []
    for s in range(mdp.nS):
        row = []
        for a in range(mdp.nA):
            entries = mdp.trans[s][a]
            c = {}
            remaining, remaining_p = n_per_sa, 1.0
            for k, (sp, p) in enumerate(entries):
                if k == len(entries) - 1:
                    c[sp] = remaining
                else:
                    cnt = _binomial(rng, remaining,
                                    min(1.0, p / remaining_p))
                    c[sp] = cnt
                    remaining -= cnt
                    remaining_p -= p
            row.append(c)
        counts.append(row)
    return counts


def confidence_uncertainty(mdp, counts, n_per_sa, delta,
                           reward_means=None, reward_range=1.8):
    """Hoeffding (s,a)-rectangular confidence set with union bound over
    all transition intervals + reward bounds. Dense over successors."""
    m_intervals = mdp.nS * mdp.nA * mdp.nS + mdp.nS * mdp.nA
    eps = hoeffding_eps(n_per_sa, m_intervals, delta)
    eps_r = hoeffding_eps(n_per_sa, m_intervals, delta, reward_range)
    trans_unc, r_lower = [], []
    for s in range(mdp.nS):
        trow, rrow = [], []
        for a in range(mdp.nA):
            entries = []
            for sp in range(mdp.nS):
                phat = counts[s][a].get(sp, 0) / n_per_sa
                entries.append((sp, max(0.0, phat - eps),
                                min(1.0, phat + eps)))
            trow.append(entries)
            mean = (reward_means[s][a] if reward_means is not None
                    else mdp.reward[s][a])
            rrow.append(mean - eps_r)
        trans_unc.append(trow)
        r_lower.append(rrow)
    return Uncertainty(trans_unc, r_lower, list(mdp.rho), list(mdp.rho)), eps


def scaled(j, j_low, j_high):
    if j_high <= j_low:
        return 0.0
    return (j - j_low) / (j_high - j_low)


def metrics(scaled_returns):
    """scaled_returns[j][i] = scaled return on task i after stage j
    (j,i 0-based, defined for i<=j; use None otherwise). Returns
    (AP, AIP, AF) per paper eq. 12."""
    K = len(scaled_returns)
    ap = sum(scaled_returns[K - 1][i] for i in range(K)) / K
    aip = sum(sum(scaled_returns[j][i] for i in range(j + 1)) / (j + 1)
              for j in range(K)) / K
    if K < 2:
        return ap, aip, 0.0
    af = sum(max(scaled_returns[k][i] for k in range(i, K))
             - scaled_returns[K - 1][i] for i in range(K - 1)) / (K - 1)
    return ap, aip, af
