"""Exact PACT (arXiv:2612.41297) with Fraction arithmetic.

Implements Algorithm 1 (selection + minimax payments + completion),
Algorithm 2 (earliest qualifying subset), Lemma 4 (payment update),
Lemma 5 (tau), plus an independent seq-Phragmen and a brute-force
IPSC checker (Definition 2). Deterministic tie-breaking throughout
(the paper allows arbitrary choices).

Ballots: list of dicts candidate -> rank level (lower = better) for
approved candidates; unapproved candidates rank below all approved.
Feasibility: oracle extendable(W) -> bool (W in F*), counted.
"""
from fractions import Fraction
from itertools import combinations

INF = None  # sentinel for +infinity in levels


def eligible(ballots, c, P, candidates):
    """Eligible_c(P): approves c, strictly prefers nothing outside P to c."""
    out = []
    outside = [x for x in candidates if x not in P]
    for i, ranks in enumerate(ballots):
        if c not in ranks:
            continue
        if all(ranks.get(x, 10 ** 9) >= ranks[c] for x in outside):
            out.append(i)
    return out


class PACT:
    def __init__(self, candidates, ballots, extendable):
        self.C = list(candidates)
        self.ballots = ballots
        self.n = len(ballots)
        self.extendable = extendable
        self.oracle_calls = 0
        self.alphas = [Fraction(0), INF]          # timeline boundaries
        self.ell = [[Fraction(0)] for _ in range(self.n)]  # ell[i][q]
        self.W = []
        self.chains = []  # per purchase: (candidate, [(P tuple, level), ...])
        self._avail_cache = {}

    # -- feasibility -------------------------------------------------
    def available(self, W):
        # computed once per partial outcome (paper's oracle bound)
        key = frozenset(W)
        if key in self._avail_cache:
            return list(self._avail_cache[key])
        out = []
        for c in self.C:
            if c in W:
                continue
            self.oracle_calls += 1
            if self.extendable(frozenset(W) | {c}):
                out.append(c)
        self._avail_cache[key] = tuple(out)
        return out

    # -- Lemma 5: tau(S) ---------------------------------------------
    def tau(self, S):
        if not S:
            return INF
        s = len(S)
        for q in range(len(self.alphas) - 2, -1, -1):
            lo, hi = self.alphas[q], self.alphas[q + 1]
            ell_sum = sum(self.ell[i][q] for i in S)
            t = Fraction(self.n * (1 + ell_sum), s)
            if t <= lo:
                continue
            if hi is INF or t < hi:
                return t
            return hi
        return Fraction(0)  # unreachable: t>0=alphas[0]

    def H(self, P, avail):
        vals = []
        for c in P:
            if c not in avail:
                continue
            t = self.tau(eligible(self.ballots, c, P, self.C))
            if t is INF:
                return INF
            vals.append(t)
        return max(vals) if vals else INF

    # -- Algorithm 2 ---------------------------------------------------
    def earliest_qualifying(self, E, avail):
        P = set(E)
        best, best_h = None, INF
        while P & set(avail):
            h = self.H(P, avail)
            if h is not INF and (best_h is INF or h < best_h):
                best, best_h = set(P), h
            # delete an available c attaining H(P)
            cands = [c for c in P if c in avail]
            if h is INF:
                # some available c has tau = inf = H(P); delete the first
                delete = min(c for c in cands
                             if self.tau(eligible(self.ballots, c, P, self.C)) is INF)
            else:
                delete = min(c for c in cands
                             if self.tau(eligible(self.ballots, c, P, self.C)) == h)
            P.discard(delete)
        return best, best_h

    def refinement_chain(self, avail):
        P, h = self.earliest_qualifying(set(self.C), avail)
        if P is None:
            return None
        chain = [(frozenset(P), h)]
        while True:
            options = []
            for c in sorted(P):
                sub = P - {c}
                if not (sub & set(avail)):
                    continue
                Q, hq = self.earliest_qualifying(sub, avail)
                if Q is not None:
                    options.append((max(hq, chain[-1][1]), tuple(sorted(Q)), Q))
            if not options:
                break
            options.sort(key=lambda t: (t[0], t[1]))
            h_next, _, Q = options[0]
            chain.append((frozenset(Q), h_next))
            P = Q
        return chain

    # -- Lemma 4 payment update on one interval ------------------------
    @staticmethod
    def minimax_z(ells):
        """z solving sum max(z-ell_i,0)=1 (Lemma 4 tentative-set method)."""
        T = list(ells)
        while True:
            z = (1 + sum(T)) / len(T)
            over = [e for e in T if e > z]
            if not over:
                return z
            top = max(T)
            T = [e for e in T if e < top]

    def purchase(self, c, chain):
        # merge timeline boundaries with chain levels
        levels = sorted({h for _, h in chain})
        bounds = sorted({a for a in self.alphas if a is not INF} | set(levels))
        new_alphas = bounds + [INF]
        # copy ell into new intervals from the old interval containing alpha
        def old_q(alpha):
            q = 0
            for idx in range(len(self.alphas) - 1):
                lo, hi = self.alphas[idx], self.alphas[idx + 1]
                if lo <= alpha and (hi is INF or alpha < hi):
                    q = idx
            return q
        new_ell = [[self.ell[i][old_q(a)] for a in bounds]
                   for i in range(self.n)]
        self.alphas, self.ell = new_alphas, new_ell
        # apply payments per interval at/after h1
        for q, alpha in enumerate(bounds):
            if alpha < chain[0][1]:
                continue
            P = [P for P, h in chain if h <= alpha][-1]
            S = eligible(self.ballots, c, set(P), self.C)
            if not S:
                continue
            z = self.minimax_z([self.ell[i][q] for i in S])
            for i in S:
                if z > self.ell[i][q]:
                    self.ell[i][q] = z
        self.W.append(c)
        self.chains.append((c, [(tuple(sorted(P)), h) for P, h in chain]))

    def run(self):
        while True:
            avail = self.available(self.W)
            approved_avail = [c for c in avail
                              if any(c in b for b in self.ballots)]
            if not approved_avail:
                break
            chain = self.refinement_chain(avail)
            if chain is None:
                break
            final_avail = [c for c in chain[-1][0] if c in avail]
            assert len(final_avail) == 1, f"final set {chain[-1][0]} avail {avail}"
            self.purchase(final_avail[0], chain)
        # completion: add available candidates, no payments
        while True:
            avail = self.available(self.W)
            if not avail:
                break
            self.W.append(min(avail))
        return list(self.W)


def seq_phragmen(candidates, ballots, k):
    """Independent seq-Phragmen for approval ballots (committee size k).
    Loads start 0; each seat goes to the candidate minimizing the
    resulting maximum load z with sum_{supporters} max(z-load_i,0)=1."""
    loads = [Fraction(0)] * len(ballots)
    chosen = []
    for _ in range(k):
        best = None
        for c in candidates:
            if c in chosen:
                continue
            S = [i for i, b in enumerate(ballots) if c in b]
            if not S:
                z = INF
            else:
                z = PACT.minimax_z([loads[i] for i in S])
            key = (z is INF, z if z is not INF else Fraction(0), c)
            if best is None or key < best[0]:
                best = (key, c, S, z)
        _, c, S, z = best
        chosen.append(c)
        if z is not INF:
            for i in S:
                if z > loads[i]:
                    loads[i] = z
    return chosen


def ipsc_violations(candidates, ballots, W, extendable):
    """Brute-force Definition 2. Returns list of violating (S,X)."""
    n = len(ballots)
    W = set(W)
    violations = []
    voters = list(range(n))
    for r in range(1, n + 1):
        for S in combinations(voters, r):
            common = set(candidates)
            for i in S:
                common &= set(ballots[i])
            if not common:
                continue
            for xr in range(1, len(common) + 1):
                for X in combinations(sorted(common), xr):
                    X = set(X)
                    # solid: every i in S weakly prefers X to C\X
                    solid = True
                    for i in S:
                        worst_x = max(ballots[i][x] for x in X)
                        for y in candidates:
                            if y not in X and ballots[i].get(y, 10 ** 9) < worst_x:
                                solid = False
                                break
                        if not solid:
                            break
                    if not solid:
                        continue
                    periph = {c for c in candidates
                              if any(ballots[i].get(c, 10 ** 9) <= ballots[i][x]
                                     for i in S for x in X)}
                    reps = W & periph
                    p = len(reps)
                    bound = Fraction((p + 1) * (n - len(S)), len(S))
                    # exists T subset W, |T|<=bound, blocking every c in X\W
                    blocked = False
                    wlist = sorted(W)
                    for tr in range(0, len(wlist) + 1):
                        if tr > bound:
                            break
                        for T in combinations(wlist, tr):
                            if all(not extendable(frozenset(T) | reps | {c})
                                   for c in X - W):
                                blocked = True
                                break
                        if blocked:
                            break
                    if not blocked:
                        violations.append((S, tuple(sorted(X))))
    return violations
