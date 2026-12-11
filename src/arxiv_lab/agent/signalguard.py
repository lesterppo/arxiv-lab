"""SignalGuard multiplicity ledger (arXiv:2612.15333).

Claim implemented: LLM data agents that test many subgroup hypotheses lose
count of their tests (multiplicity amnesia) and report noise; a ledger that
counts every hypothesis the database evaluates and certifies findings against
the correlation-adjusted breadth of the search cuts spurious reports while
recovering more planted signals than an over-correcting statistician prompt.

This module is the reusable core: an append-only hypothesis ledger, the
Li & Ji (2005) effective-number-of-tests estimator from correlation-matrix
eigenvalues, Bonferroni/BH procedures, and certification of recorded tests
against alpha / m_eff. Pure stdlib.
"""
import math


class HypothesisLedger:
    """Append-only record of every hypothesis a database/agent evaluates.

    The point is that the count cannot be forgotten or edited down after
    seeing results: certification reads the ledger, not the agent's memory.
    """

    def __init__(self):
        self._tests = []  # list of (hypothesis_id, p_value)

    def record(self, hypothesis_id, p_value):
        if not (0.0 <= p_value <= 1.0):
            raise ValueError(f"p_value out of range: {p_value}")
        self._tests.append((str(hypothesis_id), float(p_value)))
        return len(self._tests)

    @property
    def count(self):
        return len(self._tests)

    @property
    def tests(self):
        return list(self._tests)

    def p_values(self):
        return [p for _, p in self._tests]


def effective_tests_liji(eigenvalues):
    """Li & Ji (2005) effective number of independent tests.

    m_eff = sum_i [ I(lambda_i >= 1) + (lambda_i - floor(lambda_i)) ]
    over eigenvalues of the test-statistic correlation matrix. Equals m for
    independent tests and shrinks as tests correlate (nested subgroups).
    """
    total = 0.0
    for lam in eigenvalues:
        lam = max(0.0, float(lam))
        total += (1.0 if lam >= 1.0 else 0.0) + (lam - math.floor(lam))
    return total


def bonferroni_threshold(m, alpha=0.05):
    if m <= 0:
        raise ValueError("m must be positive")
    return alpha / m


def bh_reject(p_values, q=0.05):
    """Benjamini-Hochberg: returns boolean list aligned with input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    reject = [False] * m
    cutoff = -1
    for rank, idx in enumerate(order, start=1):
        if p_values[idx] <= q * rank / m:
            cutoff = rank
    for rank, idx in enumerate(order, start=1):
        if rank <= cutoff:
            reject[idx] = True
    return reject


def certify(ledger, eigenvalues=None, alpha=0.05):
    """Certify ledger tests against correlation-adjusted breadth.

    Returns dict with m (raw count), m_eff (Li-Ji if eigenvalues given else
    m), threshold alpha/m_eff, and certified hypothesis ids. Because the
    ledger is append-only and complete, an agent cannot certify against a
    remembered subset of its search.
    """
    m = ledger.count
    if m == 0:
        return dict(m=0, m_eff=0.0, threshold=alpha, certified=[])
    m_eff = effective_tests_liji(eigenvalues) if eigenvalues else float(m)
    m_eff = min(max(m_eff, 1.0), float(m))
    thr = alpha / m_eff
    certified = [hid for hid, p in ledger.tests if p < thr]
    return dict(m=m, m_eff=m_eff, threshold=thr, certified=certified)


def fisher_exact_greater(a, b, c, d):
    """One-sided Fisher exact p for [[a,b],[c,d]] (hypergeometric tail)."""
    n = a + b + c + d
    row1, col1 = a + b, a + c
    def logpmf(x):
        return (math.lgamma(col1 + 1) - math.lgamma(x + 1)
                - math.lgamma(col1 - x + 1)
                + math.lgamma(n - col1 + 1) - math.lgamma(row1 - x + 1)
                - math.lgamma(n - col1 - row1 + x + 1)
                - (math.lgamma(n + 1) - math.lgamma(row1 + 1)
                   - math.lgamma(n - row1 + 1)))
    hi = min(row1, col1)
    return min(1.0, sum(math.exp(logpmf(x)) for x in range(a, hi + 1)))
