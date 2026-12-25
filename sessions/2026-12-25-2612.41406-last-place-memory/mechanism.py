"""Last-place memory rule with prepaid loss account -- arXiv:2612.41406.

Claim implemented: a stored record is placed in a clean context only
after every memory-free attempt has failed the verifier, the last
attempt is kept only if it passes, and every extra-attempt source is
admitted by a prepaid account whose budget covers cost cap + reserve
(a = 1 + M, worst-case harm) until assessment; then an accepted
solution is never replaced (Prop. 1), an oracle selector between retry
and record gains at most one attempt cost per failed issue apart from
false acceptances (Thm. 3), and the cumulative net loss of paid
attempts stays within budget in every run, N_t >= -B - Z_t with Z_t
the uncovered loss from assumption violations (Thm. 7).

Pure stdlib, deterministic, no network. Rewards are in solved issues:
1 correct, 0 incorrect-and-flagged, -L incorrect-and-accepted (worst
case -M, M >= L). Account steps follow Table A1 of the paper exactly.
"""

import math

_EPS = 1e-12


def _finite(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) \
            or not math.isfinite(x):
        raise ValueError("%s must be a finite number, got %r" % (name, x))
    return float(x)


def _nonneg(x, name):
    x = _finite(x, name)
    if x < 0.0:
        raise ValueError("%s must be >= 0, got %r" % (name, x))
    return x


def _prob(x, name):
    x = _finite(x, name)
    if x < 0.0 or x > 1.0:
        raise ValueError("%s must be in [0, 1], got %r" % (name, x))
    return x


def reserve(worst_harm):
    """Reserve a = 1 + M: worst-case harm plus a correct solution replaced."""
    return 1.0 + _nonneg(worst_harm, "worst_harm")


def solution_reward(correct, accepted, penalty=1.0, harm=None):
    """Reward of a solution: 1 correct; 0 incorrect flagged failed;
    -harm (default penalty L) incorrect accepted."""
    penalty = _nonneg(penalty, "penalty")
    if correct:
        return 1.0
    if not accepted:
        return 0.0
    return -(_nonneg(harm, "harm") if harm is not None else penalty)


class PrepaidAccount:
    """One source's prepaid loss account (paper §2.5, Table A1).

    State: available balance U (starts at budget B), cumulative net
    gain N of paid attempts (relative to replaced solutions, net of
    costs), uncovered loss Z. Invariant at all times (Lemma 1):
    U >= 0, hold T >= 0, U + T = B + N + Z, hence N >= -B - Z.
    """

    def __init__(self, budget):
        self.budget = _nonneg(budget, "budget")
        self.U = self.budget
        self.N = 0.0
        self.Z = 0.0
        self._open = {}      # attempt id -> (cost cap c, reserve a)
        self._pending = {}   # attempt id -> [true d, current credit ell]
        self._next_id = 0
        self.started = 0
        self.refused = 0

    # -- admission ----------------------------------------------------
    def admits(self, cost_cap, reserve_a):
        c = _nonneg(cost_cap, "cost_cap")
        a = _nonneg(reserve_a, "reserve")
        return self.U + _EPS >= c + a

    def try_start(self, cost_cap, reserve_a):
        """Start an attempt iff U covers c + a; deduct c + a.

        Returns an attempt id, or None when suspended (U < c + a)."""
        c = _nonneg(cost_cap, "cost_cap")
        a = _nonneg(reserve_a, "reserve")
        if self.U + _EPS < c + a:
            self.refused += 1
            return None
        self.U -= c + a
        if self.U < 0.0:
            self.U = 0.0  # only reachable within _EPS of exact funding
        aid = self._next_id
        self._next_id += 1
        self._open[aid] = (c, a)
        self.started += 1
        return aid

    # -- end of attempt -----------------------------------------------
    def end_attempt(self, aid, cost, returned, reward_diff=None):
        """End an open attempt. Refunds unspent cost (c-e)+ and, if not
        returned, the reserve a. A returned attempt enters pending
        assessment with credit ell = -a (worst case) until assessed;
        reward_diff d is its true reward minus the replaced reward."""
        if aid not in self._open:
            raise ValueError("attempt %r is not open" % (aid,))
        e = _nonneg(cost, "cost")
        if returned and reward_diff is None:
            raise ValueError("returned attempt needs reward_diff")
        c, a = self._open.pop(aid)
        self.U += max(c - e, 0.0)
        self.Z += max(e - c, 0.0)
        if returned:
            if reward_diff is None:
                raise ValueError("returned attempt needs reward_diff")
            d = _finite(reward_diff, "reward_diff")
            self.N += d - e
            self.Z += max(-a - d, 0.0)
            self._pending[aid] = [d, -a]
        else:
            self.U += a
            self.N -= e
        return aid

    # -- assessment -----------------------------------------------------
    def assess(self, aid, credit):
        """Replace pending credit ell by ell' (paper: U += ell' - ell,
        never lowering U below 0, so a downward revision is capped at
        ell' >= ell - U). Credit above the true d adds to Z; a later
        downward correction removes it again. Returns applied ell'."""
        if aid not in self._pending:
            raise ValueError("attempt %r is not pending assessment" % (aid,))
        ell_new = _finite(credit, "credit")
        d, ell = self._pending[aid]
        applied = max(ell_new, ell - self.U)
        self.U += applied - ell
        if self.U < 0.0:
            self.U = 0.0
        self.Z += max(applied - d, 0.0) - max(ell - d, 0.0)
        self._pending[aid][1] = applied
        return applied

    def external_harm(self, z):
        """Harm outside the returned solution: N -= z, Z += z."""
        z = _nonneg(z, "external harm")
        self.N -= z
        self.Z += z

    # -- state ----------------------------------------------------------
    @property
    def hold(self):
        """T_t of Lemma 1: open (c+a) plus pending (d-ell)+."""
        return (sum(c + a for c, a in self._open.values())
                + sum(max(d - ell, 0.0) for d, ell in self._pending.values()))

    @property
    def pending_count(self):
        return len(self._pending)

    @property
    def open_count(self):
        return len(self._open)

    def invariant_error(self):
        """|U + T - (B + N + Z)|; 0 up to float dust when Lemma 1 holds."""
        return abs(self.U + self.hold - (self.budget + self.N + self.Z))

    def bound_slack(self):
        """N - (-B - Z); >= 0 is Theorem 7."""
        return self.N + self.budget + self.Z


class LastPlaceRule:
    """Algorithm 1 for one issue stream, with an account per source.

    retry_budget / record_budget open the two accounts (retry_budget=0
    with retry outcomes supplied means the retry is refused unless the
    account can fund it; pass retry=None per issue for no retry plan).
    cost_cap c and worst_harm M (reserve a = 1+M) are shared, as in
    the paper. Assessments are immediate by default; with
    assess_immediately=False returned attempts stay pending at worst
    case until assess_pending() is called (delayed/missing assessment).
    A replaced solution that is not assessed counts as correct
    (g=1) in the credit, per Algorithm 1 step 9.
    """

    def __init__(self, record_budget, retry_budget=0.0, cost_cap=0.05,
                 worst_harm=1.0, penalty=1.0, assess_immediately=True):
        self.record_account = PrepaidAccount(record_budget)
        self.retry_account = PrepaidAccount(retry_budget)
        self.cost_cap = _nonneg(cost_cap, "cost_cap")
        self.worst_harm = _nonneg(worst_harm, "worst_harm")
        self.penalty = _nonneg(penalty, "penalty")
        if self.worst_harm < self.penalty:
            raise ValueError("worst_harm M must be >= penalty L")
        self.reserve_a = reserve(self.worst_harm)
        self.assess_immediately = bool(assess_immediately)
        self._pending_meta = []  # (account, aid, true d, credit if assessed)

    def _extra_attempt(self, account, outcome, replaced_correct,
                       replaced_assessed):
        """Run one admitted extra attempt. outcome=(accepted, reward,
        cost). Returns (returned, aid or None if refused)."""
        accepted, reward, cost = outcome
        reward = _finite(reward, "attempt reward")
        aid = account.try_start(self.cost_cap, self.reserve_a)
        if aid is None:
            return False, None
        g = 1.0 if replaced_correct else 0.0
        d = reward - g
        account.end_attempt(aid, cost, bool(accepted),
                            d if accepted else None)
        if accepted:
            g_credit = g if replaced_assessed else 1.0
            credit = reward - g_credit
            if self.assess_immediately:
                account.assess(aid, credit)
            else:
                self._pending_meta.append((account, aid, credit))
            return True, aid
        return False, aid

    def assess_pending(self, credits=None):
        """Assess all pending returned attempts (oldest first). With no
        argument each is credited at its stored (conservative) credit;
        an explicit list overrides, e.g. incorrect assessments."""
        meta, self._pending_meta = self._pending_meta, []
        applied = []
        for i, (account, aid, credit) in enumerate(meta):
            applied.append(account.assess(
                aid, credit if credits is None else credits[i]))
        return applied

    def process_issue(self, baseline_accepted, baseline_reward,
                      baseline_correct, retry=None, record=None,
                      replaced_assessed=True):
        """One issue. retry/record are (accepted, reward, cost) outcomes
        of the clean-context retry / last attempt with one record, or
        None (no retry in plan / no record retrieved). The record
        outcome is only consulted after every memory-free attempt has
        failed -- pass an adversarial one to check preservation."""
        baseline_reward = _finite(baseline_reward, "baseline reward")
        out = {"origin": "baseline", "reward": baseline_reward,
               "record_retrieved": False, "retry_made": False,
               "last_made": False, "retry_refused": False,
               "last_refused": False}
        if baseline_accepted:
            return out  # P1: returned unchanged, no record retrieved
        if retry is not None:
            returned, aid = self._extra_attempt(
                self.retry_account, retry, baseline_correct,
                replaced_assessed)
            out["retry_made"] = aid is not None
            out["retry_refused"] = aid is None
            if returned:
                out.update(origin="retry", reward=float(retry[1]))
                return out
        if record is None:
            return out
        out["record_retrieved"] = True
        returned, aid = self._extra_attempt(
            self.record_account, record, baseline_correct,
            replaced_assessed)
        out["last_made"] = aid is not None
        out["last_refused"] = aid is None
        if returned:
            out.update(origin="record", reward=float(record[1]))
        return out

    @property
    def net_gain(self):
        """Cumulative net gain of both accounts (Cor. 8 sum)."""
        return self.retry_account.N + self.record_account.N


def selector_values(b, retry, record):
    """Theorem 3 quantities for one failed issue.

    b = reward of rejected baseline solution (0 or 1); retry/record are
    (accepted Q, reward y, cost e). Returns dict with O (retry only),
    R (record only), A (retry then record), delta of Eq. (11), and the
    bound max(e', e) + delta on max(O, R) - A."""
    b = _finite(b, "b")
    qp, yp, ep = retry
    q, y, e = record
    yp = _finite(yp, "retry reward"); y = _finite(y, "record reward")
    ep = _nonneg(ep, "retry cost"); e = _nonneg(e, "record cost")
    qp = 1.0 if qp else 0.0
    q = 1.0 if q else 0.0
    k = q * y + (1.0 - q) * b
    o_val = qp * yp + (1.0 - qp) * b - ep
    r_val = k - e
    a_val = qp * yp + (1.0 - qp) * k - ep - (1.0 - qp) * e
    delta = qp * max(k - yp, 0.0) + (1.0 - qp) * q * max(b - y, 0.0)
    return {"O": o_val, "R": r_val, "A": a_val, "k": k, "delta": delta,
            "bound": max(ep, e) + delta,
            "oracle_gain": max(o_val, r_val) - a_val}


def net_gain_v(q, u, f, penalty=1.0, cost=0.02):
    """Proposition 6: V = q - L*u - f*(q+u) - e, mean net gain of the
    last attempt over the memory-free plan."""
    q = _prob(q, "q"); u = _prob(u, "u"); f = _prob(f, "f")
    if q + u > 1.0 + _EPS:
        raise ValueError("q + u must be <= 1")
    return q - _nonneg(penalty, "penalty") * u - f * (q + u) \
        - _nonneg(cost, "cost")


def break_even(v_incorrect, v_correct):
    """Prop. 6 break-even proportion p* = -V0 / (V1 - V0) of correct
    records (meaningful when V0 < 0 < V1)."""
    v0 = _finite(v_incorrect, "V0"); v1 = _finite(v_correct, "V1")
    if v1 == v0:
        raise ValueError("V1 == V0: no break-even proportion")
    return -v0 / (v1 - v0)
