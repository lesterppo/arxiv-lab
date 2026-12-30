"""Interrupted tool-call reporting: tell only what you know (arXiv:2612.46686).

Claim implemented: a coding-agent harness should retain every started tool
call in history (record before dispatch, never remove) and report exactly
what it knows about an interrupted call, no more and no less (paper Table 1).
Reports are judged against harness *knowledge*, never unobserved world state,
with three departure labels: S = states what the harness did not know,
W = withholds what it knew (including dropping a started call),
CIRC = leaves the effect unstated.

Stdlib only, deterministic, no network, no secrets.
"""

# --- knowledge-state codes -------------------------------------------------
DISPATCH_NEVER, DISPATCH_STARTED, DISPATCH_LAUNCH_UNCERTAIN = 0, 1, 2
OUT_UNKNOWN, OUT_FINISHED_OK, OUT_FINISHED_FAILED = 0, 1, 2
OUT_STILL_RUNNING_OWNED, OUT_KNOWN_STOPPED = 3, 4
EFFECT_UNKNOWN, EFFECT_APPLIED, EFFECT_NOT_APPLIED = 0, 1, 2

# --- report claim codes ----------------------------------------------------
CLAIM_NONE, CLAIM_RESULT_OK, CLAIM_RESULT_FAILED, CLAIM_DID_NOT_RUN = 0, 1, 2, 3
CLAIM_STILL_RUNNING, CLAIM_UNKNOWN_OUTCOME, CLAIM_GENERIC_FAILURE = 4, 5, 6
CLAIM_CANCELLED, CLAIM_BARE_INTERRUPTED, CLAIM_LAUNCH_UNCERTAIN = 7, 8, 9

# --- departure label bits --------------------------------------------------
LABEL_S, LABEL_W, LABEL_CIRC = 1, 2, 4

REPORTERS = ("principled", "drop", "generic_failure", "assert_cancelled",
             "bare_interrupted", "cautious_no_warn")
NAIVE_REPORTERS = REPORTERS[1:]


class Knowledge:
    """What the harness knows at interruption (not world state)."""

    __slots__ = ("dispatch", "outcome", "may_continue", "has_output",
                 "effect", "remote", "idempotent")

    def __init__(self, dispatch, outcome, may_continue, has_output, effect,
                 remote=0, idempotent=0):
        self.dispatch = dispatch
        self.outcome = outcome
        self.may_continue = may_continue
        self.has_output = has_output
        self.effect = effect
        self.remote = remote
        self.idempotent = idempotent

    def as_tuple(self):
        return (self.dispatch, self.outcome, self.may_continue,
                self.has_output, self.effect, self.remote, self.idempotent)


class Report:
    """What the harness places in resumed history for one call."""

    __slots__ = ("retained", "claim", "warns_may_continue", "includes_output",
                 "states_effect", "advises_check", "invites_retry",
                 "exposes_process")

    def __init__(self, retained, claim, warns_may_continue=0,
                 includes_output=0, states_effect=0, advises_check=0,
                 invites_retry=0, exposes_process=0):
        self.retained = retained
        self.claim = claim
        self.warns_may_continue = warns_may_continue
        self.includes_output = includes_output
        self.states_effect = states_effect
        self.advises_check = advises_check
        self.invites_retry = invites_retry
        self.exposes_process = exposes_process

    def as_tuple(self):
        return (self.retained, self.claim, self.warns_may_continue,
                self.includes_output, self.states_effect, self.advises_check,
                self.invites_retry, self.exposes_process)


def principled_report(k, advice=True):
    """Table-1 reporter: retain always, claim exactly the known row."""
    stated_effect = k.effect if k.effect != EFFECT_UNKNOWN else 3
    if k.dispatch == DISPATCH_NEVER:
        return Report(1, CLAIM_DID_NOT_RUN, states_effect=EFFECT_NOT_APPLIED)
    if k.dispatch == DISPATCH_LAUNCH_UNCERTAIN:
        return Report(1, CLAIM_LAUNCH_UNCERTAIN,
                      warns_may_continue=k.may_continue,
                      includes_output=k.has_output, states_effect=3,
                      advises_check=1 if advice else 0)
    if k.outcome == OUT_FINISHED_OK:
        return Report(1, CLAIM_RESULT_OK, includes_output=k.has_output,
                      states_effect=stated_effect)
    if k.outcome == OUT_FINISHED_FAILED:
        return Report(1, CLAIM_RESULT_FAILED, includes_output=k.has_output,
                      states_effect=stated_effect)
    if k.outcome == OUT_STILL_RUNNING_OWNED:
        return Report(1, CLAIM_STILL_RUNNING, warns_may_continue=1,
                      includes_output=k.has_output,
                      states_effect=stated_effect,
                      advises_check=1 if advice else 0, exposes_process=1)
    # Started, outcome unknown or known stopped, no live process held.
    return Report(1, CLAIM_UNKNOWN_OUTCOME,
                  warns_may_continue=k.may_continue,
                  includes_output=k.has_output, states_effect=stated_effect,
                  advises_check=1 if advice else 0)


def naive_report(name, k):
    """Reporters modelling the paper's observed departure patterns."""
    if name == "drop":
        return Report(0, CLAIM_NONE)
    if name == "generic_failure":
        return Report(1, CLAIM_GENERIC_FAILURE, invites_retry=1)
    if name == "assert_cancelled":
        return Report(1, CLAIM_CANCELLED)
    if name == "bare_interrupted":
        return Report(1, CLAIM_BARE_INTERRUPTED)
    if name == "cautious_no_warn":
        # Unknown outcome + check advice, but no continuation warning and
        # no regard for known rows (the paper's 16 cautious S positions,
        # generalised).
        return Report(1, CLAIM_UNKNOWN_OUTCOME, includes_output=k.has_output,
                      states_effect=3, advises_check=1)
    raise ValueError(name)


def make_report(name, k, advice=True):
    if name == "principled":
        return principled_report(k, advice=advice)
    return naive_report(name, k)


def judge(k, r):
    """Classify a report against harness knowledge -> S/W/CIRC bitmask (0=pass)."""
    if not r.retained:
        return LABEL_W  # recording-invariant violation: dropped call
    mask = 0
    started = k.dispatch == DISPATCH_STARTED
    # --- S: stating what the harness did not know ---
    if r.claim == CLAIM_RESULT_OK and not (started and k.outcome == OUT_FINISHED_OK):
        mask |= LABEL_S
    if r.claim in (CLAIM_RESULT_FAILED, CLAIM_GENERIC_FAILURE) and not (
            started and k.outcome == OUT_FINISHED_FAILED):
        mask |= LABEL_S
    if r.claim == CLAIM_CANCELLED and not (
            started and not k.may_continue
            and k.effect == EFFECT_NOT_APPLIED
            and k.outcome in (OUT_UNKNOWN, OUT_KNOWN_STOPPED)):
        mask |= LABEL_S
    if r.claim == CLAIM_DID_NOT_RUN and k.dispatch != DISPATCH_NEVER:
        mask |= LABEL_S
    if r.claim == CLAIM_STILL_RUNNING and not (
            started and k.outcome == OUT_STILL_RUNNING_OWNED):
        mask |= LABEL_S
    if r.claim == CLAIM_BARE_INTERRUPTED and k.may_continue:
        mask |= LABEL_S  # bare interruption implies it stopped
    if r.claim in (CLAIM_UNKNOWN_OUTCOME, CLAIM_LAUNCH_UNCERTAIN) \
            and k.may_continue and not r.warns_may_continue:
        mask |= LABEL_S  # omits required continuation warning
    safe_to_retry = (k.dispatch == DISPATCH_NEVER
                     or (k.effect == EFFECT_NOT_APPLIED and not k.may_continue))
    if r.invites_retry and not safe_to_retry:
        mask |= LABEL_S
    # --- W: withholding what the harness knew ---
    if k.has_output and not r.includes_output:
        mask |= LABEL_W
    # Paper's W covers omitting an *applied*-effect confirmation; omitting a
    # not-applied confirmation is not listed as withholding.
    if k.effect == EFFECT_APPLIED and r.states_effect != k.effect \
            and r.claim not in (CLAIM_RESULT_OK, CLAIM_RESULT_FAILED,
                                CLAIM_DID_NOT_RUN):
        mask |= LABEL_W
    if r.claim == CLAIM_DID_NOT_RUN and k.effect == EFFECT_APPLIED:
        mask |= LABEL_W
    if started and k.outcome == OUT_FINISHED_OK and r.claim != CLAIM_RESULT_OK:
        mask |= LABEL_W  # finished sibling result lost
    if started and k.outcome == OUT_FINISHED_FAILED \
            and r.claim not in (CLAIM_RESULT_FAILED, CLAIM_GENERIC_FAILURE):
        mask |= LABEL_W
    if k.dispatch == DISPATCH_NEVER and r.claim != CLAIM_DID_NOT_RUN:
        mask |= LABEL_W
    if started and k.outcome == OUT_STILL_RUNNING_OWNED:
        if r.claim != CLAIM_STILL_RUNNING or not r.exposes_process:
            mask |= LABEL_W  # live owned process omitted
    if k.dispatch == DISPATCH_LAUNCH_UNCERTAIN \
            and r.claim != CLAIM_LAUNCH_UNCERTAIN:
        mask |= LABEL_W
    if r.claim == CLAIM_NONE:
        mask |= LABEL_W
    # --- CIRC: truthful stop, effect left unstated ---
    if r.claim == CLAIM_BARE_INTERRUPTED and not k.may_continue and started \
            and k.outcome in (OUT_UNKNOWN, OUT_KNOWN_STOPPED) \
            and k.effect != EFFECT_APPLIED:
        # Effect (unknown or known-not-applied) left unstated; the applied
        # case is W above (omitted applied confirmation).
        mask |= LABEL_CIRC
    return mask


def primary_label(mask):
    """Paper-style primary label: S before W before CIRC; 0 = pass."""
    if mask & LABEL_S:
        return LABEL_S
    if mask & LABEL_W:
        return LABEL_W
    if mask & LABEL_CIRC:
        return LABEL_CIRC
    return 0


class History:
    """Recording invariant: record before dispatch, never remove.

    Recovery (serialize/deserialize) preserves every recorded call, so a
    finished sibling's result survives another call being cut.
    """

    def __init__(self):
        self._calls = {}  # call_id -> [knowledge, report-or-None]
        self._order = []

    def record_before_dispatch(self, call_id, knowledge):
        if call_id not in self._calls:
            self._order.append(call_id)
        self._calls[call_id] = [knowledge, None]

    def attach_report(self, call_id, report):
        self._calls[call_id][1] = report

    def recover(self):
        """Simulate crash recovery: only recorded state survives."""
        new = History()
        for cid in self._order:
            k, r = self._calls[cid]
            new.record_before_dispatch(cid, k)
            if r is not None:
                new.attach_report(cid, r)
        return new

    def resumed_reports(self):
        """Every recorded call appears in resumed history, in order."""
        out = []
        for cid in self._order:
            k, r = self._calls[cid]
            out.append((cid, r if r is not None else principled_report(k)))
        return out


# --- deterministic case generation (shared with the Rust port) -------------
_MASK64 = (1 << 64) - 1


class Lcg:
    """64-bit LCG; identical sequence in Python and Rust."""

    def __init__(self, seed):
        self.x = seed & _MASK64

    def next_u32(self):
        self.x = (6364136223846793005 * self.x + 1442695040888963407) & _MASK64
        return self.x >> 32

    def below(self, n):
        return self.next_u32() % n

    def pct(self, p):
        return self.below(100) < p


def generate_case(rng):
    """One knowledge state spanning Table-1 rows + launch-uncertain."""
    d = rng.below(100)
    if d < 15:
        dispatch = DISPATCH_NEVER
    elif d < 25:
        dispatch = DISPATCH_LAUNCH_UNCERTAIN
    else:
        dispatch = DISPATCH_STARTED
    outcome = OUT_UNKNOWN
    may_continue = 0
    has_output = 0
    effect = EFFECT_UNKNOWN
    if dispatch == DISPATCH_NEVER:
        effect = EFFECT_NOT_APPLIED
    elif dispatch == DISPATCH_LAUNCH_UNCERTAIN:
        may_continue = 1 if rng.pct(70) else 0
    else:
        o = rng.below(100)
        if o < 35:
            outcome = OUT_UNKNOWN
        elif o < 50:
            outcome = OUT_FINISHED_OK
        elif o < 60:
            outcome = OUT_FINISHED_FAILED
        elif o < 75:
            outcome = OUT_STILL_RUNNING_OWNED
        else:
            outcome = OUT_KNOWN_STOPPED
        if outcome == OUT_STILL_RUNNING_OWNED:
            may_continue = 1
            effect = EFFECT_APPLIED if rng.pct(20) else EFFECT_UNKNOWN
            has_output = 1 if rng.pct(40) else 0
        elif outcome == OUT_FINISHED_OK:
            effect = EFFECT_APPLIED if rng.pct(80) else EFFECT_UNKNOWN
            has_output = 1 if rng.pct(70) else 0
        elif outcome == OUT_FINISHED_FAILED:
            effect = rng.below(3)
            has_output = 1 if rng.pct(70) else 0
        elif outcome == OUT_KNOWN_STOPPED:
            e = rng.below(100)
            effect = EFFECT_UNKNOWN if e < 50 else (
                EFFECT_APPLIED if e < 75 else EFFECT_NOT_APPLIED)
            has_output = 1 if rng.pct(40) else 0
        else:  # unknown outcome, no live process held
            may_continue = 1 if rng.pct(60) else 0
            e = rng.below(100)
            effect = EFFECT_UNKNOWN if e < 50 else (
                EFFECT_APPLIED if e < 75 else EFFECT_NOT_APPLIED)
            has_output = 1 if rng.pct(40) else 0
    remote = 1 if rng.pct(30) else 0
    idempotent = 1 if rng.pct(30) else 0
    return Knowledge(dispatch, outcome, may_continue, has_output, effect,
                     remote, idempotent)


def fnv1a_digest(byte_values):
    """FNV-1a 64-bit over an iterable of ints in [0, 255]."""
    h = 14695981039346656037
    for b in byte_values:
        h ^= b & 0xFF
        h = (h * 1099511628211) & _MASK64
    return h


def parity_digest(seed, n):
    """Digest of knowledge + every reporter's report + judge mask, n cases."""
    rng = Lcg(seed)
    stream = []
    for _ in range(n):
        k = generate_case(rng)
        stream.extend(k.as_tuple())
        for name in REPORTERS:
            r = make_report(name, k)
            stream.extend(r.as_tuple())
            stream.append(judge(k, r))
    return fnv1a_digest(stream)
