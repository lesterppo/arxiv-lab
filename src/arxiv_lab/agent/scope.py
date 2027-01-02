#!/usr/bin/env python3
"""SCOPE answer-space-guided information acquisition (arXiv:2612.50002).

Claim implemented: training-free, an LLM agent translates task rules into
executable constraints; after each reply a solver checks which answers
remain consistent, asks questions distinguishing the remaining answers,
and stops when only one remains -- even if some facts are unknown.

This module is the solver half (no LLM): a hypothesis (answer) space,
executable binary predicates as constraints/queries, a consistent-answer
set maintained as a bitmask, a split-balance query selector (for a binary
query, maximizing min(#true, #false) is monotone in information gain),
and stopping exactly at a singleton consistent set. Stdlib only, no
network, deterministic.
"""

MASK64 = (1 << 64) - 1

# Predicate kinds. A predicate is a tuple (kind, i, a, j, b) of ints:
#   EQ:        answer[i] == a
#   LT:        answer[i] < a
#   PARITY:    answer[i] % 2 == 0          (a, j, b unused)
#   PAIR_EQ:   answer[i] == answer[j]
#   PAIR_LT:   answer[i] < answer[j]
#   SUM_LT:    sum(answer) < a
#   CONJ_EQ:   answer[i] == a and answer[j] == b
EQ, LT, PARITY, PAIR_EQ, PAIR_LT, SUM_LT, CONJ_EQ = range(7)

SOLVED = "SOLVED"
OPEN = "OPEN"
CONTRADICTION = "CONTRADICTION"
INDETERMINABLE = "INDETERMINABLE"
BUDGET = "BUDGET"
PREMATURE = "PREMATURE"


class SplitMix64:
    """Deterministic PRNG, identical in the Rust port (parity leg)."""

    def __init__(self, seed):
        self.state = seed & MASK64

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def randbelow(self, n):
        return self.next_u64() % n

    def random(self):
        return (self.next_u64() >> 11) / float(1 << 53)


def fnv1a64(data):
    """FNV-1a 64-bit digest of bytes, as 16-char lowercase hex."""
    h = 0xCBF29CE484222325
    for byte in data:
        h ^= byte
        h = (h * 0x100000001B3) & MASK64
    return "%016x" % h


def eval_predicate(pred, answer):
    kind, i, a, j, b = pred
    if kind == EQ:
        return answer[i] == a
    if kind == LT:
        return answer[i] < a
    if kind == PARITY:
        return answer[i] % 2 == 0
    if kind == PAIR_EQ:
        return answer[i] == answer[j]
    if kind == PAIR_LT:
        return answer[i] < answer[j]
    if kind == SUM_LT:
        return sum(answer) < a
    if kind == CONJ_EQ:
        return answer[i] == a and answer[j] == b
    raise ValueError("unknown predicate kind %r" % (kind,))


def predicate_mask(answers, pred):
    mask = 0
    for idx, answer in enumerate(answers):
        if eval_predicate(pred, answer):
            mask |= 1 << idx
    return mask


class Solver:
    """Consistent-answer set over a hypothesis space under evidence.

    `answers` is a sequence of attribute tuples; `predicates` a sequence
    of executable binary predicates (see kinds above). Evidence is a
    sequence of (predicate_id, outcome) replies; applying evidence keeps
    exactly the answers consistent with every reply so far.
    """

    def __init__(self, answers, predicates):
        self.answers = list(answers)
        self.predicates = list(predicates)
        self.pred_masks = [predicate_mask(self.answers, p)
                           for p in self.predicates]
        self.full_mask = (1 << len(self.answers)) - 1
        self.mask = self.full_mask
        self.evidence = []

    def reset(self):
        self.mask = self.full_mask
        self.evidence = []
        return self

    def consistent_count(self):
        return self.mask.bit_count()

    def consistent_indices(self):
        out = []
        mask = self.mask
        while mask:
            low = mask & -mask
            out.append(low.bit_length() - 1)
            mask ^= low
        return out

    def apply(self, predicate_id, outcome):
        """Apply one reply; returns the new consistent count."""
        pm = self.pred_masks[predicate_id]
        self.mask &= pm if outcome else (self.full_mask ^ pm)
        self.evidence.append((predicate_id, bool(outcome)))
        return self.consistent_count()

    def split_sizes(self, predicate_id):
        """(#consistent answering True, #consistent answering False)."""
        n_true = (self.mask & self.pred_masks[predicate_id]).bit_count()
        return n_true, self.consistent_count() - n_true

    def select_query(self):
        """Predicate maximizing split balance of the remaining answers.

        Returns the predicate id, or None when no predicate distinguishes
        the remaining answers (singleton, empty, or indistinguishable).
        Ties break to the lowest predicate id (deterministic).
        """
        total = self.consistent_count()
        if total <= 1:
            return None
        best_id = None
        best_balance = 0
        for pid in range(len(self.predicates)):
            n_true = (self.mask & self.pred_masks[pid]).bit_count()
            balance = min(n_true, total - n_true)
            if balance > best_balance:
                best_balance = balance
                best_id = pid
        return best_id

    def status(self):
        """SOLVED iff singleton; CONTRADICTION iff empty; INDETERMINABLE
        iff >1 remain but no predicate distinguishes them; else OPEN."""
        n = self.consistent_count()
        if n == 0:
            return CONTRADICTION
        if n == 1:
            return SOLVED
        if self.select_query() is None:
            return INDETERMINABLE
        return OPEN

    def should_stop(self):
        """Solver stopping rule: stop iff exactly one answer remains."""
        return self.consistent_count() == 1


def code_answers():
    """All 4-attribute codes, each attribute in {0,1,2,3} (256 answers).

    Index is base-4 with attribute 0 most significant.
    """
    return [(a, b, c, d) for a in range(4) for b in range(4)
            for c in range(4) for d in range(4)]


def code_predicates():
    """Fixed pool of 65 binary predicates over a code, in parity order."""
    preds = []
    for i in range(4):                      # 0..15   attr i == v
        for v in range(4):
            preds.append((EQ, i, v, 0, 0))
    for i in range(4):                      # 16..27  attr i < k
        for k in (1, 2, 3):
            preds.append((LT, i, k, 0, 0))
    for i in range(4):                      # 28..31  attr i even
        preds.append((PARITY, i, 0, 0, 0))
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for i, j in pairs:                      # 32..37  attr i == attr j
        preds.append((PAIR_EQ, i, 0, j, 0))
    for i, j in pairs:                      # 38..43  attr i < attr j
        preds.append((PAIR_LT, i, 0, j, 0))
    for t in (2, 4, 6, 8, 10):              # 44..48  sum < t
        preds.append((SUM_LT, 0, t, 0, 0))
    for v in range(4):                      # 49..64  attr0==v and attr1==w
        for w in range(4):
            preds.append((CONJ_EQ, 0, v, 1, w))
    return preds


def run_episode(solver, truth_idx, selector="symbolic", stopping="solver",
                rng=None, budget=60, p_early=0.10, p_late=0.30):
    """One identification episode against a truthful respondent.

    selector: "symbolic" (split-balance) or "random" (uniform pool draw,
    repeats/non-splitting allowed -- unguided-questioner simulation).
    stopping: "solver" (stop iff singleton) or "noisy" (LLM-like stopping
    SIMULATION: after each reply, stop prematurely with p_early while
    >1 answer remains; continue past a singleton with p_late per check,
    asking random predicates). The solver object is reset and reused.
    """
    if rng is None:
        rng = SplitMix64(0)
    solver.reset()
    truth = solver.answers[truth_idx]
    query_ids = []
    reason = None
    premature = False
    late_queries = 0

    if solver.should_stop():
        reason = SOLVED
    while reason is None:
        if len(query_ids) >= budget:
            reason = BUDGET
            break
        if solver.consistent_count() == 0:
            reason = CONTRADICTION
            break
        if selector == "symbolic":
            pid = solver.select_query()
            if pid is None:
                reason = (SOLVED if solver.should_stop()
                          else INDETERMINABLE)
                break
        elif selector == "random":
            pid = rng.randbelow(len(solver.predicates))
        else:
            raise ValueError("unknown selector %r" % (selector,))
        outcome = eval_predicate(solver.predicates[pid], truth)
        solver.apply(pid, outcome)
        query_ids.append(pid)

        if stopping == "solver":
            if solver.should_stop():
                reason = SOLVED
            elif solver.consistent_count() == 0:
                reason = CONTRADICTION
            elif (selector == "symbolic"
                  and solver.select_query() is None):
                reason = INDETERMINABLE
        elif stopping == "noisy":
            if solver.should_stop():
                # Singleton reached: maybe keep asking anyway.
                while len(query_ids) < budget and rng.random() < p_late:
                    pid = rng.randbelow(len(solver.predicates))
                    solver.apply(
                        pid,
                        eval_predicate(solver.predicates[pid], truth))
                    query_ids.append(pid)
                    late_queries += 1
                reason = SOLVED if len(query_ids) < budget else BUDGET
            elif rng.random() < p_early:
                reason = PREMATURE
                premature = True
        else:
            raise ValueError("unknown stopping %r" % (stopping,))

    remaining = solver.consistent_indices()
    guess = remaining[0] if remaining else -1
    return {
        "truth": truth_idx,
        "query_ids": query_ids,
        "n_queries": len(query_ids),
        "reason": reason,
        "premature": premature,
        "late_queries": late_queries,
        "remaining": remaining,
        "guess": guess,
        "correct_guess": guess == truth_idx,
        # Correct AND evidence-supported: stopped at the true singleton.
        "evidence_supported_completion": (
            reason == SOLVED and remaining == [truth_idx]),
    }


def parity_lines(n_cases=2000):
    """Canonical per-case lines for the Python/Rust parity sweep.

    Case i: rng seeded 50002000+i; truth = randbelow(256); mode i%3:
    0 = symbolic-selector episode, 1 = random-selector episode (same rng
    stream continues), 2 = truthful evidence sequence of random
    predicates recording consistent-set sizes. Solver stopping, budget 60.
    """
    solver = Solver(code_answers(), code_predicates())
    lines = []
    for case in range(n_cases):
        rng = SplitMix64(50002000 + case)
        truth = rng.randbelow(256)
        mode = case % 3
        if mode == 0:
            r = run_episode(solver, truth, "symbolic", "solver", rng)
            lines.append("%d:S:%d:%s:%d:%d" % (
                case, truth, ",".join(map(str, r["query_ids"])),
                r["guess"], r["n_queries"]))
        elif mode == 1:
            r = run_episode(solver, truth, "random", "solver", rng)
            lines.append("%d:R:%d:%s:%d:%d" % (
                case, truth, ",".join(map(str, r["query_ids"])),
                r["guess"], r["n_queries"]))
        else:
            solver.reset()
            k = 1 + rng.randbelow(8)
            pids = []
            sizes = []
            for _ in range(k):
                pid = rng.randbelow(len(solver.predicates))
                solver.apply(pid, eval_predicate(
                    solver.predicates[pid], solver.answers[truth]))
                pids.append(pid)
                sizes.append(solver.consistent_count())
            lines.append("%d:E:%d:%s:%s:%d" % (
                case, truth, ",".join(map(str, pids)),
                ",".join(map(str, sizes)), solver.consistent_count()))
    return lines


def parity_digest(n_cases=2000):
    return fnv1a64(("\n".join(parity_lines(n_cases)) + "\n").encode())
