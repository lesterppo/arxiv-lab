"""ASSAY harness-edit testing (arXiv:2612.17171).

Claim implemented: automatic harness evolution edits prompts/tools/memory/
control around a frozen model, but trajectory outcomes neither localize
failure nor prove an edit helped (a rerun may succeed with the original
harness, or on a path where the edit never activates). ASSAY tests edits
where the agent fails: (1) organize trajectories into a prefix tree to find
states where successful and failed runs diverge, (2) branch from the same
state in paired counterfactual runs with/without the edit, (3) run a
sequential test of paired runs on held-out states unseen during proposal
generation, keeping the edit only if it still helps there.

This module is the reusable core: a trajectory prefix tree with divergence
nodes, a paired sequential probability ratio test (SPRT) on discordant
branch outcomes, an exact one-sided sign test, and the naive unpaired
outcome-comparison rule used as the baseline. Pure stdlib, no I/O.
"""
import math


class PrefixTree:
    """Counts of trajectory outcomes by shared prefix.

    Trajectories are sequences of hashable step tokens (e.g. per-step
    success flags or action/state symbols) plus a final success flag.
    A node at a given depth is a *divergence node* when both successful
    and failed trajectories pass through it: the outcome is still in
    play there, so branching an edit test from that state can actually
    discriminate (unlike hopeless or already-won prefixes, where paired
    runs tie regardless of the edit).
    """

    def __init__(self):
        self._nodes = {}  # prefix tuple -> [n, n_success]
        self.n_trajectories = 0

    def add(self, trajectory, success):
        traj = tuple(trajectory)
        self.n_trajectories += 1
        for depth in range(len(traj) + 1):
            node = self._nodes.setdefault(traj[:depth], [0, 0])
            node[0] += 1
            node[1] += 1 if success else 0
        return self

    def node_counts(self, prefix):
        """(n, n_success) through `prefix`; (0, 0) if unseen."""
        n, s = self._nodes.get(tuple(prefix), (0, 0))
        return n, s

    def divergence_nodes(self, depth, min_count=2):
        """Prefixes at `depth` with both outcomes among descendants.

        Returns a sorted list of (prefix, n, n_success). `min_count`
        guards against one-off prefixes whose apparent divergence is a
        single trajectory.
        """
        out = []
        for prefix, (n, s) in self._nodes.items():
            if len(prefix) == depth and n >= min_count and 0 < s < n:
                out.append((prefix, n, s))
        return sorted(out)


class PairedSPRT:
    """Sequential test on paired with/without-edit branch outcomes.

    Conditional on discordant pairs (exactly one branch succeeds), the
    null is that the edit wins with probability 0.5; the alternative is
    `theta1` > 0.5. Ties (both succeed / both fail -- including paths
    where the edit never activates) carry no sign information and do not
    move the log-likelihood ratio, which is precisely why placebo edits
    cannot accumulate evidence. `update` returns True (accept: edit
    helps), False (reject), or None (keep sampling). If the pair cap is
    exhausted undecided, the caller should treat the edit as not kept:
    absence of evidence is not evidence the edit helps.
    """

    def __init__(self, alpha=0.10, beta=0.15, theta1=0.75):
        if not (0.0 < alpha < 1.0 and 0.0 < beta < 1.0):
            raise ValueError("alpha/beta must be in (0, 1)")
        if not (0.5 < theta1 < 1.0):
            raise ValueError("theta1 must be in (0.5, 1)")
        self.alpha, self.beta, self.theta1 = alpha, beta, theta1
        self.accept_bound = math.log((1.0 - beta) / alpha)
        self.reject_bound = math.log(beta / (1.0 - alpha))
        self._win_step = math.log(theta1 / 0.5)
        self._loss_step = math.log((1.0 - theta1) / 0.5)
        self.llr = 0.0
        self.wins = self.losses = self.ties = 0
        self.decision = None

    @property
    def pairs(self):
        return self.wins + self.losses + self.ties

    def update(self, with_edit, without_edit):
        """Feed one paired branch outcome; returns decision or None."""
        if self.decision is not None:
            return self.decision
        if with_edit and not without_edit:
            self.wins += 1
            self.llr += self._win_step
        elif without_edit and not with_edit:
            self.losses += 1
            self.llr += self._loss_step
        else:
            self.ties += 1
        if self.llr >= self.accept_bound:
            self.decision = True
        elif self.llr <= self.reject_bound:
            self.decision = False
        return self.decision

    def run(self, pairs):
        """Consume (with, without) pairs until decision or exhaustion.

        Returns (keep, pairs_used): keep is True only on SPRT accept;
        exhaustion without accept is not a keep.
        """
        for with_edit, without_edit in pairs:
            if self.update(with_edit, without_edit) is not None:
                break
        return self.decision is True, self.pairs


def sign_test_p(wins, losses):
    """Exact one-sided p-value P(X >= wins), X ~ Bin(wins+losses, 0.5)."""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def naive_keep(rate_without, n_without, rate_with, n_with, z_crit=1.645):
    """Baseline outcome-based selection: unpaired full-episode reruns.

    Keep the edit if the with-edit pass rate beats the without-edit rate
    by a one-sided two-proportion z-test. Returns (keep, z). This is the
    rule ASSAY argues against: unpaired reruns credit the edit for
    reruns that would have succeeded anyway and for paths where the
    edit never activates.
    """
    def var(rate, n):
        return max(rate * (1.0 - rate), 0.01) / max(n, 1)
    se = math.sqrt(var(rate_without, n_without) + var(rate_with, n_with))
    z = (rate_with - rate_without) / se if se > 0 else 0.0
    return z > z_crit, z


def selection_metrics(kept, beneficial):
    """Precision/recall/F1/false-keep/true-keep from parallel bool lists."""
    tp = sum(1 for k, b in zip(kept, beneficial) if k and b)
    fp = sum(1 for k, b in zip(kept, beneficial) if k and not b)
    fn = sum(1 for k, b in zip(kept, beneficial) if not k and b)
    tn = sum(1 for k, b in zip(kept, beneficial) if not k and not b)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "true_keep_rate": tp / (tp + fn) if tp + fn else 0.0,
        "false_keep_rate": fp / (fp + tn) if fp + tn else 0.0,
    }
