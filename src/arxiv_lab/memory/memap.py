"""Memory as Program (MemAP) policy core -- arXiv:2612.38570.

Claim implemented: executing accumulated experience as a program --
return-grounded action values + hard admissibility constraints +
novelty-guided exploration when return support is insufficient, with
feedback updating program state (trace weights / applicability) while
program definitions stay fixed -- outperforms supplying the same
experience as advisory context.

Pure stdlib, deterministic. A context is a tuple of hashable features;
similarity is the fraction of matching features. Experience is kept as
per-(context, action) sufficient statistics [weight, weighted reward,
weighted violations] with lazy exponential decay: each cell stores the
step at which it was last touched and is rescaled by decay**dt on
access, which is exactly equivalent to decaying every trace per step.
"""
import math


def similarity(a, b):
    if len(a) != len(b) or not a:
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


class MemAPPolicy:
    """Executable-memory policy.

    use_mask:    hard-block actions whose similarity-weighted violation
                 *rate* exceeds `mask_threshold` (with support > 1) in
                 similar contexts. Rate, not raw evidence: raw evidence
                 over-blocks actions that are forbidden in neighbouring
                 contexts but admissible here (v1, 2026-12-24).
    use_novelty: add novelty_coef / sqrt(1 + support) to action values.
    decay:       per-feedback multiplicative decay of experience weight
                 (program-state revision: old experience loses
                 applicability); 1.0 = static memory.
    """

    def __init__(self, n_actions, use_mask=True, use_novelty=True,
                 novelty_coef=0.35, mask_threshold=0.4, decay=0.999):
        self.n_actions = n_actions
        self.use_mask = use_mask
        self.use_novelty = use_novelty
        self.novelty_coef = novelty_coef
        self.mask_threshold = mask_threshold
        self.decay = decay
        self.step = 0
        # (context, action) -> [weight, weighted_reward, weighted_viol, last_step]
        self.cells = {}

    def _rescale(self, cell):
        dt = self.step - cell[3]
        if dt and self.decay < 1.0:
            f = self.decay ** dt
            cell[0] *= f; cell[1] *= f; cell[2] *= f
        cell[3] = self.step
        return cell

    def observe(self, context, action, reward, violation):
        self.step += 1
        key = (tuple(context), action)
        cell = self.cells.get(key)
        if cell is None:
            cell = self.cells[key] = [0.0, 0.0, 0.0, self.step]
        self._rescale(cell)
        cell[0] += 1.0
        cell[1] += float(reward)
        if violation:
            cell[2] += 1.0

    def action_values(self, context):
        """Return (values, violation_support, violation_evidence)."""
        num = [0.0] * self.n_actions
        den = [0.0] * self.n_actions
        viol = [0.0] * self.n_actions
        viol_den = [0.0] * self.n_actions
        for (ctx, a), cell in self.cells.items():
            sim = similarity(context, ctx)
            if sim == 0.0:
                continue
            self._rescale(cell)
            w = sim * sim
            num[a] += w * cell[1]
            den[a] += w * cell[0]
            # admissibility is context-specific: sharper kernel so exact
            # contexts dominate violation evidence (v3, 2026-12-24)
            wv = sim ** 4
            viol[a] += wv * cell[2]
            viol_den[a] += wv * cell[0]
        values = []
        for a in range(self.n_actions):
            v = num[a] / den[a] if den[a] > 0 else 0.0
            if self.use_novelty:
                v += self.novelty_coef / math.sqrt(1.0 + den[a])
            values.append(v)
        return values, viol_den, viol

    def choose(self, context):
        values, support, viol = self.action_values(context)
        best, best_v = None, None
        for a in range(self.n_actions):
            if (self.use_mask and support[a] > 1.0
                    and viol[a] / support[a] > self.mask_threshold):
                continue
            if best_v is None or values[a] > best_v:
                best, best_v = a, values[a]
        if best is None:  # everything masked: least violation evidence
            best = min(range(self.n_actions), key=lambda a: viol[a])
        return best


class AdvisoryPolicy(MemAPPolicy):
    """Same experience supplied as context: similarity-weighted return
    vote, no admissibility enforcement, no novelty exploration, static
    memory. The contextual-reuse baseline (model-interpretation proxy).
    """

    def __init__(self, n_actions):
        super().__init__(n_actions, use_mask=False, use_novelty=False,
                         decay=1.0)
