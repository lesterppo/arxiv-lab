"""Pessimistic process supervision for multi-step reasoning traces.

Reproduces the core mechanism of arXiv:2612.04036 ("Pessimistic Process
Supervision for Medical Reasoning", Ghebriout et al., LORIA, 2026):

* Each reasoning step gets one of three labels -- CORRECT (medically and
  logically correct), ERROR (introduces a new error), INHERITED (continues
  an earlier error without introducing a separate one). A later step can
  still be CORRECT after an error if it does not continue that error.
* For INHERITED steps the PRM also predicts a source index k < t pointing
  to the earlier step where the error began (smallest index if several).
* Step score r_t = p_t(CORRECT); a step is flagged when r_t < tau.
* Trace score = min_t r_t. SC+RM sums trace scores by final answer and
  picks the answer with the highest total.
* Revision: inspect the LAST flagged step t; if it is predicted ERROR,
  restart at t; if INHERITED, restart at the predicted source
  argmax_{k<t} q_t(k) -- NOT at the first flagged step. A later inherited
  prediction can therefore redirect revision to an earlier source that
  was initially undetected (r_k >= tau when first evaluated).
* Baselines trained on targets derived from the same annotations:
  binary l_t = 1[c_t = CORRECT]; naive y_t = prod_{j<=t} l_j (zero from
  the first error onward).

Paper numbers (MedQA, means over seeds 42/43/44; Qwen3-8B backbone,
LoRA r=32/alpha=64, lambda=1.0, 4x H100):
  step error-detection F1 0.852 (binary 0.688, naive 0.754);
  macro-F1 0.812; inherited accuracy 79.8%;
  source accuracy 84.1% vs first-error heuristic 54.6% / nearest-error
  69.2%; on initially-undetected sources 31.4% vs 0.0% / 14.1%;
  MedQA SC+RM (N=32) 77.85% vs binary 73.76 / naive 71.01;
  Revision predicted-source 83.03% vs first-error 77.06% (+5.97, 95% CI
  3.8-7.8), initial trace 65.83%.

This module implements the mechanism logic (labelling rules, scoring,
flagging, restart rules, SC+RM aggregation, metrics) in pure Python
(stdlib only; numpy optional, used only by the synthetic-trace
experiments in the session test). It does NOT train a PRM -- that is the
Colab training track. The CPU test validates the decision logic against
a simulated PRM with stated detection quality, and the training track
tests whether a real trained head reaches that quality.

Conventions: step indices are 0-based in code (the paper uses 1-based;
source indices in the paper are k_t < t, 1-based -- here 0 <= k < t).
A trace is a list of step dicts with keys:
  "label"  -- reference label, one of CORRECT/ERROR/INHERITED
  "source" -- reference source index (int) for INHERITED, else None
  "answer" -- final-answer letter for the last step (traces carry it on
              every step for convenience in SC+RM; only the last matters)
A prediction is a dict with keys:
  "label_probs"  -- (p_correct, p_error, p_inherited), sums to 1
  "source_probs" -- list of length T, q_t(k) for k in 0..T-1, masked to
                    k < t (entries k >= t are 0)
"""

CORRECT = 0
ERROR = 1
INHERITED = 2

LABELS = (CORRECT, ERROR, INHERITED)
LABEL_NAMES = ("correct", "error", "inherited")

# Maximum steps per trace in the paper (M = 9, 3-9 steps per trace).
MAX_STEPS = 9


def step_score(label_probs):
    """r_t = p_t(CORRECT), the paper's per-step score."""
    return float(label_probs[CORRECT])


def trace_score(label_probs_list):
    """Trace score = min_t r_t (paper Sec. 2). Empty trace scores 0."""
    if not label_probs_list:
        return 0.0
    return min(step_score(p) for p in label_probs_list)


def flagged_steps(label_probs_list, tau):
    """Indices t with r_t < tau, in order."""
    return [t for t, p in enumerate(label_probs_list)
            if step_score(p) < tau]


def predicted_label(label_probs):
    """argmax_c p_t(c); ties resolve to the lowest label index."""
    best, best_p = CORRECT, label_probs[CORRECT]
    for c in (ERROR, INHERITED):
        if label_probs[c] > best_p:
            best, best_p = c, label_probs[c]
    return best


def predicted_source(source_probs, t):
    """argmax_{k<t} q_t(k); None if no earlier step exists."""
    if t <= 0:
        return None
    best, best_q = 0, source_probs[0]
    for k in range(1, t):
        if source_probs[k] > best_q:
            best, best_q = k, source_probs[k]
    return best


def restart_point(predictions, tau, rule="predicted_source"):
    """Where revision restarts (0-based step index), or None if nothing
    is flagged. ``predictions`` is a list of prediction dicts.

    rule="predicted_source" (paper): inspect the LAST flagged step t;
      ERROR -> restart at t; INHERITED -> restart at predicted source.
    rule="first_error" (baseline): restart at the EARLIEST flagged step.
    """
    flagged = flagged_steps([p["label_probs"] for p in predictions], tau)
    if not flagged:
        return None
    if rule == "first_error":
        return flagged[0]
    if rule != "predicted_source":
        raise ValueError("unknown rule: %r" % (rule,))
    t = flagged[-1]
    if predicted_label(predictions[t]["label_probs"]) == INHERITED:
        src = predicted_source(predictions[t]["source_probs"], t)
        return t if src is None else src
    return t


def derive_binary_labels(ref_labels):
    """Binary target l_t = 1[c_t = CORRECT] (paper Sec. 3)."""
    return [1 if c == CORRECT else 0 for c in ref_labels]


def derive_naive_labels(ref_labels):
    """Naive pessimistic target y_t = prod_{j<=t} l_j: 1 until the first
    error, 0 from the first error onward (paper Sec. 3)."""
    out, running = [], 1
    for c in ref_labels:
        running = running and (1 if c == CORRECT else 0)
        out.append(running)
    return out


def error_detection_f1(ref_labels, flagged):
    """F1 for error detection: positive class = ERROR or INHERITED;
    a step counts as predicted-positive iff it is flagged (r_t < tau).
    Returns (f1, precision, recall, tp, fp, fn)."""
    flagged_set = set(flagged)
    tp = fp = fn = 0
    for t, c in enumerate(ref_labels):
        pos = c in (ERROR, INHERITED)
        pred_pos = t in flagged_set
        if pos and pred_pos:
            tp += 1
        elif pos:
            fn += 1
        elif pred_pos:
            fp += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return f1, precision, recall, tp, fp, fn


def _f1_binary(ref_pos, pred_pos):
    tp = sum(1 for r, p in zip(ref_pos, pred_pos) if r and p)
    fp = sum(1 for r, p in zip(ref_pos, pred_pos) if not r and p)
    fn = sum(1 for r, p in zip(ref_pos, pred_pos) if r and not p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def macro_f1(ref_labels, pred_labels):
    """Macro-F1 over the three labels, predicted by argmax p_t(c)."""
    return sum(_f1_binary([c == lab for c in ref_labels],
                          [c == lab for c in pred_labels])
               for lab in LABELS) / 3.0


def inherited_accuracy(ref_labels, ref_sources, pred_labels, pred_sources):
    """Fraction of reference INHERITED steps where BOTH the predicted
    label is INHERITED and the predicted source equals the reference
    source (paper App. D). 0.0 when there are no inherited steps."""
    n = correct = 0
    for t, c in enumerate(ref_labels):
        if c != INHERITED:
            continue
        n += 1
        if (pred_labels[t] == INHERITED
                and pred_sources[t] == ref_sources[t]):
            correct += 1
    return correct / n if n else 0.0


def source_accuracy(ref_labels, ref_sources, pred_sources,
                    initially_undetected=None):
    """Fraction of reference INHERITED steps with the correct source
    index, regardless of the predicted label (paper App. D).
    ``initially_undetected`` optionally restricts to the subset whose
    annotated source was not initially flagged (pass a set of step
    indices). 0.0 when the denominator is empty."""
    n = correct = 0
    for t, c in enumerate(ref_labels):
        if c != INHERITED:
            continue
        if initially_undetected is not None and t not in initially_undetected:
            continue
        n += 1
        if pred_sources[t] == ref_sources[t]:
            correct += 1
    return correct / n if n else 0.0


def heuristic_source(predicted_labels, t, which):
    """First-error / nearest-error source heuristics (paper App. D):
    earliest / latest preceding step predicted ERROR; None if absent.
    Note: unlike the PRM's argmax source, these heuristics can only
    point at a step the PRM already predicted as ERROR -- so on an
    initially-undetected source the first-error heuristic is wrong by
    construction (paper Table 3: 0.0%)."""
    if which == "first":
        for k in range(t):
            if predicted_labels[k] == ERROR:
                return k
        return None
    if which == "nearest":
        for k in range(t - 1, -1, -1):
            if predicted_labels[k] == ERROR:
                return k
        return None
    raise ValueError("unknown heuristic: %r" % (which,))


def heuristic_source_accuracy(ref_labels, ref_sources, pred_labels, which,
                              initially_undetected=None):
    """Source accuracy of a heuristic on reference inherited steps."""
    n = correct = 0
    for t, c in enumerate(ref_labels):
        if c != INHERITED:
            continue
        if initially_undetected is not None and t not in initially_undetected:
            continue
        n += 1
        if heuristic_source(pred_labels, t, which) == ref_sources[t]:
            correct += 1
    return correct / n if n else 0.0


def scrm_select(trace_scores, answers):
    """SC+RM (paper Sec. 2): sum trace scores by final answer, select
    the answer with the highest total. Ties break by the highest
    individual trace score, then by first occurrence. Returns the
    selected answer (or None for an empty pool)."""
    if not trace_scores:
        return None
    totals, best_single, first_seen = {}, {}, {}
    for i, (s, a) in enumerate(zip(trace_scores, answers)):
        totals[a] = totals.get(a, 0.0) + s
        best_single[a] = max(best_single.get(a, s), s)
        first_seen.setdefault(a, i)
    return max(totals, key=lambda a: (totals[a], best_single[a],
                                      -first_seen[a]))


def revise_trace(ref_labels, ref_sources, restart, rng,
                 fix_if_at_or_before_source=0.90,
                 fix_if_after_source=0.25, q_new_error=0.06):
    """Simulate one revision of a trace from ``restart`` (0-based).

    The paper's mechanism claim is that restarting AT the error source
    lets the generator repair the error, while restarting AFTER it
    preserves a prefix contaminated by the undetected error. We model
    that as: the regenerated suffix (steps restart..T-1) is error-free
    with probability ``fix_if_at_or_before_source`` when restart <= the
    earliest error source in the trace, and with probability
    ``fix_if_after_source`` when restart is past it -- multiplied by
    (1 - ``q_new_error``) per regenerated step, because each
    regenerated step can itself introduce a new error: restarting
    EARLIER than the source (e.g. at a false-positive flagged step)
    is therefore also costly, it regenerates more steps. Steps before
    the restart keep their reference labels. Returns the revised label
    list (all CORRECT on a successful repair, else the original labels
    with the suffix re-labelled ERROR/INHERITED as in the original
    trace). Deterministic given rng; the probabilities are the
    simulation's stated parameters, not paper numbers.
    """
    if restart is None:
        return list(ref_labels)
    err_steps = [t for t, c in enumerate(ref_labels) if c == ERROR]
    if not err_steps:
        return list(ref_labels)
    first_err = min(err_steps)
    p_fix = (fix_if_at_or_before_source if restart <= first_err
             else fix_if_after_source)
    p_fix *= (1.0 - q_new_error) ** (len(ref_labels) - restart)
    revised = list(ref_labels[:restart])
    if rng.random() < p_fix:
        revised.extend([CORRECT] * (len(ref_labels) - restart))
    else:
        # Repair failed: the suffix still carries the error (new error
        # at the restart step, inherited downstream).
        revised.append(ERROR)
        revised.extend([INHERITED] * (len(ref_labels) - restart - 1))
    return revised


def trace_is_clean(labels):
    """True iff no step is ERROR or INHERITED."""
    return all(c == CORRECT for c in labels)


# ---------------------------------------------------------------------------
# Synthetic traces + simulated PRM (CPU-test support, not the mechanism)
# ---------------------------------------------------------------------------

def generate_trace(rng, n_steps=None, p_error=0.10, p_inherit=0.85,
                   p_new_while_active=0.05):
    """Generate one synthetic trace with known ground-truth labels.

    A Markov chain over steps: with no active error, a step introduces
    a new ERROR with probability ``p_error`` per step; while an error
    is active, each later step inherits it with probability
    ``p_inherit`` (source = the error step), introduces a NEW error
    with probability ``p_new_while_active`` (ERROR takes precedence
    over INHERITED, per the paper -- the new error becomes the active
    source), or is CORRECT again with the remaining probability (a
    step that does not continue the error -- the paper's "correct
    steps can still follow an error" -- which clears the active
    error). Multiple independent errors per trace are possible, which
    is what makes the first-error / nearest-error source heuristics
    non-trivial: the nearest predicted error before an inherited step
    is often a different, later error, not the originating one.
    Returns (ref_labels, ref_sources) with sources None except on
    INHERITED.
    """
    if n_steps is None:
        n_steps = rng.randint(3, MAX_STEPS + 1)
    labels = [CORRECT] * n_steps
    sources = [None] * n_steps
    active = None  # index of the error currently being inherited
    for t in range(n_steps):
        if active is None:
            if rng.random() < p_error:
                labels[t] = ERROR
                active = t
        else:
            r = rng.random()
            if r < p_inherit:
                labels[t] = INHERITED
                sources[t] = active
            elif r < p_inherit + p_new_while_active:
                labels[t] = ERROR
                active = t
            else:
                labels[t] = CORRECT
                active = None
    return labels, sources


def simulate_prm(ref_labels, ref_sources, rng, tau=0.5,
                 detect_error=0.75, detect_inherited=0.90,
                 source_correct=0.84, source_correct_undetected=0.35,
                 label_confuse=0.35,
                 correct_score_low=0.05,
                 correct_score_high=0.15, flag_draws=None):
    """Simulate a pessimistic PRM's predictions for one trace.

    Stated simulation parameters (not paper numbers): an ERROR step is
    flagged (p_correct < tau) with probability ``detect_error``, an
    INHERITED step with probability ``detect_inherited``. Error steps
    are HARDER to flag than inherited steps (0.75 vs 0.90): a first
    deviation is subtle, while continuing an already-wrong premise is
    easier to spot -- and this asymmetry is what makes the
    predicted-source rule beat the first-error rule (the error step is
    the one most often missed, so the earliest flagged step is often
    already past the source). A CORRECT step is (mis)flagged with
    probability ``correct_score_low``.
    Predicted label is argmax-consistent with the flag: flagged steps
    get the true non-correct label (ERROR/INHERITED as in the
    reference), unflagged steps get CORRECT -- except that an
    unflagged INHERITED step is predicted CORRECT (the error went
    undetected at that step), which is exactly the initially-undetected
    case the paper's source prediction rescues. For INHERITED steps
    the predicted source is the true source with probability
    ``source_correct`` (paper: 84.1%) when the source step was itself
    flagged, but only ``source_correct_undetected`` (paper: 31.4%
    on initially-undetected sources) when it was not -- the same weak
    signal that missed the source also degrades the later source
    prediction; the rescue is partial, not total. Otherwise the
    predicted source is a uniform wrong earlier index. A flagged ERROR
    step is argmax-predicted INHERITED (rather than ERROR) with
    probability ``label_confuse``: the label head confuses new errors
    with inherited ones, which is exactly why the first-error /
    nearest-error heuristics -- which can only point at steps the
    label head called ERROR -- underperform the PRM's own source head
    in the paper (54.6% / 69.2% vs 84.1%). Predicted label
    probabilities are calibrated so that r_t = p(correct) is below tau
    exactly on flagged steps.
    ``flag_draws`` optionally supplies one uniform draw per step used
    for the flag decision (flagged iff draw < the step's detection
    rate); with it, a step's detectability PERSISTS across rescoring
    rounds, as in a real PRM -- a step the model misses once, it
    keeps missing -- instead of being re-drawn independently each
    round, which would overstate recovery under iterative revision.
    Returns a list of prediction dicts.
    """
    preds = []
    flagged = []
    for t, c in enumerate(ref_labels):
        draw = rng.random() if flag_draws is None else flag_draws[t]
        if c == CORRECT:
            is_flagged = draw < correct_score_low
        elif c == ERROR:
            is_flagged = draw < detect_error
        else:
            is_flagged = draw < detect_inherited
        flagged.append(is_flagged)
        if is_flagged:
            # A flagged step's p(correct) sits clearly below tau AND
            # below the winning non-correct mass, so argmax agrees with
            # the flag (the simulated PRM "knows" the label it flags).
            p_correct = tau - rng.uniform(0.15, 0.45)
            p_correct = max(0.02, p_correct)
            rest = 1.0 - p_correct
            if c == INHERITED:
                p_inh = rest * rng.uniform(0.55, 0.9)
                p_err = rest - p_inh
                pred_label = INHERITED
            elif c == ERROR:
                if rng.random() < label_confuse:
                    # Label head confuses a new error with an inherited
                    # one: argmax is INHERITED although the step is
                    # flagged (r_t < tau still holds).
                    p_inh = rest * rng.uniform(0.55, 0.9)
                    p_err = rest - p_inh
                    pred_label = INHERITED
                else:
                    p_err = rest * rng.uniform(0.55, 0.9)
                    p_inh = rest - p_err
                    pred_label = ERROR
            else:  # CORRECT step mis-flagged: split the remainder
                p_err = rest * 0.5
                p_inh = rest * 0.5
                pred_label = ERROR if p_err >= p_inh else INHERITED
        else:
            p_correct = tau + rng.uniform(0.05, 1.0 - tau - 0.05)
            rest = 1.0 - p_correct
            p_err = rest * 0.5
            p_inh = rest * 0.5
            pred_label = CORRECT
        label_probs = (p_correct, p_err, p_inh)
        # Source distribution: correct source with prob source_correct
        # on truly inherited steps (lower when the source was initially
        # undetected); uniform over earlier steps otherwise.
        source_probs = [0.0] * len(ref_labels)
        if t > 0:
            p_src = (source_correct if flagged[ref_sources[t]]
                     else source_correct_undetected) \
                if c == INHERITED else 0.0
            if c == INHERITED and rng.random() < p_src:
                source_probs[ref_sources[t]] = 0.7
                others = [k for k in range(t) if k != ref_sources[t]]
                for k in others:
                    source_probs[k] = 0.3 / len(others) if others else 0.0
            else:
                # Wrong source: put the mass on one uniformly random
                # WRONG earlier index (a uniform spread would tie-break
                # to index 0 and accidentally score whenever the true
                # source is step 0). If no wrong index exists (t == 1,
                # the only earlier step IS the source) the prediction
                # is necessarily correct.
                wrong = [k for k in range(t)
                         if k != ref_sources[t]] if c == INHERITED \
                    else list(range(t))
                if not wrong:
                    source_probs[ref_sources[t]] = 1.0
                else:
                    pick = rng.choice(wrong)
                    source_probs[pick] = 0.7
                    rest_idx = [k for k in range(t) if k != pick]
                    for k in rest_idx:
                        source_probs[k] = 0.3 / len(rest_idx) \
                            if rest_idx else 0.0
        preds.append({"label_probs": label_probs,
                      "source_probs": source_probs,
                      "_pred_label": pred_label})
    return preds


def simulate_binary_prm(ref_labels, rng, tau=0.5, detect=0.60,
                        false_flag=0.05):
    """Simulate a binary PRM (paper Sec. 3): it only ever predicts
    correct/incorrect, so its label distribution is (p_correct,
    1-p_correct, 0). Detection of error/inherited steps is weaker
    (``detect``) than the pessimistic PRM's -- the binary target gives
    the model no inheritance structure to learn from, matching the
    paper's ordering (binary F1 0.688 < naive 0.754 < ours 0.852)."""
    preds = []
    for c in ref_labels:
        if c == CORRECT:
            flagged = rng.random() < false_flag
        else:
            flagged = rng.random() < detect
        if flagged:
            p_correct = max(0.02, tau - rng.uniform(0.05, 0.35))
        else:
            p_correct = tau + rng.uniform(0.05, 1.0 - tau - 0.05)
        preds.append({"label_probs": (p_correct, 1.0 - p_correct, 0.0),
                      "source_probs": [0.0] * len(ref_labels)})
    return preds


def simulate_naive_prm(ref_labels, rng, tau=0.5, detect=0.85,
                       false_flag=0.05):
    """Simulate a naive pessimistic PRM: same per-step detection as the
    binary PRM, but once any step is flagged every later step is
    flagged too (y_t = prod l_j -- zero from the first error onward).
    Its label distribution is binary-style; the pessimism is in the
    flagging rule, which is what makes correct-after-error steps false
    positives. Its onset detection is stronger (``detect``) than the
    binary PRM's: the monotone naive target is an easier function --
    the model only has to find the first error, after which flagging
    is automatic -- which is why the paper's naive F1 (0.754) beats
    its binary F1 (0.688) despite the false positives."""
    base = simulate_binary_prm(ref_labels, rng, tau, detect, false_flag)
    out, seen_flag = [], False
    for p in base:
        if step_score(p["label_probs"]) < tau:
            seen_flag = True
        if seen_flag:
            p = {"label_probs": (max(0.02, tau - 0.1),
                                 1.0 - max(0.02, tau - 0.1), 0.0),
                 "source_probs": p["source_probs"]}
        out.append(p)
    return out
