#!/usr/bin/env python3
"""CPU test for the pessimistic PRM mechanism (arXiv:2612.04036).

Validates the DECISION LOGIC of the paper -- 3-label scoring, source
prediction, SC+RM aggregation, revision-from-predicted-source -- against
a simulated PRM with stated detection quality (see
pessimistic_prm.simulate_prm). It does NOT validate the learned PRM's
quality; that is the Colab training track's job.

Experiments (all deterministic, seeded):
  E1  unit/edge cases for the mechanism primitives;
  E2  source accuracy: PRM argmax-source vs first-error / nearest-error
      heuristics, overall and on initially-undetected sources (the
      paper's key discriminator, Table 3);
  E3  step error-detection F1: pessimistic vs binary vs naive PRM on
      the same traces (paper Table 1 ordering);
  E4  macro-F1 and inherited accuracy of the pessimistic PRM;
  E5  revision: predicted-source restart vs first-error restart, with
      a stated repair model (paper Table 2, +5.97 pts);
  E6  SC+RM answer selection: pessimistic vs binary vs naive scoring
      (paper Table 2, 77.85 vs 73.76 / 71.01).

Run: python3 tests/test_pessimistic_prm_cpu.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arxiv_lab.agent.pessimistic_prm import (
    CORRECT, ERROR, INHERITED, MAX_STEPS,
    step_score, trace_score, flagged_steps, predicted_label,
    predicted_source, restart_point, derive_binary_labels,
    derive_naive_labels, error_detection_f1, macro_f1,
    inherited_accuracy, source_accuracy, heuristic_source_accuracy,
    scrm_select, revise_trace, trace_is_clean, generate_trace,
    simulate_prm, simulate_binary_prm, simulate_naive_prm,
)

TAU = 0.5
N_TRACES = 2000


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def experiment_1_units():
    # Empty / single-step traces.
    _check(trace_score([]) == 0.0, "empty trace scores 0")
    _check(flagged_steps([], TAU) == [], "empty trace has no flags")
    _check(restart_point([], TAU) is None, "empty trace has no restart")
    single = [{"label_probs": (0.9, 0.05, 0.05), "source_probs": [0.0]}]
    _check(restart_point(single, TAU) is None, "clean trace: no restart")
    _check(predicted_source([0.0], 0) is None, "step 0 has no source")
    # Source mask: argmax restricted to k < t.
    _check(predicted_source([0.1, 0.8, 0.05], 2) == 1,
           "source argmax over k<t")
    _check(predicted_source([0.9, 0.1, 0.0], 1) == 0,
           "source argmax at t=1")
    # Label derivation (paper Sec. 3).
    labels = [CORRECT, ERROR, INHERITED, CORRECT, INHERITED]
    _check(derive_binary_labels(labels) == [1, 0, 0, 1, 0],
           "binary target")
    _check(derive_naive_labels(labels) == [1, 0, 0, 0, 0],
           "naive target: zero from first error onward")
    _check(derive_naive_labels([CORRECT, CORRECT]) == [1, 1],
           "naive target: clean trace stays 1")
    # Restart rules on a hand-built trace: error at step 1 missed,
    # inherited steps 2,3 flagged; source prediction points at step 1.
    preds = [
        {"label_probs": (0.9, 0.05, 0.05), "source_probs": [0.0, 0, 0, 0]},
        {"label_probs": (0.8, 0.15, 0.05), "source_probs": [0.5, 0.5, 0, 0]},
        {"label_probs": (0.2, 0.1, 0.7), "source_probs": [0.7, 0.2, 0.1, 0]},
        {"label_probs": (0.3, 0.1, 0.6), "source_probs": [0.6, 0.3, 0.1, 0]},
    ]
    _check(flagged_steps([p["label_probs"] for p in preds], TAU) == [2, 3],
           "flagged steps")
    _check(restart_point(preds, TAU, "first_error") == 2,
           "first-error restarts at earliest flagged step")
    _check(restart_point(preds, TAU, "predicted_source") == 0,
           "predicted-source restarts at the source (step 0 here)")
    # SC+RM tie-breaks: highest total, then highest single, then first.
    _check(scrm_select([0.9, 0.8, 0.4], ["B", "A", "A"]) == "A",
           "SC+RM sums by answer (A 1.2 > B 0.9)")
    _check(scrm_select([0.5, 0.5], ["B", "A"]) == "B",
           "SC+RM tie breaks by first occurrence")
    _check(scrm_select([], []) is None, "empty pool -> None")
    print("E1 units/edges: OK")


def _build_corpus(n, seed):
    rng = random.Random(seed)
    corpus = []
    for _ in range(n):
        labels, sources = generate_trace(rng)
        # One persistent detectability draw per step, shared by the
        # corpus PRM simulation and the iterative-revision runs, so a
        # step the PRM misses in the corpus it keeps missing.
        draws = [rng.random() for _ in labels]
        corpus.append((labels, sources, draws,
                       simulate_prm(labels, sources, rng, TAU,
                                    flag_draws=draws),
                       simulate_binary_prm(labels, rng, TAU),
                       simulate_naive_prm(labels, rng, TAU)))
    return corpus


def experiment_2_source_accuracy(corpus):
    # PRM argmax source vs heuristics, overall and on the
    # initially-undetected subset (paper Table 3: ours 84.1 / 31.4,
    # first-error 54.6 / 0.0, nearest-error 69.2 / 14.1).
    n_all = n_und = 0
    prm_ok = first_ok = near_ok = 0
    prm_u = first_u = near_u = 0
    for labels, sources, _draws, preds, _, _ in corpus:
        pred_labels = [predicted_label(p["label_probs"]) for p in preds]
        pred_sources = [predicted_source(p["source_probs"], t)
                        for t, p in enumerate(preds)]
        flagged = set(flagged_steps([p["label_probs"] for p in preds], TAU))
        und = {t for t, c in enumerate(labels)
               if c == INHERITED and sources[t] not in flagged}
        for t, c in enumerate(labels):
            if c != INHERITED:
                continue
            n_all += 1
            prm_ok += pred_sources[t] == sources[t]
            first_ok += (pred_labels and
                         _heuristic(labels, pred_labels, t, "first")
                         == sources[t])
            near_ok += (_heuristic(labels, pred_labels, t, "nearest")
                        == sources[t])
            if t in und:
                n_und += 1
                prm_u += pred_sources[t] == sources[t]
                first_u += (_heuristic(labels, pred_labels, t, "first")
                            == sources[t])
                near_u += (_heuristic(labels, pred_labels, t, "nearest")
                           == sources[t])
    prm, first, near = prm_ok / n_all, first_ok / n_all, near_ok / n_all
    prm_und = prm_u / n_und if n_und else 0.0
    first_und = first_u / n_und if n_und else 0.0
    near_und = near_u / n_und if n_und else 0.0
    print("E2 source accuracy (n=%d inherited, %d initially-undetected):"
          % (n_all, n_und))
    print("   PRM argmax-source : %.3f overall / %.3f undetected "
          "(paper 0.841 / 0.314)" % (prm, prm_und))
    print("   first-error heur. : %.3f overall / %.3f undetected "
          "(paper 0.546 / 0.000)" % (first, first_und))
    print("   nearest-error heur: %.3f overall / %.3f undetected "
          "(paper 0.692 / 0.141)" % (near, near_und))
    _check(prm > first and prm > near,
           "PRM source accuracy must beat both heuristics")
    _check(first_und == 0.0,
           "first-error heuristic is 0 on undetected sources by "
           "construction (it can only point at a flagged error step)")
    _check(prm_und > near_und and prm_und > 0.15,
           "PRM must rescue a substantial share of undetected sources")
    return prm, prm_und


def _heuristic(labels, pred_labels, t, which):
    from arxiv_lab.agent.pessimistic_prm import heuristic_source
    return heuristic_source(pred_labels, t, which)


def experiment_3_error_f1(corpus):
    # Same traces, same flagging rule (r_t < tau): the three PRMs differ
    # only in their simulated per-step predictions (paper Table 1).
    # F1 is pooled over ALL evaluated steps, as in the paper -- never
    # averaged over per-trace F1s (clean traces would dominate it).
    pools = {"ours": [], "binary": [], "naive": []}
    for labels, _s, _d, ours, binary, naive in corpus:
        for key, preds in (("ours", ours), ("binary", binary),
                           ("naive", naive)):
            pools[key].append((labels, flagged_steps(
                [p["label_probs"] for p in preds], TAU)))
    means = {}
    for key, items in pools.items():
        tp = fp = fn = 0
        for labels, fl in items:
            fs = set(fl)
            for t, c in enumerate(labels):
                pos = c in (ERROR, INHERITED)
                if pos and t in fs:
                    tp += 1
                elif pos:
                    fn += 1
                elif t in fs:
                    fp += 1
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        means[key] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print("E3 error-detection F1 (pooled over all steps, %d traces): "
          "ours %.3f, binary %.3f, naive %.3f (paper 0.852 / 0.688 / "
          "0.754)" % (len(corpus), means["ours"], means["binary"],
                      means["naive"]))
    _check(means["ours"] > means["naive"] > means["binary"],
           "F1 ordering must be ours > naive > binary, as in the paper")
    return means


def experiment_4_macro_inherited(corpus):
    # Macro-F1 pooled over all steps (as in the paper); inherited
    # accuracy is already a per-step rate.
    all_ref, all_pred, inhs = [], [], []
    for labels, sources, _draws, preds, _, _ in corpus:
        pred_labels = [predicted_label(p["label_probs"]) for p in preds]
        pred_sources = [predicted_source(p["source_probs"], t)
                        for t, p in enumerate(preds)]
        all_ref.extend(labels)
        all_pred.extend(pred_labels)
        if any(c == INHERITED for c in labels):
            inhs.append(inherited_accuracy(labels, sources, pred_labels,
                                           pred_sources))
    macro = macro_f1(all_ref, all_pred)
    inh = sum(inhs) / len(inhs) if inhs else 0.0
    print("E4 macro-F1 %.3f (paper 0.812); inherited accuracy %.3f "
          "(paper 0.798)" % (macro, inh))
    _check(macro > 0.6, "macro-F1 must clear 0.6 with the stated sim")
    _check(inh > 0.6, "inherited accuracy must clear 0.6 with the "
           "stated sim (detect_inherited 0.90 x source_correct 0.84, less undetected-source cases)")
    return macro, inh


def _iterative_revise(labels, sources, rule, rng, init_draws=None,
                      max_rounds=3):
    """Iterative revision of one trace under ``rule`` (paper App. C).

    Each round: rescore the CURRENT trace with the simulated PRM
    (step detectability persists across rounds via ``flag_draws`` --
    a step the PRM misses once, it keeps missing), pick the restart
    point, attempt one repair. The prefix before the restart is
    preserved; a repair that restarts past an error leaves that error
    in the prefix, so the next round must find it again. Stops when
    the trace is clean, when nothing is flagged (stuck), or after
    ``max_rounds`` attempts. Returns (success, rounds_used)."""
    cur_labels = list(labels)
    cur_sources = list(sources)
    draws = list(init_draws) if init_draws is not None else \
        [rng.random() for _ in cur_labels]
    for rnd in range(1, max_rounds + 1):
        if trace_is_clean(cur_labels):
            return True, rnd - 1
        preds = simulate_prm(cur_labels, cur_sources, rng, TAU,
                             flag_draws=draws)
        restart = restart_point(preds, TAU, rule)
        if restart is None:
            return False, rnd - 1
        new_labels = revise_trace(cur_labels, cur_sources, restart, rng)
        if new_labels[restart] == CORRECT:
            # Regenerated suffix is clean; prefix (incl. any error
            # before the restart) is preserved as-is.
            new_sources = list(cur_sources[:restart]) + \
                [None] * (len(new_labels) - restart)
        else:
            # Repair failed: new error at the restart step, inherited
            # downstream (source = the restart step).
            new_sources = list(cur_sources[:restart]) + [None] + \
                [restart] * (len(new_labels) - restart - 1)
        # Fresh detectability draws for the regenerated suffix steps;
        # prefix steps keep theirs.
        draws = draws[:restart] + [rng.random()
                                   for _ in range(len(new_labels)
                                                  - restart)]
        cur_labels, cur_sources = new_labels, new_sources
    return trace_is_clean(cur_labels), max_rounds


def experiment_5_revision(corpus):
    # Iterative revision, as in the paper (App. C): at most 3 attempts
    # per trace, rescoring the current trace each round, with
    # persistent per-step detectability. Predicted-source vs
    # first-error restart, same traces (paper Table 2: 83.03 vs
    # 77.06). The single-round comparison would understate the
    # predicted-source rule: on a trace with two independent errors
    # it first repairs the latest error and only then the earlier
    # one, while the first-error rule repairs the earliest error
    # first -- iteration is what the paper actually runs (128-step
    # budget).
    rng = random.Random(1234)
    n = src_ok = first_ok = 0
    n_und = src_u = first_u = 0
    src_rounds = first_rounds = 0
    for labels, sources, draws, preds, _, _ in corpus:
        if ERROR not in labels:
            continue
        n += 1
        flagged = flagged_steps([p["label_probs"] for p in preds], TAU)
        ok, rnd = _iterative_revise(labels, sources,
                                    "predicted_source", rng, draws)
        src_ok += ok
        src_rounds += rnd
        ok, rnd = _iterative_revise(labels, sources, "first_error", rng,
                                    draws)
        first_ok += ok
        first_rounds += rnd
        first_err = min(t for t, c in enumerate(labels) if c == ERROR)
        if first_err not in flagged:
            n_und += 1
            ok, _ = _iterative_revise(labels, sources,
                                      "predicted_source", rng, draws)
            src_u += ok
            ok, _ = _iterative_revise(labels, sources, "first_error",
                                      rng, draws)
            first_u += ok
    src_acc, first_acc = src_ok / n, first_ok / n
    print("E5 iterative revision success (<=3 attempts) on %d traces "
          "with an error: predicted-source %.3f (mean %.2f rounds), "
          "first-error %.3f (mean %.2f rounds) (paper answer acc "
          "83.03 vs 77.06)" % (n, src_acc,
                               src_rounds / max(1, src_ok), first_acc,
                               first_rounds / max(1, first_ok)))
    if n_und:
        print("   on %d traces whose error source was initially "
              "undetected: predicted-source %.3f, first-error %.3f"
              % (n_und, src_u / n_und, first_u / n_und))
    _check(src_acc > first_acc,
           "predicted-source revision must beat first-error revision")
    _check(n_und > 0 and src_u / n_und > first_u / n_und,
           "the gain must concentrate on initially-undetected sources")
    return src_acc, first_acc


def experiment_6_scrm(seed=777, n_questions=2000, n_traces=4):
    # Each question: 4 traces (few enough that the choice of
    # scoring rule matters -- with 8 traces the vote is saturated and
    # the ordering is noise). A clean trace answers correctly w.p.
    # 0.8, a trace with an error w.p. 0.2 (errors usually corrupt the
    # answer, but a correct final answer does not validate the
    # reasoning -- paper App. B). SC+RM over each PRM's trace scores;
    # the pessimistic PRM's min-score separates clean from contaminated
    # traces best.
    rng = random.Random(seed)
    wins = {"ours": 0, "binary": 0, "naive": 0}
    for _ in range(n_questions):
        answers, scores = {"ours": [], "binary": [], "naive": []}, {}
        correct = rng.choice("ABCDE")
        pool = {"ours": [], "binary": [], "naive": []}
        for _ in range(n_traces):
            labels, sources = generate_trace(rng)
            clean = trace_is_clean(labels)
            ans = correct if rng.random() < (0.8 if clean else 0.2) \
                else rng.choice([a for a in "ABCDE" if a != correct])
            for key, sim in (("ours", simulate_prm),
                             ("binary", simulate_binary_prm),
                             ("naive", simulate_naive_prm)):
                preds = sim(labels, sources, rng, TAU) if key == "ours" \
                    else sim(labels, rng, TAU)
                pool[key].append((trace_score(
                    [p["label_probs"] for p in preds]), ans))
        for key in pool:
            picked = scrm_select([s for s, _ in pool[key]],
                                 [a for _, a in pool[key]])
            wins[key] += picked == correct
    rates = {k: v / n_questions for k, v in wins.items()}
    print("E6 SC+RM answer accuracy (%d questions x %d traces): ours "
          "%.3f, binary %.3f, naive %.3f (paper MedQA 0.7785 / 0.7376 / "
          "0.7101)" % (n_questions, n_traces, rates["ours"],
                       rates["binary"], rates["naive"]))
    _check(rates["ours"] > rates["binary"] and
           rates["ours"] > rates["naive"],
           "SC+RM with the pessimistic PRM must pick the correct "
           "answer most often")
    return rates


def main():
    print("pessimistic PRM CPU test -- arXiv:2612.04036, tau=%.2f, "
          "N=%d traces" % (TAU, N_TRACES))
    experiment_1_units()
    corpus = _build_corpus(N_TRACES, seed=42)
    experiment_2_source_accuracy(corpus)
    experiment_3_error_f1(corpus)
    experiment_4_macro_inherited(corpus)
    experiment_5_revision(corpus)
    experiment_6_scrm()
    print("ALL PESSIMISTIC-PRM CPU TESTS PASSED")


if __name__ == "__main__":
    main()
