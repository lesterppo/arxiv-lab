"""CPU tests for arxiv_lab.loops.tame (arXiv:2611.40416).

Reproduces TAME's acceptance rules on a deterministic synthetic
self-improvement loop: five categories, a proposer whose candidates
are mostly small average gains with occasional trade-offs that
sacrifice one category, selection on seen data, acceptance decided on
fresh held-out data the proposer never saw. Rules compared: no anchor
/ incumbent / start / record, each with or without a margin on the
average score. No model calls, no network, pure stdlib.

Paper numbers reproduced (30 runs, seed 20261202, 120 rounds):
  no-anchor category lost at some deployed state, avg risen: 16/30
    (paper 13/30)
  incumbent anchor: 11/30 (paper: incumbent does neither)
  start anchor: 1/30, record anchor: 0/30 (paper 0/30 both)
  no-anchor loss below the guaranteed bound (start-eta-2*SE): 5/30;
    start/record: 0/30 (the theorem's "tolerance + estimation error")
  final-state loss, no anchor: 3/30 (paper 0/30 -- the known miss,
    see below); start/record: 0/30
  mean final average gain: none +6.7, start +4.4, record +1.1 --
    the loop still improves under the guaranteed rules
  mean accepted updates: none 21.6, start 12.9, record 2.3 -- the
    cost of the guarantee, in accepted updates
  eval items per accepted update: none 1,867, start 3,132,
    record 17,314
  margin: worst average dip -0.26 with, -0.60 without; runs where the
    average ever fell below start 14/30 with, 22/30 without
  small samples (n_held=8): no-anchor loss 24/30, final-state loss
    14/30; start/record accept ~1 update per run -- the loop stalls

The two small misses vs the paper: the start anchor shows 1/30
strict-threshold losses (paper 0/30) -- a single-step punch-through
in which estimation noise lets one trade-off through -- and the
no-anchor rule shows 3/30 final-state losses (paper 0/30), i.e. in
this world the repair tendency is too weak to always clean up before
the last round. Both are reported honestly in the session README;
the headline pattern (losses concentrate at intermediate states,
16 any vs 3 final) holds.

Run:  python3 tests/test_loops_tame_cpu.py
"""

import json
import os
import sys

# Import arxiv_lab from the repo checkout, whether this file is run
# from tests/ (graduated copy) or from sessions/.../ (session copy).
_here = os.path.dirname(os.path.abspath(__file__))
for _cand in (os.path.join(_here, "..", "src"),
              os.path.join(_here, "..", "..", "src")):
    if os.path.isdir(os.path.normpath(_cand)):
        sys.path.insert(0, os.path.normpath(_cand))
        break

from arxiv_lab.loops import tame


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def main():
    # --- unit checks ------------------------------------------------
    rng1 = tame.SplitMix64(12345)
    rng2 = tame.SplitMix64(12345)
    _check([rng1.uniform() for _ in range(5)] ==
           [rng2.uniform() for _ in range(5)],
           "SplitMix64 is not deterministic")
    _check(abs(rng1.normal01()) < 6.0, "normal01 out of Irwin-Hall range")

    # Same seed, same run, twice.
    r1 = tame.run_loop(tame.CANONICAL_SEED, "start")
    r2 = tame.run_loop(tame.CANONICAL_SEED, "start")
    _check(r1["states"] == r2["states"] and
           r1["accepted"] == r2["accepted"], "run_loop is not deterministic")
    _check(r1["states"][0] == [tame.START_LEVEL] * tame.N_CATEGORIES,
           "run does not start at the start level")
    _check(len(r1["states"]) == r1["accepted"] + 1,
           "one deployed state per acceptance plus the start state")

    # --- main experiment: 30 runs, all four anchors, margin on -----
    rules = [(r, True) for r in tame.RULES]
    res = tame.run_experiment(rules=rules)
    none = res["none"]
    inc = res["incumbent"]
    start = res["start"]
    record = res["record"]

    # No anchor: a category is lost at some deployed state in a
    # substantial fraction of runs while the average rises (paper 13/30).
    _check(10 <= none["loss_any_strict"] <= 22,
           "no-anchor loss_any_strict=%d, expected ~13/30"
           % none["loss_any_strict"])
    # The incumbent anchor does neither: it still loses categories in
    # a substantial fraction of runs.
    _check(inc["loss_any_strict"] >= 8,
           "incumbent loss_any_strict=%d, expected substantial"
           % inc["loss_any_strict"])
    # The start/record anchors keep every category within tolerance +
    # estimation error: ~0 losses, and exactly 0 below the guaranteed
    # bound (start - eta - 2*SE).
    _check(start["loss_any_strict"] <= 3,
           "start loss_any_strict=%d, expected ~0/30"
           % start["loss_any_strict"])
    _check(record["loss_any_strict"] <= 3,
           "record loss_any_strict=%d, expected ~0/30"
           % record["loss_any_strict"])
    _check(start["loss_any_guaranteed"] == 0,
           "start loss_any_guaranteed=%d, expected 0"
           % start["loss_any_guaranteed"])
    _check(record["loss_any_guaranteed"] == 0,
           "record loss_any_guaranteed=%d, expected 0"
           % record["loss_any_guaranteed"])
    _check(none["loss_any_guaranteed"] >= 3,
           "no-anchor loss_any_guaranteed=%d, expected several"
           % none["loss_any_guaranteed"])
    # Losses concentrate at intermediate states: the final state is
    # mostly clean (paper: never visible at the final state).
    _check(none["loss_final_strict"] <= 5,
           "no-anchor loss_final_strict=%d, expected ~0"
           % none["loss_final_strict"])
    _check(start["loss_final_strict"] == 0 and
           record["loss_final_strict"] == 0,
           "start/record final-state losses, expected 0")
    # The loop still improves under the guaranteed rules.
    _check(start["mean_final_gain"] > 0,
           "start mean_final_gain=%.2f, expected > 0"
           % start["mean_final_gain"])
    _check(record["mean_final_gain"] > 0,
           "record mean_final_gain=%.2f, expected > 0"
           % record["mean_final_gain"])
    # The cost of the guarantee: fewer accepted updates, more
    # evaluation data per accepted update.
    _check(record["mean_accepted"] < start["mean_accepted"] <
           none["mean_accepted"],
           "accepted ordering record/start/none broken: %.2f/%.2f/%.2f"
           % (record["mean_accepted"], start["mean_accepted"],
              none["mean_accepted"]))
    _check(start["eval_items_per_accept"] > none["eval_items_per_accept"],
           "start eval/accept should exceed none")
    _check(record["eval_items_per_accept"] >
           start["eval_items_per_accept"],
           "record eval/accept should exceed start")
    # The anchor bounds the deepest category shortfall.
    _check(start["mean_deepest_category_shortfall"] >
           none["mean_deepest_category_shortfall"],
           "start shortfall should be shallower than none")

    # --- margin: with vs without ------------------------------------
    res_m = tame.run_experiment(
        rules=[("none", True), ("none", False), ("start", False)])
    _check(res_m["none"]["mean_worst_avg_dip"] >
           res_m["none_nomargin"]["mean_worst_avg_dip"],
           "margin should bound the worst average dip")
    _check(res_m["none"]["avg_ever_fell_below_start"] <
           res_m["none_nomargin"]["avg_ever_fell_below_start"],
           "margin should cut runs where the average falls below start")
    _check(res_m["none_nomargin"]["loss_any_strict"] >
           res_m["none"]["loss_any_strict"],
           "without a margin the loop accepts more harmful updates")

    # --- small samples: the guarantee needs evaluation data ---------
    res_s = tame.run_experiment(
        rules=[("none", True), ("start", True), ("record", True)],
        n_held=8)
    _check(res_s["none"]["loss_any_strict"] >= 18,
           "small-sample no-anchor loss_any_strict=%d, expected worse"
           % res_s["none"]["loss_any_strict"])
    _check(res_s["none"]["loss_final_strict"] >= 8,
           "small-sample no-anchor final loss=%d, expected common"
           % res_s["none"]["loss_final_strict"])
    _check(res_s["start"]["mean_accepted"] < 3.0,
           "small-sample start accepts=%.2f, expected the loop stalls"
           % res_s["start"]["mean_accepted"])

    # --- report ------------------------------------------------------
    full = {"main": res, "margin": res_m, "small_sample_n8": res_s}
    out_path = os.path.join(_here, "results.json")
    with open(out_path, "w") as f:
        json.dump(full, f, indent=2, sort_keys=True)
    print("TAME (arXiv:2611.40416), 30 runs, seed %d" % tame.CANONICAL_SEED)
    for name in ("none", "incumbent", "start", "record"):
        m = res[name]
        print("  %-10s loss_any=%2d/%d (guaranteed %d) final=%d "
              "gain=%+5.2f acc=%5.2f ev/acc=%6.0f" % (
                  name, m["loss_any_strict"], m["n_runs"],
                  m["loss_any_guaranteed"], m["loss_final_strict"],
                  m["mean_final_gain"], m["mean_accepted"],
                  m["eval_items_per_accept"]))
    print("  margin: worst avg dip none %.2f vs none-nomargin %.2f; "
          "avg fell %d vs %d" % (
              res_m["none"]["mean_worst_avg_dip"],
              res_m["none_nomargin"]["mean_worst_avg_dip"],
              res_m["none"]["avg_ever_fell_below_start"],
              res_m["none_nomargin"]["avg_ever_fell_below_start"]))
    print("  small-sample n=8: none loss_any=%d final=%d; "
          "start acc=%.2f" % (
              res_s["none"]["loss_any_strict"],
              res_s["none"]["loss_final_strict"],
              res_s["start"]["mean_accepted"]))
    print("results -> %s" % out_path)
    print("PASS")


if __name__ == "__main__":
    main()
