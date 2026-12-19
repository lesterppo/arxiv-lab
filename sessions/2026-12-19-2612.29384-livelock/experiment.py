#!/usr/bin/env python3
"""Self-induced livelock (arXiv:2612.29384) bounded CPU test.

PREREGISTRATION (fixed before first run, 2026-12-19):
- Sweep: budget C in {8000,16000,32000}, fixed S=2000, summary0=500,
  per-step summary growth a in {0,100,400}, k in {2,3,4,6} files,
  file size f in {1000,2000,3000,5000} (homogeneous) + 200 random
  heterogeneous cases (seeded), steps m in {1,5,20}. Scripted agent,
  max 400 turns. Analytic prediction: finish iff for every step j,
  S + summary0 + a*j + sum(f_i) <= C.
- Monitor: novelty window W = 2k+2 stale turns.
- Criteria (exactly one verdict):
  SUPPORTED = prediction matches simulation on >=95% of cases AND
    livelock cases exist AND monitor stops 100% of livelock cases
    AND stops 0% of finishing controls AND median token reduction
    on livelock cases >=80% vs unguarded (400-turn cap).
  NEGATIVE = prediction match <80% OR monitor stops >5% of controls
    OR monitor misses >20% of livelocks.
  PARTIAL = anything in between.
  (VERIFIED reserved for reproducing in real harnesses -- not claimed;
   this is a bounded model of the paper's scripted-agent setup.)
Writes results.json next to this file.
"""
import itertools, json, os, random, statistics, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.harness.livelock import predict_finish, simulate

CASES = []
for C, a, k, f, m in itertools.product(
        (8000, 16000, 32000), (0, 100, 400), (2, 3, 4, 6),
        (1000, 2000, 3000, 5000), (1, 5, 20)):
    CASES.append(dict(budget=C, fixed=2000, summary0=500, per_step=a,
                      file_sizes=[f] * k, steps=m))
rng = random.Random(20261219)
for _ in range(200):
    k = rng.choice((2, 3, 4, 5, 6, 8))
    CASES.append(dict(budget=rng.choice((8000, 12000, 16000, 24000, 32000)),
                      fixed=2000, summary0=500,
                      per_step=rng.choice((0, 50, 100, 200, 400)),
                      file_sizes=[rng.randrange(500, 6001, 250)
                                  for _ in range(k)],
                      steps=rng.choice((1, 3, 5, 10, 20))))


def main():
    rows, match, mismatches = [], 0, []
    lock_tokens, reductions = [], []
    mon_stop_lock = mon_stop_ctrl = n_lock = n_ctrl = 0
    for c in CASES:
        pred, bad = predict_finish(**c)
        sim = simulate(**c)
        finished = sim["outcome"] == "finished"
        ok = pred == finished
        match += ok
        if not ok:
            mismatches.append(dict(case=c, pred=pred, sim=sim))
        W = 2 * len(c["file_sizes"]) + 2
        guarded = simulate(**c, monitor_window=W)
        if finished:
            n_ctrl += 1
            mon_stop_ctrl += guarded["outcome"] != "finished"
        else:
            n_lock += 1
            mon_stop_lock += guarded["outcome"] == "monitor_stopped"
            reductions.append(1 - guarded["tokens"] / sim["tokens"])
            lock_tokens.append(sim["tokens"])
        rows.append(dict(pred_finish=pred, first_bad_step=bad, **{
            k2: sim[k2] for k2 in ("outcome", "turns", "tokens",
                                   "compactions", "steps_done")},
            guarded_outcome=guarded["outcome"],
            guarded_tokens=guarded["tokens"]))
    n = len(CASES)
    res = dict(
        n_cases=n, prediction_match=match, match_rate=round(match / n, 4),
        n_livelock=n_lock, n_controls=n_ctrl,
        monitor_stopped_livelocks=mon_stop_lock,
        monitor_stopped_controls=mon_stop_ctrl,
        median_token_reduction=round(statistics.median(reductions), 4)
        if reductions else None,
        min_token_reduction=round(min(reductions), 4) if reductions else None,
        mismatches=mismatches[:5])
    if (res["match_rate"] >= 0.95 and n_lock > 0
            and mon_stop_lock == n_lock and mon_stop_ctrl == 0
            and res["median_token_reduction"] >= 0.80):
        verdict = "SUPPORTED"
    elif (res["match_rate"] < 0.80 or mon_stop_ctrl > 0.05 * max(n_ctrl, 1)
          or mon_stop_lock < 0.80 * max(n_lock, 1)):
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    res["verdict"] = verdict
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results.json")
    json.dump(dict(summary=res, rows=rows), open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
