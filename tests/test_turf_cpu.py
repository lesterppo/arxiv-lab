"""CPU test for TURF (arXiv:2612.04571).

Simulated tool-use rollout world with KNOWN ground truth (seeded, no model
calls): each task has a correctness probability by type (easy / hard /
deceptive); each rollout yields an observable execution outcome and a final
response. The aggregate result is the modal response; its label (failed /
not) is known. TURF's fusion of outcome dispersion + response disagreement
is compared against single-signal baselines (self-consistency over final
responses, dispersion-only, disagreement-only) on AUROC/AUPR at the
paper's rollout budgets {2, 3, 4, 6, 8, 12}, and TURF-Adaptive (Bayesian
stopping, cap 16) is compared against TURF-Fixed at 16 on rollouts used
and AUROC.

Deliberate divergences from the paper (documented in the session README):
* semantic disagreement is token-set Jaccard, not embedding/LLM-based;
  robustness is checked under a second proxy (multiset overlap).
* baselines are structural counterparts of the paper's (SC / single-signal),
  not its exact 15 (SGD's definition is not recoverable from the abstract);
  the test claims a fusion gain over single signals, not the +5.14pp vs SGD.
* the rollout world is synthetic; absolute AUROC levels are properties of
  this world, the claim under test is the ORDERING (fusion > singles) and
  the adaptive saving at small AUROC cost.

Run: python3 tests/test_turf_cpu.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.turf import (  # noqa: E402
    Rng,
    adaptive_rollouts_used,
    adaptive_should_stop,
    auroc,
    aupr,
    beta_posterior_prob,
    entropy_dispersion,
    gen_benchmark,
    jaccard,
    modal_share,
    outcome_dispersion,
    response_disagreement,
    response_disagreement_multiset,
    rollout_agrees,
    score_task,
    self_consistency_risk,
    turf_score,
)

SEED = 20261204
N_TASKS = 2000
BUDGETS = (2, 3, 4, 6, 8, 12)
ADAPTIVE_CAP = 16

# ------------------------------------------------------------------ unit tests
def test_signals():
    assert outcome_dispersion(["a", "a", "a"]) == 0.0
    assert abs(outcome_dispersion(["a", "b", "c", "d"]) - 0.75) < 1e-12
    assert abs(outcome_dispersion(["a", "a", "b", "b"]) - 0.5) < 1e-12
    assert outcome_dispersion([]) == 0.0
    assert entropy_dispersion(["a", "a", "a"]) == 0.0
    assert abs(entropy_dispersion(["a", "b"]) - 1.0) < 1e-12
    assert response_disagreement(["same words here", "same words here"]) == 0.0
    assert response_disagreement(["a b c", "d e f"]) == 1.0
    assert response_disagreement(["only one"]) == 0.0
    assert response_disagreement([]) == 0.0
    d = response_disagreement(["a b c d", "a b e f"])
    assert 0.0 < d < 1.0
    assert abs(jaccard(["a", "b"], ["a", "b"]) - 1.0) < 1e-12
    assert jaccard([], []) == 1.0
    assert jaccard(["a"], []) == 0.0
    assert modal_share([]) == 0.0
    s = turf_score(["a", "a"], ["x y", "x y"])
    assert s == 0.0
    s = turf_score(["a", "b"], ["x y", "p q"])
    assert abs(s - 0.75) < 1e-12  # 0.5*dispersion(0.5) + 0.5*disagreement(1.0)
    # fusion is monotone in each signal
    base = turf_score(["a", "a", "b"], ["x y", "x y", "x y"])
    more_disp = turf_score(["a", "b", "c"], ["x y", "x y", "x y"])
    assert more_disp > base
    more_dis = turf_score(["a", "a", "b"], ["x y", "p q", "r s"])
    assert more_dis > base
    assert self_consistency_risk(["a", "a", "a"]) == 0.0
    assert self_consistency_risk(["a", "b", "c"]) > 0.5
    print("signals: OK")


def test_metrics():
    # perfect ranking
    assert abs(auroc([0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1]) - 1.0) < 1e-12
    assert abs(aupr([0.9, 0.8, 0.7, 0.1], [1, 0, 1, 0]) - (0.5 + 0.5 * 2 / 3)) < 1e-12
    # constant scores -> 0.5 AUROC
    assert abs(auroc([0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1]) - 0.5) < 1e-12
    # ties handled: pos scores {0.35, 0.8}, neg {0.1, 0.4} -> 0.75
    assert abs(auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) - 0.75) < 1e-12
    # single class -> None
    assert auroc([0.1, 0.2], [0, 0]) is None
    assert aupr([0.1, 0.2], [0, 0]) is None
    # beta posterior: Beta(15,1) is concentrated near 1
    assert beta_posterior_prob(15.0, 1.0, 0.8, above=True) > 0.95
    assert beta_posterior_prob(1.0, 15.0, 0.5, above=False) > 0.95
    # adaptive stopping: unanimous agreement stops early (8 agreements at
    # conf 0.90 / agree_hi 0.75: P(p>0.75) = 1-0.75^9 = 0.925), unanimous
    # disagreement never stops (the rule fires on agreement only), mixed
    # does not stop before min_rollouts
    assert adaptive_should_stop([True] * 8)
    assert not adaptive_should_stop([True] * 5)
    assert not adaptive_should_stop([False, False, False, False, False])
    assert not adaptive_should_stop([True, False])
    assert not adaptive_should_stop([True, True, False, False])
    print("metrics + stopping: OK")


# ------------------------------------------------------------------ benchmark
def run_benchmark():
    tasks = gen_benchmark()
    n_fail = sum(t["label"] for t in tasks)
    print(f"benchmark: {len(tasks)} tasks, {n_fail} failed aggregates "
          f"({n_fail / len(tasks):.1%}), "
          f"types: easy {sum(t['type'] == 'easy' for t in tasks)}, "
          f"hard {sum(t['type'] == 'hard' for t in tasks)}, "
          f"deceptive {sum(t['type'] == 'deceptive' for t in tasks)}")
    methods = ["turf", "sc", "dispersion", "disagreement"]
    results = {m: {"auroc": [], "aupr": []} for m in methods}
    for k in BUDGETS:
        labels = [t["label"] for t in tasks]
        for m in methods:
            scores = [score_task(t["rollouts"][:k], m) for t in tasks]
            results[m]["auroc"].append(auroc(scores, labels))
            results[m]["aupr"].append(aupr(scores, labels))
        print(f"  budget K={k:2d}: " +
              "  ".join(f"{m} AUROC {results[m]['auroc'][-1]:.3f} "
                        f"AUPR {results[m]['aupr'][-1]:.3f}" for m in methods))
    # robustness: multiset disagreement proxy
    labels = [t["label"] for t in tasks]
    ms_aurocs = []
    for k in BUDGETS:
        scores = [score_task(t["rollouts"][:k], "turf",
                             disagreement_fn=response_disagreement_multiset)
                  for t in tasks]
        ms_aurocs.append(auroc(scores, labels))
    print(f"  TURF (multiset-disagreement proxy) mean AUROC "
          f"{sum(ms_aurocs) / len(ms_aurocs):.3f}")
    # adaptive vs fixed-16
    used = [adaptive_rollouts_used(t) for t in tasks]
    mean_used = sum(used) / len(used)
    saving = 1.0 - mean_used / ADAPTIVE_CAP
    adapt_scores = []
    fixed_scores = []
    for t in tasks:
        n = adaptive_rollouts_used(t)
        adapt_scores.append(score_task(t["rollouts"][:n], "turf"))
        fixed_scores.append(score_task(t["rollouts"][:ADAPTIVE_CAP], "turf"))
    au_adapt = auroc(adapt_scores, labels)
    au_fixed = auroc(fixed_scores, labels)
    ap_adapt = aupr(adapt_scores, labels)
    ap_fixed = aupr(fixed_scores, labels)
    print(f"  adaptive: mean rollouts {mean_used:.2f}/{ADAPTIVE_CAP} "
          f"(saving {saving:.1%}), AUROC {au_adapt:.3f} vs fixed-16 "
          f"{au_fixed:.3f} (delta {au_adapt - au_fixed:+.3f}), "
          f"AUPR {ap_adapt:.3f} vs {ap_fixed:.3f} "
          f"(delta {ap_adapt - ap_fixed:+.3f})")
    summary = {
        "seed": SEED, "n_tasks": N_TASKS, "budgets": list(BUDGETS),
        "failed_aggregates": n_fail,
        "mean_auroc": {m: sum(v["auroc"]) / len(v["auroc"])
                       for m, v in results.items()},
        "mean_aupr": {m: sum(v["aupr"]) / len(v["aupr"])
                      for m, v in results.items()},
        "auroc_by_budget": {m: [round(x, 4) for x in v["auroc"]]
                            for m, v in results.items()},
        "aupr_by_budget": {m: [round(x, 4) for x in v["aupr"]]
                           for m, v in results.items()},
        "multiset_proxy_mean_auroc": sum(ms_aurocs) / len(ms_aurocs),
        "adaptive": {"cap": ADAPTIVE_CAP, "mean_rollouts_used": mean_used,
                     "saving_frac": saving, "auroc": au_adapt,
                     "auroc_fixed16": au_fixed, "aupr": ap_adapt,
                     "aupr_fixed16": ap_fixed},
    }
    return summary


def main():
    test_signals()
    test_metrics()
    summary = run_benchmark()
    mean_au = summary["mean_auroc"]
    mean_ap = summary["mean_aupr"]
    # core claim: fusion beats every single-signal baseline on both metrics
    assert mean_au["turf"] > mean_au["dispersion"], mean_au
    assert mean_au["turf"] > mean_au["disagreement"], mean_au
    assert mean_au["turf"] > mean_au["sc"], mean_au
    assert mean_ap["turf"] > mean_ap["dispersion"], mean_ap
    assert mean_ap["turf"] > mean_ap["disagreement"], mean_ap
    assert mean_ap["turf"] > mean_ap["sc"], mean_ap
    # robustness: fusion gain survives the second disagreement proxy
    assert summary["multiset_proxy_mean_auroc"] > mean_au["dispersion"]
    assert summary["multiset_proxy_mean_auroc"] > mean_au["disagreement"]
    # adaptive: saves rollouts at a small AUROC cost (paper: 24% fewer,
    # AUROC -0.56pp); assert saving >= 15% and AUROC cost <= 2pp
    ad = summary["adaptive"]
    assert ad["saving_frac"] >= 0.15, ad
    assert ad["auroc"] >= ad["auroc_fixed16"] - 0.02, ad
    out_path = os.path.join(os.path.dirname(__file__), "..", "sessions",
                            "2026-12-04-2612.04571-turf", "results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("TURF CPU TEST PASSED")
    print(f"mean AUROC: TURF {mean_au['turf']:.3f} vs SC {mean_au['sc']:.3f}, "
          f"dispersion {mean_au['dispersion']:.3f}, "
          f"disagreement {mean_au['disagreement']:.3f}")
    print(f"mean AUPR:  TURF {mean_ap['turf']:.3f} vs SC {mean_ap['sc']:.3f}, "
          f"dispersion {mean_ap['dispersion']:.3f}, "
          f"disagreement {mean_ap['disagreement']:.3f}")
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()
