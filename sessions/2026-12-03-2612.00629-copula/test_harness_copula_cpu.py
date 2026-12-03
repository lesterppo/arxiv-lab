"""CPU tests for arxiv_lab.harness.copula (arXiv:2612.00629).

Reproduces Copula's sharing mechanism on deterministic synthetic DAGs:
stochastic nodes with seeded draws, a numbered-cache baseline and the
Copula purpose-keyed sharing policy. No model calls, no network, pure
stdlib.

Paper numbers reproduced (seed 20261203, 5000 runs/pairs/sets):
  distribution: shared vs independent single-run outputs KS ~0.01,
    mean/var indistinguishable (paper: sharing never changes the
    distribution any one run sees, only the correlation)
  A/B difference: Var(D) ratio 0.58 (paper 0.51-0.59); pairs needed
    0.58x, shared pair costs 0.625x, matched-precision cost 0.36x
    (paper 0.51-0.59 -- the total beats the paper's band because
    the synthetic edit touches a single node; see the session README)
  replicate mean (R=8): Var(mean) ratio numbered 7.0, shared 7.8,
    replicate 1.0 (paper: sharing raises the variance of the mean
    of replicates; the numbered cache has the same flaw)
  savings: pipeline edit 0.44 of tokens, 2.25x sooner (paper
    0.39-0.49, 2.8x sooner); code-repair edit 0.35 tokens / 0.40 CPU
    (paper 0.34 / 0.39)
  non-model node: numbered cache (model calls only) re-executes the
    second run at full cost (ratio 1.0); Copula shares the non-model
    node too, second run costs 0.0

Run:  python3 tests/test_harness_copula_cpu.py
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

from arxiv_lab.harness import copula


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def main():
    # --- unit checks ------------------------------------------------
    rng1 = copula.SplitMix64(12345)
    rng2 = copula.SplitMix64(12345)
    _check([rng1.uniform() for _ in range(5)] ==
           [rng2.uniform() for _ in range(5)],
           "SplitMix64 is not deterministic")
    _check(abs(rng1.normal01()) < 6.0, "normal01 out of Irwin-Hall range")

    # Same seed, same run, twice.
    dag = copula.AB_DAG
    store = copula.Store(copula.CANONICAL_SEED)
    r1 = copula.run_dag(dag, "shared", store, copula.CANONICAL_SEED)
    store = copula.Store(copula.CANONICAL_SEED)
    r2 = copula.run_dag(dag, "shared", store, copula.CANONICAL_SEED)
    _check(r1["values"] == r2["values"] and
           r1["cost_tokens"] == r2["cost_tokens"],
           "run_dag is not deterministic")
    _check(r1["cost_tokens"] == 400 and r1["hits"] == 0,
           "cold shared run should execute all 4 nodes, 0 hits")

    # A second run on the same store is a pure cache hit.
    r3 = copula.run_dag(dag, "shared", store, copula.CANONICAL_SEED)
    _check(r3["values"] == r1["values"] and r3["cost_tokens"] == 0 and
           r3["hits"] == 4,
           "warm shared run should hit all 4 nodes at 0 cost")

    # Purpose mapping, and unknown policy/purpose rejected.
    _check(copula.policy_for_purpose("single") == "shared", "single")
    _check(copula.policy_for_purpose("ab") == "shared", "ab")
    _check(copula.policy_for_purpose("replicate") == "replicate",
           "replicate purpose")
    for bad in ("bogus",):
        try:
            copula.policy_for_purpose(bad)
            _check(False, "unknown purpose %r accepted" % bad)
        except ValueError:
            pass
        try:
            copula.run_dag(dag, bad, store, 1)
            _check(False, "unknown policy %r accepted" % bad)
        except ValueError:
            pass

    # Repeated identical calls inside one run (plan [0, 0]): the
    # numbered cache keeps them independent (the k-th call reads the
    # k-th stored sample); Copula sharing returns the same sample
    # (one sample per key -- a repeat that must be independent is a
    # replicate purpose, see the module docstring); independent draws
    # fresh twice.
    for policy, same in (("numbered", False), ("shared", True),
                         ("independent", False), ("replicate", False)):
        store = copula.Store(copula.CANONICAL_SEED)
        r = copula.run_dag(dag, policy, store, copula.CANONICAL_SEED,
                           plan=[0, 0])
        _check((r["call_values"][0] == r["call_values"][1]) == same,
               "%s repeated call: same=%s, expected same=%s"
               % (policy, r["call_values"][0] == r["call_values"][1],
                  same))

    # Seeding rule: a run seeded like its store re-draws the
    # store's first sample as its own first fresh draw (identical
    # SplitMix64 streams). With the 1000003 offset the values differ.
    store = copula.Store(copula.CANONICAL_SEED)
    r_same = copula.run_dag(dag, "numbered", store,
                            copula.CANONICAL_SEED, plan=[0, 1])
    _check(r_same["values"][0] == r_same["values"][1],
           "same-seed run/store should collide on the first draw")
    store = copula.Store(copula.CANONICAL_SEED)
    r_off = copula.run_dag(dag, "numbered", store,
                           copula.CANONICAL_SEED + 1000003, plan=[0, 1])
    _check(r_off["values"][0] != r_off["values"][1],
           "offset run seed should not collide with the store stream")

    # Analytic oracles on the experiment DAGs.
    _check(abs(copula.analytic_ab_var_ratio(dag, {copula.AB_CHANGED})
               - 4.0 / 7.0) < 1e-12,
           "analytic A/B var ratio should be 4/7")
    _check(abs(copula.analytic_replicate_ratio(dag, "numbered", 8)
               - 7.0) < 1e-12,
           "analytic numbered replicate ratio should be 7.0")
    _check(abs(copula.analytic_replicate_ratio(dag, "shared", 8)
               - 8.0) < 1e-12,
           "analytic shared replicate ratio should be 8.0")

    # --- experiment A: distribution unchanged by sharing ------------
    dist = copula.experiment_distribution()
    _check(dist["ks"] < 0.05,
           "KS=%.4f, expected < 0.05" % dist["ks"])
    _check(abs(dist["mean_shared"] - dist["mean_indep"]) < 0.15,
           "mean gap=%.4f, expected < 0.15"
           % abs(dist["mean_shared"] - dist["mean_indep"]))
    _check(0.90 < dist["var_ratio"] < 1.10,
           "var_ratio=%.4f, expected ~1.0" % dist["var_ratio"])
    _check(dist["shared_runs_identical"] is True,
           "two runs sharing one store should be identical")
    _check(dist["second_run_cost_tokens"] == 0 and
           dist["second_run_hits"] == 4,
           "second shared run should cost 0 tokens with 4 hits")

    # --- experiment B: A/B difference variance ----------------------
    ab = copula.experiment_ab()
    _check(0.48 < ab["var_ratio"] < 0.66,
           "A/B var_ratio=%.4f, expected ~0.57 (paper 0.51-0.59)"
           % ab["var_ratio"])
    _check(abs(ab["mean_diff_shared"] - copula.AB_DELTA) < 0.15,
           "shared mean diff=%.4f, expected ~0.5"
           % ab["mean_diff_shared"])
    _check(abs(ab["mean_diff_indep"] - copula.AB_DELTA) < 0.15,
           "independent mean diff=%.4f, expected ~0.5"
           % ab["mean_diff_indep"])
    _check(ab["pair_cost_ratio"] == 0.625,
           "shared pair should cost 5/8 of an independent pair")
    _check(0.28 < ab["matched_precision_cost_ratio"] < 0.45,
           "matched-precision cost ratio=%.4f"
           % ab["matched_precision_cost_ratio"])

    # --- experiment C: replicate-mean variance ----------------------
    rep = copula.experiment_replicates()
    _check(5.5 < rep["ratio_numbered"] < 8.5,
           "numbered replicate ratio=%.4f, expected ~7.0"
           % rep["ratio_numbered"])
    _check(6.5 < rep["ratio_shared"] < 9.5,
           "shared replicate ratio=%.4f, expected ~8.0"
           % rep["ratio_shared"])
    _check(0.85 < rep["ratio_replicate"] < 1.20,
           "replicate ratio=%.4f, expected ~1.0"
           % rep["ratio_replicate"])
    _check(rep["frac_sets_all_identical_shared"] == 1.0,
           "all shared replicate sets should be identical")
    _check(rep["frac_sets_all_identical_replicate"] == 0.0,
           "no replicate-purpose set should be identical")
    _check(rep["frac_sets_all_identical_independent"] == 0.0,
           "no independent set should be identical")

    # --- experiment D: savings --------------------------------------
    sav = copula.experiment_savings()
    pipe = sav["pipeline"]
    _check(0.39 < pipe["token_ratio"] < 0.49,
           "pipeline token ratio=%.4f, expected in paper band 0.39-0.49"
           % pipe["token_ratio"])
    _check(pipe["executed_edit"] == [5, 6, 7, 8],
           "pipeline edit should re-execute nodes 5-8, got %s"
           % pipe["executed_edit"])
    _check(2.0 < pipe["speedup"] < 2.5,
           "pipeline speedup=%.2f, expected ~2.25x (paper 2.8x)"
           % pipe["speedup"])
    rep_d = sav["repair"]
    _check(0.25 < rep_d["token_ratio"] < 0.45,
           "repair token ratio=%.4f, expected ~0.35 (paper 0.34)"
           % rep_d["token_ratio"])
    _check(0.30 < rep_d["cpu_ratio"] < 0.50,
           "repair cpu ratio=%.4f, expected ~0.40 (paper 0.39)"
           % rep_d["cpu_ratio"])
    _check(rep_d["executed_edit"] == [3, 5],
           "repair edit should re-execute nodes 3,5, got %s"
           % rep_d["executed_edit"])

    # --- experiment E: non-model node sharing -----------------------
    nm = copula.experiment_nonmodel()
    _check(nm["numbered"]["run2_cost_ratio"] == 1.0,
           "numbered second run should cost the full run (ratio 1.0)")
    _check(nm["numbered"]["a_identical"] is False,
           "numbered non-model node should be re-drawn")
    _check(nm["numbered"]["b_identical"] is False,
           "numbered downstream model call should re-execute")
    _check(nm["shared"]["run2_cost_ratio"] == 0.0,
           "shared second run should cost 0.0")
    _check(nm["shared"]["a_identical"] is True and
           nm["shared"]["b_identical"] is True,
           "shared non-model and downstream nodes should be identical")

    # --- property check: random DAGs vs the analytic oracle ---------
    # Five random parallel DAGs (random sds/kinds, random changed
    # subset): the measured A/B variance ratio must track the
    # analytic changed-variance fraction within 0.05.
    rng = copula.SplitMix64(copula.CANONICAL_SEED + 7)
    for trial in range(5):
        n_nodes = 3 + int(rng.uniform() * 4)
        nodes = []
        for j in range(n_nodes):
            sd = 0.5 + rng.uniform() * 2.0
            kind = "nonmodel" if rng.uniform() < 0.25 else "model"
            nodes.append(copula.Node("n%d" % j, kind, 0.0, sd, 100, 10))
        rdag = copula.Dag(nodes)
        changed = {j for j in range(n_nodes) if rng.uniform() < 0.5}
        if not changed:
            changed = {0}
        analytic = copula.analytic_ab_var_ratio(rdag, changed)
        d_s, d_i = [], []
        for i in range(2000):
            seed = copula.CANONICAL_SEED + 10000 * trial + i
            b, e = copula.run_ab_pair(rdag, seed, changed, 0.5, "shared")
            d_s.append(e["output"] - b["output"])
            b, e = copula.run_ab_pair(rdag, seed, changed, 0.5,
                                      "independent")
            d_i.append(e["output"] - b["output"])
        measured = copula._var(d_s) / copula._var(d_i)
        _check(abs(measured - analytic) < 0.05,
               "random DAG %d: measured %.4f vs analytic %.4f"
               % (trial, measured, analytic))

    # --- report ------------------------------------------------------
    full = {"distribution": dist, "ab": ab, "replicates": rep,
            "savings": sav, "nonmodel": nm}
    out_path = os.path.join(_here, "results.json")
    with open(out_path, "w") as f:
        json.dump(full, f, indent=2, sort_keys=True)
    print("Copula (arXiv:2612.00629), seed %d" % copula.CANONICAL_SEED)
    print("  A distribution: KS=%.4f mean %.4f vs %.4f var ratio %.4f; "
          "shared runs identical, 2nd run 0 tokens"
          % (dist["ks"], dist["mean_shared"], dist["mean_indep"],
             dist["var_ratio"]))
    print("  B A/B: Var(D) ratio %.4f (analytic %.4f, paper 0.51-0.59); "
          "mean diff %.4f vs %.4f (true %.1f); pair cost %.3f; "
          "matched-precision cost %.4f"
          % (ab["var_ratio"], ab["analytic_var_ratio"],
             ab["mean_diff_shared"], ab["mean_diff_indep"],
             ab["true_delta"], ab["pair_cost_ratio"],
             ab["matched_precision_cost_ratio"]))
    print("  C replicates (R=%d): Var(mean) ratio numbered %.2f "
          "(analytic %.1f), shared %.2f (analytic %.1f), "
          "replicate %.2f; identical sets shared %.1f replicate %.1f"
          % (rep["n_reps"], rep["ratio_numbered"],
             rep["analytic_ratio_numbered"], rep["ratio_shared"],
             rep["analytic_ratio_shared"], rep["ratio_replicate"],
             rep["frac_sets_all_identical_shared"],
             rep["frac_sets_all_identical_replicate"]))
    print("  D savings: pipeline token ratio %.4f (paper 0.39-0.49), "
          "speedup %.2fx (paper 2.8x); repair tokens %.2f CPU %.2f "
          "(paper 0.34 / 0.39)"
          % (pipe["token_ratio"], pipe["speedup"],
             rep_d["token_ratio"], rep_d["cpu_ratio"]))
    print("  E non-model: numbered 2nd-run cost ratio %.1f, shared %.1f"
          % (nm["numbered"]["run2_cost_ratio"],
             nm["shared"]["run2_cost_ratio"]))
    print("results -> %s" % out_path)
    print("PASS")


if __name__ == "__main__":
    main()
