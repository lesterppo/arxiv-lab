#!/usr/bin/env python3
"""LazySweep (arXiv:2612.28038) bounded live test, CPU.

PREREGISTRATION (fixed before the final run, 2026-12-18; a small
prototype with different regimes was used to check the simulator
discriminates):
- Synthetic sessions: 200 calls, one tool result per call (lognormal,
  median 300 tokens, sigma 0.9), death lag uniform 1-40 calls
  (out-of-order death), base live context in {20k, 40k, 80k}.
  60 sessions per (base, rho), rho in {0.02, 0.05, 0.1, 0.2}
  (cache read 5-50x cheaper than recompute). 960 sessions total.
- Policies: LazySweep (rent-paid >= current sweep price), exact
  hindsight optimum (segment DP), fixed-period sweep with k tuned per
  (base, rho) on the same population mean (generous to fixed: the
  paper tunes per price ratio only), eager (sweep every call), never.
- Metric: total cost ratio vs optimal total cost (total includes the
  common cache-read of live tokens); variable-cost ratio secondary.
- Criteria (exactly one verdict):
  INCONCLUSIVE = eager and never both within 20% of optimal on pooled
    mean (regime does not discriminate scheduling).
  SUPPORTED = LazySweep pooled mean total ratio <= 1.07, every regime
    mean <= 1.10, and LazySweep pooled mean beats population-tuned
    fixed.
  NEGATIVE = LazySweep pooled mean worse than fixed, or > 1.15.
  PARTIAL = anything in between.
"""
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lazysweep import (  # noqa: E402
    fixed_sweep, generate_session, lazy_sweep, optimal_variable_cost,
    total_cost, variable_cost)

BASES = [20000, 40000, 80000]
RHOS = [0.02, 0.05, 0.1, 0.2]
KS = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200]
N_SESSIONS = 60


def main():
    regimes = []
    pooled = {k: [] for k in ("lazy", "fixed", "eager", "never")}
    pooled_var_lazy = []
    for base in BASES:
        for rho in RHOS:
            rng = random.Random(20261218 + base + int(rho * 1000))
            sessions = [generate_session(rng, base_live=base)
                        for _ in range(N_SESSIONS)]
            data = []
            for live, dead in sessions:
                opt_var = optimal_variable_cost(live, dead, rho)
                common = rho * sum(live)
                data.append((live, dead, opt_var, common))
            # population-tuned fixed k (mean total ratio)
            best_k, best_mean = None, None
            for k in KS:
                ratios = [(common + variable_cost(live, dead, rho,
                                                   fixed_sweep(len(live), k)))
                          / (common + opt_var)
                          for live, dead, opt_var, common in data]
                m = statistics.mean(ratios)
                if best_mean is None or m < best_mean:
                    best_k, best_mean = k, m
            ratios = {k: [] for k in pooled}
            var_lazy = []
            for live, dead, opt_var, common in data:
                opt_total = common + opt_var
                lazy = lazy_sweep(live, dead, rho)
                ratios["lazy"].append(
                    total_cost(live, dead, rho, lazy) / opt_total)
                var_lazy.append(
                    variable_cost(live, dead, rho, lazy) / opt_var
                    if opt_var > 0 else 1.0)
                ratios["fixed"].append(
                    total_cost(live, dead, rho,
                               fixed_sweep(len(live), best_k)) / opt_total)
                ratios["eager"].append(
                    total_cost(live, dead, rho,
                               list(range(len(live)))) / opt_total)
                ratios["never"].append(
                    total_cost(live, dead, rho, []) / opt_total)
            regime = dict(base_live=base, rho=rho, best_fixed_k=best_k)
            for name, vals in ratios.items():
                regime[name] = dict(mean=round(statistics.mean(vals), 4),
                                    max=round(max(vals), 4))
                pooled[name] += vals
            regime["lazy_var_ratio_mean"] = round(
                statistics.mean(var_lazy), 4)
            pooled_var_lazy += var_lazy
            regimes.append(regime)
            print(base, rho, "k=", best_k,
                  {k: regime[k]["mean"] for k in ratios},
                  "lazy_var", regime["lazy_var_ratio_mean"], flush=True)

    summary = {name: dict(mean=round(statistics.mean(vals), 4),
                          max=round(max(vals), 4))
               for name, vals in pooled.items()}
    summary["lazy_var_ratio_mean"] = round(
        statistics.mean(pooled_var_lazy), 4)
    regime_lazy_max_mean = max(r["lazy"]["mean"] for r in regimes)
    discriminates = (summary["eager"]["mean"] > 1.2
                     or summary["never"]["mean"] > 1.2)
    if not discriminates:
        verdict = "INCONCLUSIVE"
    elif (summary["lazy"]["mean"] <= 1.07
          and regime_lazy_max_mean <= 1.10
          and summary["lazy"]["mean"] < summary["fixed"]["mean"]):
        verdict = "SUPPORTED"
    elif (summary["lazy"]["mean"] >= summary["fixed"]["mean"]
          or summary["lazy"]["mean"] > 1.15):
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    # Secondary (not part of verdict): fixed k tuned per rho only,
    # across bases -- the paper's tuning protocol.
    secondary = {}
    for rho in RHOS:
        data = []
        for base in BASES:
            rng = random.Random(20261218 + base + int(rho * 1000))
            for _ in range(N_SESSIONS):
                live, dead = generate_session(rng, base_live=base)
                data.append((live, dead,
                             optimal_variable_cost(live, dead, rho),
                             rho * sum(live)))
        best_k = min(KS, key=lambda k: statistics.mean(
            [(c + variable_cost(l, d, rho, fixed_sweep(len(l), k)))
             / (c + o) for l, d, o, c in data]))
        secondary[str(rho)] = dict(
            best_k=best_k,
            fixed_rho_only_mean=round(statistics.mean(
                [(c + variable_cost(l, d, rho,
                                    fixed_sweep(len(l), best_k)))
                 / (c + o) for l, d, o, c in data]), 4),
            lazy_mean=round(statistics.mean(
                [total_cost(l, d, rho, lazy_sweep(l, d, rho)) / (c + o)
                 for l, d, o, c in data]), 4))
    print("secondary fixed-per-rho-only:", secondary)
    results = dict(n_sessions=len(pooled["lazy"]), regimes=regimes,
                   secondary_fixed_tuned_per_rho_only=secondary,
                   pooled=summary,
                   regime_lazy_max_mean=regime_lazy_max_mean,
                   verdict=verdict)
    out = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(dict(pooled=summary,
                          regime_lazy_max_mean=regime_lazy_max_mean,
                          verdict=verdict), indent=2))


if __name__ == "__main__":
    main()
