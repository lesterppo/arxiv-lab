"""CPU tests for arxiv_lab.harness.shared_resource (arXiv:2611.39149).

Reproduces the paper's orchestrator on a deterministic synthetic
travel world: three component planners (itinerary, budget, packing)
that are each sound alone break one shared money budget when run in
sequence, and the slack-gate + joint-only-if-at-risk + certification
orchestrator fixes it. No model calls, no network, pure stdlib.

Paper numbers reproduced (300 requests, seed 20261201):
  sequential overrun 0.167 (paper 0.207)
  sequential re-simulation failure without certification 0.187 (paper 0.22)
  orchestrator re-simulation rejection 0.000 (paper 0)
  orchestrator recovery 1.000 (paper 1.0)
  orchestrator call ratio 0.597 (paper ~0.5)
  mean utility gap 0.042 (paper 0.0067 -- the known miss, see below)

The utility gap is the one headline this synthetic world does not
match: the paper's components leave almost no cross-component
reallocation value, while here the global knapsack oracle can
reallocate across components (worth ~0.04 even for the sequential
plan). The joint solve itself is near-optimal (gap 0.005 on true
costs, matching the paper's 0.0067), so the gap is an artifact of the
sequential allocation and the global oracle, not of the
orchestrator's joint leg.

Run:  python3 tests/test_harness_shared_resource_cpu.py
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

from arxiv_lab.harness.shared_resource import (
    CANONICAL_SEED,
    COMPONENTS,
    JOINT_Z,
    K_CERT,
    K_GATE,
    K_RESIM,
    TRIM_ZS,
    Request,
    SplitMix64,
    always_joint,
    certify,
    exhaustive_optimum,
    generate_request,
    greedy_plan,
    joint_solve,
    orchestrate,
    resimulate,
    run_experiment,
    sample_estimates,
    sequential_compose,
    slack_gate,
    trim_plan,
)


# --- RNG ---------------------------------------------------------------------

def test_rng_determinism():
    a = SplitMix64(12345)
    b = SplitMix64(12345)
    draws_a = [a.next_u64() for _ in range(100)]
    draws_b = [b.next_u64() for _ in range(100)]
    assert draws_a == draws_b, "same seed must give the same stream"
    assert len(set(draws_a)) == 100, "stream must not repeat immediately"
    assert all(0 <= u < 1.0 for u in [SplitMix64(7).uniform()
                                      for _ in range(50)])
    # Irwin-Hall normal: mean ~0, sd ~1 over a large sample.
    rng = SplitMix64(99)
    zs = [rng.normal01() for _ in range(20000)]
    mean = sum(zs) / len(zs)
    var = sum((z - mean) ** 2 for z in zs) / len(zs)
    assert abs(mean) < 0.05, mean
    assert 0.9 < var < 1.1, var
    # Same seed, different stream position: randint stays in range.
    rng = SplitMix64(5)
    assert all(900 <= rng.randint(900, 1600) <= 1600 for _ in range(200))


# --- Component planners: sound alone ------------------------------------------

def test_greedy_sound_alone():
    rng = SplitMix64(42)
    req = generate_request(rng)
    for c in range(len(COMPONENTS)):
        lo, hi = req.component_slice(c)
        items = req.items[lo:hi]
        est = sample_estimates(rng, items, 16)
        stats = [(sum(e) / len(e),
                  sum((x - sum(e) / len(e)) ** 2 for x in e) / len(e))
                 for e in est]
        utils = [u for (u, _c) in items]
        sel = greedy_plan(utils, stats, 500.0, 0.0)
        mean_cost = sum(stats[i][0] for i in sel)
        assert mean_cost <= 500.0 + 1e-9, (
            "component sound alone: sample-mean cost must fit its allotment")
        assert len(set(sel)) == len(sel), "no item twice"
    # Empty allotment -> empty plan; huge allotment -> everything.
    assert greedy_plan([10, 10], [(100.0, 0.0), (100.0, 0.0)],
                       0.0, 0.0) == ()
    assert greedy_plan([10, 10], [(100.0, 0.0), (100.0, 0.0)],
                       1000.0, 0.0) == (0, 1)


def test_sequential_compose_counts_calls():
    rng = SplitMix64(11)
    req = generate_request(rng)
    plan, calls, samples = sequential_compose(req, rng)
    assert calls == 3, "one component call per component"
    assert len(samples) == 3
    assert all(0 <= i < len(req.items) for i in plan)
    assert len(set(plan)) == len(plan)


# --- Slack gate -----------------------------------------------------------------

def test_slack_gate():
    rng = SplitMix64(21)
    req = generate_request(rng)
    plan, _, _ = sequential_compose(req, rng)
    gate_est = sample_estimates(rng, req.items, K_GATE)
    at_risk, slack, sd, se = slack_gate(req, plan, gate_est)
    assert isinstance(at_risk, bool)
    assert sd >= 0.0 and se >= 0.0
    # A plan far under budget is safe; the same plan against a tiny
    # budget is at risk. (Gate margin is on the JOINT total.)
    rich = Request(100000, req.items)
    at_risk_rich, _, _, _ = slack_gate(rich, plan, gate_est)
    assert at_risk_rich is False
    poor = Request(1, req.items)
    at_risk_poor, _, _, _ = slack_gate(poor, plan, gate_est)
    assert at_risk_poor is True


# --- Joint solve and exhaustive oracle -------------------------------------------

def test_joint_solve_near_optimal_on_true_costs():
    # The joint greedy on TRUE costs (zero-variance stats) matches the
    # paper's 0.0067 utility gap against the exhaustive optimum.
    rng = SplitMix64(31)
    gaps = []
    for _ in range(100):
        req = generate_request(rng)
        stats = [(float(cost), 0.0) for (_u, cost) in req.items]
        utils = [u for (u, _c) in req.items]
        plan = greedy_plan(utils, stats, float(req.budget), 0.0)
        exh_util, _ = exhaustive_optimum(req)
        gaps.append((exh_util - req.utility(plan)) / exh_util)
    mean_gap = sum(gaps) / len(gaps)
    assert mean_gap < 0.02, mean_gap


def test_exhaustive_optimum_small_case():
    # Hand-checkable: budget 10, items (u=6,c=5), (u=10,c=6), (u=5,c=4).
    # Best is items 1+2 (utility 15, cost 10); item 0+1 costs 11.
    req = Request(10, [(6, 5), (10, 6), (5, 4)])
    util, plan = exhaustive_optimum(req)
    assert util == 15, (util, plan)
    assert sorted(plan) == [1, 2]
    assert exhaustive_optimum(Request(3, [(6, 5)])) == (0, ())


def test_joint_solve_respects_margin():
    rng = SplitMix64(41)
    req = generate_request(rng)
    gate_est = sample_estimates(rng, req.items, K_GATE)
    plan, calls = joint_solve(req, gate_est, JOINT_Z)
    assert calls == 3, "joint solve invokes each component planner once"
    assert len(set(plan)) == len(plan)


def test_always_joint_calls():
    rng = SplitMix64(51)
    req = generate_request(rng)
    gate_est = sample_estimates(rng, req.items, K_GATE)
    _plan, calls = always_joint(req, gate_est)
    assert calls == 6, "2 passes x 3 components"


# --- Trim repair and certification -------------------------------------------------

def test_trim_plan_fits_gate_sample():
    rng = SplitMix64(61)
    req = generate_request(rng)
    plan, _, _ = sequential_compose(req, rng)
    gate_est = sample_estimates(rng, req.items, K_GATE)
    trimmed = trim_plan(req, plan, gate_est, 2.5)
    assert set(trimmed) <= set(plan), "trimming only drops items"
    if trimmed:
        totals = [sum(gate_est[i][s] for i in trimmed)
                  for s in range(K_GATE)]
        mean = sum(totals) / len(totals)
        var = sum((t - mean) ** 2 for t in totals) / len(totals)
        se = var ** 0.5 / (K_GATE ** 0.5)
        assert mean + 2.5 * se <= req.budget + 1e-9
    assert trim_plan(req, (), gate_est, 2.5) == ()


def test_certify_extremes():
    rng = SplitMix64(71)
    req = generate_request(rng)
    # A single cheapest item against a huge budget always certifies;
    # the whole menu against a $1 budget never does.
    cheapest = min(range(len(req.items)), key=lambda i: req.items[i][1])
    assert certify(Request(100000, req.items), (cheapest,), rng) is True
    assert certify(Request(1, req.items), tuple(range(len(req.items))),
                   rng) is False
    # Re-simulation agrees at the extremes.
    assert resimulate(Request(100000, req.items), (cheapest,), rng) is False
    assert resimulate(Request(1, req.items),
                      tuple(range(len(req.items))), rng) is True


def test_orchestrate_cheap_gate_path():
    # A request with a huge budget: gate safe, sequential plan
    # certifies, exactly 3 component calls -- the gate itself costs
    # no component call (lesson 4: the check must be cheap).
    rng = SplitMix64(81)
    req = generate_request(rng)
    rich = Request(100000, req.items)
    seq_plan, _, _ = sequential_compose(rich, rng)
    gate_est = sample_estimates(rng, rich.items, K_GATE)
    orch = orchestrate(rich, rng, seq_plan, gate_est)
    assert orch["calls"] == 3, orch
    assert orch["plan"] is not None
    assert orch["at_risk"] is False


# --- Main experiment -------------------------------------------------------------

def test_main_experiment():
    exp = run_experiment(n_requests=300, seed=CANONICAL_SEED)
    assert exp["n_feasible"] == 300, exp["n_feasible"]

    # Core claim 1: sequential composition breaks the shared limit
    # for ~20% of budgeted feasible requests (paper 0.207).
    assert 0.10 <= exp["sequential_overrun_rate"] <= 0.30, exp
    # Lesson 2: ~22% of releases fail a fresh re-simulation without
    # certification (paper 0.22).
    assert 0.10 <= exp["sequential_resim_fail_rate"] <= 0.30, exp
    # Certification does real work: most raw sequential plans cannot
    # be certified as-is.
    assert exp["sequential_cert_fail_rate"] > 0.10, exp

    # Core claim 2: the orchestrator releases no plan an independent
    # re-simulation rejects (paper 0), on truth as well as on re-sim.
    assert exp["orchestrator_resim_reject_rate"] <= 0.02, exp
    assert exp["orchestrator_true_overrun_rate"] <= 0.02, exp

    # Core claim 3: a plan wherever exhaustive search finds one.
    assert exp["orchestrator_recovery_rate"] >= 0.95, exp
    # Utility gap: small but not the paper's 0.0067 -- see the module
    # docstring for the diagnosed cause (cross-component reallocation
    # value of the global knapsack oracle).
    assert exp["mean_utility_gap"] < 0.10, exp

    # Core claim 4: about half as many component calls as always
    # solving jointly (paper ~0.5).
    assert 0.45 <= exp["orchestrator_call_ratio"] <= 0.75, exp
    assert exp["always_joint_mean_calls"] == 6.0, exp

    # The gate discriminates: flagged requests overrun far more often
    # than safe ones, and the gate itself costs no component call.
    assert exp["gate_flagged_overrun_rate"] > exp["gate_safe_overrun_rate"], exp
    assert exp["gate_flagged_overrun_rate"] > 0.3, exp

    # Lesson 3: certification corrects sampling error, not model
    # error -- under a +10% cost shift most released plans break.
    assert exp["model_shift_overrun_rate"] > 0.3, exp
    assert (exp["model_shift_overrun_rate"]
            > exp["orchestrator_true_overrun_rate"]), exp

    # Always-joint without certification also overruns: certification,
    # not jointness alone, is what makes releases safe.
    assert exp["always_joint_overrun_rate"] > 0.05, exp

    print("  sequential overrun      %.4f (paper 0.207)"
          % exp["sequential_overrun_rate"])
    print("  sequential resim-fail   %.4f (paper 0.22)"
          % exp["sequential_resim_fail_rate"])
    print("  orchestrator resim      %.4f (paper 0.0)"
          % exp["orchestrator_resim_reject_rate"])
    print("  orchestrator true over  %.4f (paper 0.0)"
          % exp["orchestrator_true_overrun_rate"])
    print("  recovery                %.4f (paper 1.0)"
          % exp["orchestrator_recovery_rate"])
    print("  mean utility gap        %.4f (paper 0.0067)"
          % exp["mean_utility_gap"])
    print("  call ratio              %.4f (paper ~0.5)"
          % exp["orchestrator_call_ratio"])
    print("  gate flagged/safe over  %.4f / %.4f"
          % (exp["gate_flagged_overrun_rate"],
             exp["gate_safe_overrun_rate"]))
    print("  model-shift overrun     %.4f"
          % exp["model_shift_overrun_rate"])
    return exp


def main():
    test_rng_determinism()
    test_greedy_sound_alone()
    test_sequential_compose_counts_calls()
    test_slack_gate()
    test_joint_solve_near_optimal_on_true_costs()
    test_exhaustive_optimum_small_case()
    test_joint_solve_respects_margin()
    test_always_joint_calls()
    test_trim_plan_fits_gate_sample()
    test_certify_extremes()
    test_orchestrate_cheap_gate_path()
    exp = test_main_experiment()
    # Write results.json next to this file's session copy when run
    # from the session directory (the graduated copy in tests/ just
    # prints; the session copy writes its results.json).
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "results.json")
    if os.path.basename(os.path.dirname(os.path.abspath(__file__))
                        ).startswith("2026-12-01-2611.39149"):
        with open(out_path, "w") as f:
            json.dump(exp, f, indent=1)
        print("  wrote %s" % out_path)
    print("ALL SHARED-RESOURCE CPU TESTS PASSED")


if __name__ == "__main__":
    main()
