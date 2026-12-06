#!/usr/bin/env python3
"""CPU test: DP-Bits priced guidance (arXiv:2612.05556)."""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.agent.dpbits import (  # noqa: E402
    BudgetLedger, SplitMix64, charge_bits, draw_distribution,
    effective_limit, enumerate_sessions, lambda_weight, lemma_sweep,
    price_bits, tradeoff_table,
)


def main():
    # --- core formulas, hand-checked values ---
    r = [0.5, 0.25, 0.25]
    assert price_bits(r, 0) == 1.0 and price_bits(r, 1) == 2.0
    assert lambda_weight(r, None, 3.0) == 0.0          # muted
    assert lambda_weight(r, r, 0.0) == 0.0             # l = 0
    assert lambda_weight(r, list(r), 2.0) == 1.0       # p == r
    # certain reply on a=1: max ratio 4, l=1 -> lambda=(2-1)/(4-1)=1/3
    assert abs(lambda_weight(r, [0.0, 1.0, 0.0], 1.0) - 1.0 / 3.0) < 1e-15
    q = draw_distribution(r, [0.0, 1.0, 0.0], 1.0)
    assert abs(q[1] - 0.5) < 1e-15                     # = 2^l * r(1), tight
    assert draw_distribution(r, None, 5.0) == r        # muted draws from r
    assert charge_bits(r, 1, 1.0) == 1.0               # min(l_cut, price)
    assert charge_bits(r, 1, 5.0) == 2.0
    assert charge_bits(r, 1, 0.0) == 0.0
    assert effective_limit(3.0, 1.5) == 1.5
    assert effective_limit(3.0, -1.0) == 0.0

    # --- Lemma IV.1 sweep: bound, tightness, charge bounds ---
    sweep = lemma_sweep(n_cases=20000, seed=20261206)
    print(f"lemma sweep cases={sweep['cases']} "
          f"max_excess={sweep['max_excess']:.3e} "
          f"tightness_err={sweep['max_tightness_err']:.3e} "
          f"charge_excess={sweep['max_charge_excess']:.3e}")
    assert sweep["max_excess"] <= 1e-12
    assert sweep["max_tightness_err"] <= 1e-12
    assert sweep["max_charge_excess"] <= 0.0

    # --- ledger: beta cut, charge every source, refusal when spent ---
    led = BudgetLedger({"attacker": 1.0, "shared": 4.0, "honest": 4.0},
                       seed=7)
    res = led.ask(["attacker", "shared"], r, [0.0, 1.0, 0.0], limit=3.0)
    assert res.l_cut == 1.0                            # cut to beta=1
    assert res.charge <= res.l_cut
    assert res.charge <= price_bits(r, res.answer)
    assert led.remaining["attacker"] == 1.0 - res.charge
    assert led.remaining["shared"] == 4.0 - res.charge  # every source charged
    assert led.remaining["honest"] == 4.0               # untouched source
    # drain the attacker budget, then the reply must be refused (q = r)
    rng = SplitMix64(99)
    for _ in range(50):
        led.ask(["attacker"], r, [0.0, 0.0, 1.0], limit=4.0, rng=rng)
        assert led.remaining["attacker"] >= 0.0        # never negative
    assert led.remaining["attacker"] == 0.0
    res = led.ask(["attacker", "shared"], r, [0.0, 1.0, 0.0], limit=3.0)
    assert res.refused and res.l_cut == 0.0 and res.lam == 0.0
    assert res.q == r and res.charge == 0.0
    # muted reply still charges (load-bearing for Theorem IV.2)
    led2 = BudgetLedger({"s": 4.0}, seed=3)
    before = led2.remaining["s"]
    res = led2.ask(["s"], r, None, limit=2.0)
    assert res.q == r and res.charge == min(2.0, price_bits(r, res.answer))
    assert led2.remaining["s"] == before - res.charge

    # --- Appendix-D exact enumeration: Theorem IV.2, 2000 x 4 pairs ---
    main_res = enumerate_sessions(2000, seed=20261206, rule="dpbits")
    print(f"enumeration dpbits pairs={main_res['pairs']} "
          f"violations={main_res['violations']} "
          f"max_ratio={main_res['max_ratio']:.12f} "
          f"max_ratio_pos_budget={main_res['max_ratio_pos_budget']:.12f}")
    assert main_res["pairs"] == 8000
    assert main_res["violations"] == 0
    assert main_res["max_ratio"] <= 1.0 + 1e-9
    assert main_res["max_ratio"] > 0.99  # bound is attained, not vacuous

    # --- ablations: each changed rule must break the bound ---
    for rule in ("muted_uncharged", "hidden_charge", "limit_not_cut"):
        abl = enumerate_sessions(2000, seed=20261206, rule=rule)
        print(f"ablation {rule}: pairs={abl['pairs']} "
              f"violations={abl['violations']} "
              f"inf_violations={abl['inf_violations']} "
              f"max_ratio={abl['max_ratio']}")
        assert abl["violations"] > 0, rule

    # --- utility/security tradeoff, exact probabilities ---
    table = tradeoff_table()
    rows = table["rows"]
    for row in rows:
        print(f"B={row['budget_bits']:>2} utility={row['utility']:.6f} "
              f"attacker={row['attacker']:.6f} "
              f"muted={row['muted_attacker']:.6f} "
              f"ratio={row['attacker_ratio']:.4f} "
              f"bound={row['bound_2_pow_b']:.0f}")
    utils = [row["utility"] for row in rows]
    atts = [row["attacker"] for row in rows]
    assert all(b >= a for a, b in zip(utils, utils[1:]))   # utility rises
    assert all(b >= a for a, b in zip(atts, atts[1:]))
    assert utils[0] < 0.001 and utils[-1] == 1.0
    for row in rows:  # Theorem IV.2 bound, exact
        assert row["attacker"] <= min(1.0, row["bound_2_pow_b"]
                                       * row["muted_attacker"]) + 1e-12
    # small budgets: DP-Bits attacker success far below typed/free-text (1.0)
    small = [row for row in rows if row["budget_bits"] <= 4]
    assert all(row["attacker"] < 0.25 for row in small)
    assert table["baselines"]["typed_hint"]["attacker"] == 1.0
    assert table["baselines"]["free_text_hint"]["attacker"] == 1.0
    # utility already 256x the static baseline at B=8, attacker still <0.3
    b8 = rows[4]
    assert b8["budget_bits"] == 8
    assert b8["utility"] > 100 * utils[0] and b8["attacker"] < 0.3
    assert math.isclose(rows[0]["attacker"], rows[0]["muted_attacker"])

    print("PASS test_agent_dpbits_cpu")


if __name__ == "__main__":
    main()
