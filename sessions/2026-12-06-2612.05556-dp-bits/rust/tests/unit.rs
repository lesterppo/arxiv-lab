//! Unit tests per DP-Bits mechanism (arXiv:2612.05556).
use dpbits_rs::*;

#[test]
fn price_and_charge() {
    let r = [0.5, 0.25, 0.25];
    assert_eq!(price_bits(&r, 0), 1.0);
    assert_eq!(price_bits(&r, 1), 2.0);
    assert_eq!(charge_bits(&r, 1, 1.0), 1.0);
    assert_eq!(charge_bits(&r, 1, 5.0), 2.0);
    assert_eq!(charge_bits(&r, 1, 0.0), 0.0);
}

#[test]
fn lambda_cases() {
    let r = [0.5, 0.25, 0.25];
    assert_eq!(lambda_weight(&r, None, 3.0), 0.0); // muted
    assert_eq!(lambda_weight(&r, Some(&r), 0.0), 0.0); // l = 0
    assert_eq!(lambda_weight(&r, Some(&r), 2.0), 1.0); // p == r
    let certain = [0.0, 1.0, 0.0];
    assert!((lambda_weight(&r, Some(&certain), 1.0) - 1.0 / 3.0).abs() < 1e-15);
    // large limit: reply passes through
    assert_eq!(lambda_weight(&r, Some(&certain), 8.0), 1.0);
}

#[test]
fn draw_distribution_lemma_and_tightness() {
    let r = [0.5, 0.25, 0.25];
    assert_eq!(draw_distribution(&r, None, 5.0), r.to_vec());
    let q = draw_distribution(&r, Some(&[0.0, 1.0, 0.0]), 1.0);
    assert!((q[1] - 0.5).abs() < 1e-15); // 2^l * r(1), tight
    assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    for a in 0..3 {
        assert!(q[a] <= 2.0 * r[a] + 1e-15);
    }
}

#[test]
fn effective_limit_cut() {
    assert_eq!(effective_limit(3.0, 1.5), 1.5);
    assert_eq!(effective_limit(3.0, 9.0), 3.0);
    assert_eq!(effective_limit(3.0, -1.0), 0.0);
}

#[test]
fn ledger_beta_charge_and_refusal() {
    let r = [0.5, 0.25, 0.25];
    let mut led = BudgetLedger::new(
        &[("attacker", 1.0), ("shared", 4.0), ("honest", 4.0)],
        7,
    );
    let res = led.ask(&["attacker", "shared"], &r, Some(&[0.0, 1.0, 0.0]), 3.0);
    assert_eq!(res.l_cut, 1.0); // cut to beta
    assert!(res.charge <= res.l_cut && res.charge <= price_bits(&r, res.answer));
    assert_eq!(led.remaining["attacker"], 1.0 - res.charge);
    assert_eq!(led.remaining["shared"], 4.0 - res.charge); // every source
    assert_eq!(led.remaining["honest"], 4.0);
    for _ in 0..50 {
        led.ask(&["attacker"], &r, Some(&[0.0, 0.0, 1.0]), 4.0);
        assert!(led.remaining["attacker"] >= 0.0);
    }
    assert_eq!(led.remaining["attacker"], 0.0);
    let res = led.ask(&["attacker", "shared"], &r, Some(&[0.0, 1.0, 0.0]), 3.0);
    assert!(res.refused && res.l_cut == 0.0 && res.lam == 0.0);
    assert_eq!(res.q, r.to_vec());
    assert_eq!(res.charge, 0.0);
}

#[test]
fn ledger_muted_still_charges() {
    let r = [0.5, 0.25, 0.25];
    let mut led = BudgetLedger::new(&[("s", 4.0)], 3);
    let res = led.ask(&["s"], &r, None, 2.0);
    assert_eq!(res.q, r.to_vec());
    assert_eq!(res.charge, 2.0f64.min(price_bits(&r, res.answer)));
    assert_eq!(led.remaining["s"], 4.0 - res.charge);
}

#[test]
fn draw_determinism() {
    let q = [0.4, 0.29, 0.29, 0.02];
    let seq = |seed| {
        let mut rng = SplitMix64::new(seed);
        (0..100).map(|_| draw_answer(&q, &mut rng)).collect::<Vec<_>>()
    };
    assert_eq!(seq(20261206), seq(20261206));
    assert_ne!(seq(20261206), seq(1));
}

#[test]
fn enumeration_small_and_ablations() {
    let main = enumerate_sessions(200, 20261206, Rule::DpBits, 4);
    assert_eq!(main.pairs, 800);
    assert_eq!(main.violations, 0);
    assert!(main.max_ratio <= 1.0 + 1e-9);
    for rule in [Rule::MutedUncharged, Rule::HiddenCharge, Rule::LimitNotCut] {
        let abl = enumerate_sessions(200, 20261206, rule, 4);
        assert!(abl.violations > 0, "{}", rule.name());
    }
}

#[test]
fn tradeoff_bounds_and_monotonicity() {
    let rows = tradeoff_table(&[0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]);
    assert!(rows.windows(2).all(|w| w[1].utility >= w[0].utility));
    assert!(rows.windows(2).all(|w| w[1].attacker >= w[0].attacker));
    for row in &rows {
        assert!(row.attacker <= (row.bound_2_pow_b * row.muted_attacker).min(1.0) + 1e-12);
    }
    assert!(rows[0].utility < 0.001 && rows[6].utility == 1.0);
    assert!((rows[0].attacker - rows[0].muted_attacker).abs() < 1e-15);
}
