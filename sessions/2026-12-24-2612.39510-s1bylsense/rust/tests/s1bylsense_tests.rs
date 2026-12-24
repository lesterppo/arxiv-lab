use s1bylsense_lab::{
    compute_cutoff, estimated_invest, expected_improvement, expected_loss_reduction, gate_step,
    oracle_invest, parity_fnv1a_hex, pointwise_regret, run_verify_soak, should_finalize,
    stopping_thresholds,
};

#[test]
fn test_expected_improvement_and_cutoff() {
    assert!((expected_improvement(0.0, 0.4, 0.1) - 0.4).abs() < 1e-12);
    assert!((expected_improvement(1.0, 0.4, 0.1) - (-0.1)).abs() < 1e-12);
    assert!((compute_cutoff(0.4, 0.1, 0.0) - 0.8).abs() < 1e-12);
    assert!((compute_cutoff(0.4, 0.1, 0.15) - 0.5).abs() < 1e-12);
}

#[test]
fn test_pointwise_regret_and_high_lambda() {
    assert_eq!(oracle_invest(0.1, 0.4, 0.1, 0.05), 1);
    assert_eq!(estimated_invest(0.9, 0.4, 0.1, 0.05), 0);
    let r = pointwise_regret(0.1, 0.9, 0.4, 0.1, 0.05);
    assert!(r > 0.0 && r <= 0.5 * 0.8 + 1e-12);
    assert_eq!(pointwise_regret(0.0, 1.0, 0.4, 0.1, 0.6), 0.0);
}

#[test]
fn test_stopping_thresholds_and_crossing() {
    let (tp1, tm1) = stopping_thresholds(0.4, 0.1, 1.5, 1.0, 0.05);
    let (tp2, tm2) = stopping_thresholds(0.4, 0.1, 1.5, 1.0, 0.20);
    assert!(tp2 < tp1 && tm2 > tm1);
    let (tp_hi, tm_hi) = stopping_thresholds(0.4, 0.1, 1.0, 1.0, 0.35);
    assert!(tm_hi > tp_hi);
    for &vt in &[1i32, -1i32] {
        let elr = expected_loss_reduction(vt, 0.45, 0.4, 0.1, 1.5, 1.0);
        assert_eq!(elr <= 0.05, should_finalize(vt, 0.45, tp1, tm1));
    }
}

#[test]
fn test_gate_step_invariants() {
    assert_eq!(gate_step(0, false, 1, 0.01, 0.8, 0.2, 4), "invest_s2");
    assert_eq!(gate_step(0, false, 1, 0.99, 0.8, 0.2, 4), "invest_s2");
    assert_eq!(gate_step(0, true, 1, 0.15, 0.8, 0.2, 4), "early_reject");
    assert_eq!(gate_step(0, true, 1, 0.85, 0.8, 0.2, 4), "finalize_accept");
    assert_eq!(gate_step(0, true, 1, 0.50, 0.8, 0.2, 4), "invest_s2");
    assert_eq!(gate_step(4, true, -1, 0.50, 0.8, 0.2, 4), "finalize_reject");
}

#[test]
fn test_independent_seed_soak_30k() {
    let soak = run_verify_soak(987654321, 30000);
    assert_eq!(soak.prop21_violations, 0);
    assert_eq!(soak.high_lam_violations, 0);
    assert_eq!(soak.prop31_branch_mismatches, 0);
    assert_eq!(soak.lam_mono_violations, 0);
    assert_eq!(soak.pretest_bypasses, 0);
    // Paper finding independently reproduced in Rust: monotonicity violations
    // match out-of-unit-interval threshold counts identically!
    assert_eq!(soak.alpha_plus_mono_violations, soak.theta_minus_oob);
    assert_eq!(soak.alpha_minus_mono_violations, soak.theta_plus_oob);
}

#[test]
fn test_parity_digest_matches_python() {
    let digest = parity_fnv1a_hex(20261224, 2500);
    assert_eq!(digest, "ef84775727884e45");
}
