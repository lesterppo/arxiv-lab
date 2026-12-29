use kv_coverage::{parity_digest, run_soak, simulate_cache_policy, SplitMix64};

#[test]
fn splitmix64_deterministic() {
    let mut a = SplitMix64::new(12345);
    let mut b = SplitMix64::new(12345);
    for _ in 0..50 {
        assert_eq!(a.next_u64(), b.next_u64());
    }
}

#[test]
fn static_policies_identical_starvation() {
    let ent = simulate_cache_policy("entropy", 32, 64, 16, 42, 0.4, 0.65, 0.35, false);
    let di = simulate_cache_policy("d_i", 32, 64, 16, 42, 0.4, 0.65, 0.35, false);
    let ora = simulate_cache_policy("oracle_static", 32, 64, 16, 42, 0.4, 0.65, 0.35, false);
    assert_eq!(ent.worst_gap, 64.0);
    assert_eq!(di.worst_gap, 64.0);
    assert_eq!(ora.worst_gap, 64.0);
    assert!((ent.mean_gap - ora.mean_gap).abs() < 1e-9);
    assert!((ent.gini - ora.gini).abs() < 1e-9);
}

#[test]
fn rotate_beats_static_and_di_rotate_worsens_gap() {
    let rot = simulate_cache_policy("rotate", 32, 64, 16, 42, 0.4, 0.65, 0.35, false);
    let dir = simulate_cache_policy("d_i_rotate", 32, 64, 16, 42, 0.4, 0.65, 0.35, false);
    let ora = simulate_cache_policy("oracle_static", 32, 64, 16, 42, 0.4, 0.65, 0.35, false);
    assert!(rot.worst_gap <= 2.0);
    assert!(dir.worst_gap > rot.worst_gap);
    assert!(rot.agreement > ora.agreement);
}

#[test]
fn independent_soak_25000_cases_core_invariants() {
    let report = run_soak(25_000, 0x5A17_2612_4276_8001);
    assert_eq!(report.budget_failures, 0);
    assert_eq!(report.static_starve_failures, 0);
    assert_eq!(report.rotate_bound_failures, 0);
    // Gini ordering fails in short-horizon k=1 regimes (documented real finding, matching Python)
    assert!(report.gini_order_failures > 0);
}

#[test]
fn parity_digest_matches_python_2000_cases() {
    let digest = parity_digest(2_000, 261_242_768);
    assert_eq!(digest, "a53c9cf04219ff50");
}
