use audit_starvation::{compute_parity_digest, rank_policy, solve_robust_lp, tv_distance};

#[test]
fn test_rank_policy_ties_and_bounds() {
    let scores = [1.0, 1.0, 0.5, 0.0];
    let masses = [0.25, 0.25, 0.25, 0.25];
    let pi = rank_policy(&scores, &masses, 0.30);
    let rate: f64 = masses.iter().zip(pi.iter()).map(|(m, p)| m * p).sum();
    assert!((rate - 0.30).abs() < 1e-12);
    assert!((pi[0] - 0.60).abs() < 1e-12);
    assert!((pi[1] - 0.60).abs() < 1e-12);
    assert_eq!(pi[2], 0.0);
    assert_eq!(pi[3], 0.0);
}

#[test]
fn test_lp_uniform_lower_bound_and_vertex_structure() {
    let f_types = vec![
        vec![0.1, 0.2, 0.3, 0.4],
        vec![0.4, 0.3, 0.2, 0.1],
    ];
    let weights = vec![0.5, 0.5];
    let masses = vec![0.25, 0.25, 0.25, 0.25];
    let sol = solve_robust_lp(&f_types, &weights, &masses, 0.25, 1.0, 0.0);
    assert!(sol.audit_rate <= 0.25 + 1e-8);
    assert!(sol.z_opt >= 0.25 - 1e-8);
    assert!(sol.fractional_strata <= f_types.len());
}

#[test]
fn test_kappa_spread_penalty_reduces_spread() {
    let f_types = vec![
        vec![0.05, 0.15, 0.30, 0.50],
        vec![0.50, 0.25, 0.15, 0.10],
    ];
    let weights = vec![0.5, 0.5];
    let masses = vec![0.25, 0.25, 0.25, 0.25];
    let s0 = solve_robust_lp(&f_types, &weights, &masses, 0.20, 1.0, 0.0);
    let s1 = solve_robust_lp(&f_types, &weights, &masses, 0.20, 1.0, 0.20);
    assert!(s1.spread <= s0.spread + 1e-7);
    assert!(s1.audit_rate <= 0.20 + 1e-8);
}

#[test]
fn test_tv_distance_properties() {
    let p = [0.2, 0.3, 0.5];
    let q = [0.2, 0.3, 0.5];
    let r = [0.0, 0.0, 1.0];
    assert!((tv_distance(&p, &q)).abs() < 1e-12);
    assert!((tv_distance(&p, &r) - 0.5).abs() < 1e-12);
}

#[test]
fn test_python_parity_digest_exact_match() {
    let digest = compute_parity_digest(2048, 0x9A8B_7C6D_4127_6001);
    assert_eq!(digest, "827dd5edb060d1c3");
}
