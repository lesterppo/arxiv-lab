//! Unit tests for the TURF mechanism (mirror the Python CPU test's
//! `test_signals` / `test_metrics`).

use turf_rs::*;

fn s(v: &str) -> String {
    v.to_string()
}

fn sv(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

#[test]
fn dispersion_edges() {
    assert_eq!(outcome_dispersion(&["a", "a", "a"]), 0.0);
    assert!((outcome_dispersion(&["a", "b", "c", "d"]) - 0.75).abs() < 1e-12);
    assert!((outcome_dispersion(&["a", "a", "b", "b"]) - 0.5).abs() < 1e-12);
    assert_eq!(outcome_dispersion::<&str>(&[]), 0.0);
    assert_eq!(entropy_dispersion(&["a", "a", "a"]), 0.0);
    assert!((entropy_dispersion(&["a", "b"]) - 1.0).abs() < 1e-12);
}

#[test]
fn disagreement_edges() {
    assert_eq!(
        response_disagreement(&sv(&["same words here", "same words here"])),
        0.0
    );
    assert_eq!(response_disagreement(&sv(&["a b c", "d e f"])), 1.0);
    assert_eq!(response_disagreement(&sv(&["only one"])), 0.0);
    assert_eq!(response_disagreement(&[]), 0.0);
    let d = response_disagreement(&sv(&["a b c d", "a b e f"]));
    assert!(d > 0.0 && d < 1.0);
    assert!((jaccard(&sv(&["a", "b"]), &sv(&["a", "b"])) - 1.0).abs() < 1e-12);
    assert_eq!(jaccard(&[], &[]), 1.0);
    assert_eq!(jaccard(&sv(&["a"]), &[]), 0.0);
    assert_eq!(modal_share::<String>(&[]), 0.0);
}

#[test]
fn fusion_monotone() {
    let zero = turf_score(&sv(&["a", "a"]), &sv(&["x y", "x y"]), 0.5);
    assert_eq!(zero, 0.0);
    assert!(
        (turf_score(&sv(&["a", "b"]), &sv(&["x y", "p q"]), 0.5) - 0.75).abs() < 1e-12
    );
    let base = turf_score(&sv(&["a", "a", "b"]), &sv(&["x y", "x y", "x y"]), 0.5);
    let more_disp = turf_score(&sv(&["a", "b", "c"]), &sv(&["x y", "x y", "x y"]), 0.5);
    assert!(more_disp > base);
    let more_dis = turf_score(&sv(&["a", "a", "b"]), &sv(&["x y", "p q", "r s"]), 0.5);
    assert!(more_dis > base);
    assert_eq!(self_consistency_risk(&sv(&["a", "a", "a"])), 0.0);
    assert!(self_consistency_risk(&sv(&["a", "b", "c"])) > 0.5);
    // empty outcomes -> 0.0
    assert_eq!(turf_score(&[], &sv(&["x y"]), 0.5), 0.0);
    let _ = s("unused");
}

#[test]
fn metrics_known_values() {
    assert!((auroc(&[0.1, 0.2, 0.9, 0.8], &[0, 0, 1, 1]).unwrap() - 1.0).abs() < 1e-12);
    assert!(
        (aupr(&[0.9, 0.8, 0.7, 0.1], &[1, 0, 1, 0]).unwrap() - (0.5 + 0.5 * 2.0 / 3.0)).abs()
            < 1e-12
    );
    assert!((auroc(&[0.5, 0.5, 0.5, 0.5], &[0, 0, 1, 1]).unwrap() - 0.5).abs() < 1e-12);
    assert!((auroc(&[0.1, 0.4, 0.35, 0.8], &[0, 0, 1, 1]).unwrap() - 0.75).abs() < 1e-12);
    assert!(auroc(&[0.1, 0.2], &[0, 0]).is_none());
    assert!(aupr(&[0.1, 0.2], &[0, 0]).is_none());
    assert!(beta_posterior_prob(15.0, 1.0, 0.8, true) > 0.95);
    assert!(beta_posterior_prob(1.0, 15.0, 0.5, false) > 0.95);
}

#[test]
fn stopping_rules() {
    assert!(adaptive_should_stop(&[true; 8], 3, 0.90, 0.75));
    assert!(!adaptive_should_stop(&[true; 5], 3, 0.90, 0.75));
    assert!(!adaptive_should_stop(&[false; 5], 3, 0.90, 0.75));
    assert!(!adaptive_should_stop(&[true, false], 3, 0.90, 0.75));
    assert!(!adaptive_should_stop(&[true, true, false, false], 3, 0.90, 0.75));
    assert!(rollout_agrees("ok:commit", "r1", "ok:commit+retry", "r2"));
    assert!(!rollout_agrees("ok:commit", "r1", "err:timeout", "r2"));
}

#[test]
fn rng_determinism() {
    let mut a = Rng::new(42);
    let mut b = Rng::new(42);
    for _ in 0..100 {
        assert_eq!(a.uniform().to_bits(), b.uniform().to_bits());
    }
    let mut c = Rng::new(43);
    assert_ne!(a.uniform().to_bits(), c.uniform().to_bits());
}
