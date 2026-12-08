//! Unit tests, one per mechanism.

use f2r_rs::*;

#[test]
fn sequence_stopping_rule() {
    assert_eq!(first_to_repeat(&[0, 1, 0], 2), (Some(0), 3));
    assert_eq!(first_to_repeat(&[0, 0, 1], 2), (Some(0), 2));
    assert_eq!(first_to_repeat(&[0, 1, 2], 2), (None, 3));
    assert_eq!(first_to_repeat(&[5, 7, 5, 7, 5], 3), (Some(5), 5));
    assert_eq!(first_to_repeat(&[9], 1), (Some(9), 1));
    assert_eq!(first_to_repeat(&[], 2), (None, 0));
}

#[test]
fn majority_vote_ties_first_encountered() {
    assert_eq!(majority_vote(&[0, 1, 0]), Some(0));
    assert_eq!(majority_vote(&[1, 0]), Some(1));
    assert_eq!(majority_vote(&[2, 2, 1, 1, 0]), Some(2));
    assert_eq!(majority_vote(&[]), None);
}

#[test]
fn binary_closed_form_and_mv3_identity() {
    for p in [0.1, 0.3, 0.5, 0.7, 0.9] {
        let (acc, cost) = f2r_exact(p, 1.0 - p, 0.0, 2);
        assert!((acc - p * p * (3.0 - 2.0 * p)).abs() < 1e-12);
        assert!((acc - mv_exact(p, 1.0 - p, 0.0, 3)).abs() < 1e-12);
        assert!((2.0..=3.0).contains(&cost));
    }
}

#[test]
fn tail_invariance_and_cost_inflation() {
    let (acc0, cost0) = f2r_exact(0.6, 0.4, 0.0, 3);
    let (acc1, cost1) = f2r_exact(0.3, 0.2, 0.5, 3);
    assert!((acc0 - acc1).abs() < 1e-12);
    assert!((cost1 - 2.0 * cost0).abs() < 1e-9);
}

#[test]
fn symmetric_race_and_pass_at_1() {
    for m in 2..=5 {
        assert!((f2r_exact(0.4, 0.4, 0.2, m).0 - 0.5).abs() < 1e-12);
    }
    assert_eq!(f2r_exact(0.4, 0.35, 0.25, 1), (0.4, 1.0));
    assert!((mv_exact(0.4, 0.35, 0.25, 1) - 0.4).abs() < 1e-12);
}

#[test]
fn recovery_fraction_cases() {
    assert!((recovery_fraction(0.8, 0.7, 0.9).unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(recovery_fraction(0.8, 0.9, 0.9), None);
    assert_eq!(recovery_fraction(0.8, 0.95, 0.9), None);
}

#[test]
fn regime_a_headline_numbers() {
    let a = regime_exact(&regime_a());
    assert!((a.pass_at_1 - 0.7120).abs() < 1e-9);
    assert!(a.f2r[0].1 <= 3.0, "m2 cost {}", a.f2r[0].1);
    let rec2 = recovery_fraction(a.f2r[0].0, a.pass_at_1, a.mv65).unwrap();
    let rec_mv3 = recovery_fraction(a.mv3, a.pass_at_1, a.mv65).unwrap();
    assert!(rec2 >= 0.60 && rec2 >= rec_mv3 + 0.05);
    assert!(a.mv65 - a.f2r[3].0 <= 0.03 && a.f2r[3].1 / 65.0 <= 0.15);
}

#[test]
fn failure_boundaries() {
    let a = regime_exact(&regime_a());
    let c = regime_exact(&regime_c());
    let d = regime_exact(&regime_d());
    let rec_a = recovery_fraction(a.f2r[0].0, a.pass_at_1, a.mv65).unwrap();
    let rec_c = recovery_fraction(c.f2r[0].0, c.pass_at_1, c.mv65).unwrap();
    assert!(rec_c <= rec_a - 0.20, "C recovery {rec_c} vs A {rec_a}");
    assert!(d.f2r[0].1 > 5.0, "D cost {}", d.f2r[0].1);
}
