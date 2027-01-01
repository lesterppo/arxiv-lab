use seqpass::*;

#[test]
fn parity_digest_matches_python() {
    let values = parity_cases(2400, 20270101);
    assert_eq!(values.len(), 2400 * 4);
    // digest recorded in ../results.json from the Python implementation
    assert_eq!(format!("{:016x}", fnv1a_digest(&values)), "07492dd82a9122a3");
}

#[test]
fn estimator_edges() {
    assert_eq!(chen_estimator(16, 0, 8), 0.0);
    assert_eq!(chen_estimator(16, 16, 8), 1.0);
    assert_eq!(chen_estimator(16, 9, 8), 1.0);
    assert_eq!(indicator_estimator(None, 8), 0.0);
    assert_eq!(indicator_estimator(Some(9), 8), 0.0);
    assert_eq!(ipw_estimator(None, 8, &[0.5; 15]), 0.0);
    assert!((pass_at_k(0.5, 2) - 0.75).abs() < 1e-12);
    assert!(!endpoint_coverage_ok(&[0.9; 5], HORIZON, 0.0));
}

#[test]
#[should_panic]
fn ipw_gamma_zero_panics() {
    let mut gammas = [0.9f64; 15];
    gammas[2] = 0.0;
    ipw_estimator(Some(4), 8, &gammas);
}
