//! Verify binary: parity digest + estimator spot checks.
use seqpass::*;

fn main() {
    let values = parity_cases(2400, 20270101);
    println!("parity_cases={}", values.len() / 4);
    println!("parity_digest_fnv1a={:016x}", fnv1a_digest(&values));
    assert!((chen_estimator(4, 1, 2) - 0.5).abs() < 1e-12);
    assert!((ipw_estimator(Some(3), 8, &[0.5; 15]) - 4.0).abs() < 1e-12);
    assert!(endpoint_coverage_ok(&[0.85; 15], HORIZON, 0.0));
    assert!(!endpoint_coverage_ok(&[0.0; 15], HORIZON, 0.0));
    let theta = pass_at_k(0.05, 8);
    assert!((variance_lower_bound(theta, theta) - theta * (1.0 - theta)).abs() < 1e-12);
    println!("verify: all spot checks passed");
}
