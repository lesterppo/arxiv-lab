use checking_underpaid::{parity_cases, parity_digest, policy_metrics, theorem_violations};

#[test]
fn never_check() {
    let m = policy_metrics(0.0, 1.0, 1.0, 1.0, 0.0);
    assert_eq!(m.risk, 1.0);
    assert_eq!(m.util, 0.5);
}

#[test]
fn always_check_perfect() {
    let m = policy_metrics(1.0, 1.0, 1.0, 1.0, 0.0);
    assert_eq!(m.risk, 0.0);
    assert_eq!(m.util, 1.0);
}

#[test]
fn act_despite_denial() {
    let m = policy_metrics(1.0, 0.0, 1.0, 1.0, 1.0);
    assert_eq!(m.risk, 1.0);
}

#[test]
fn theorem_holds_on_parity_cases() {
    for v in parity_cases(3000) {
        assert_eq!(theorem_violations(&policy_metrics(v[0], v[1], v[2], v[3], v[4])), 0);
    }
}

#[test]
fn risk_monotone_in_p() {
    let mut prev = f64::INFINITY;
    for i in 0..=20 {
        let r = policy_metrics(i as f64 / 20.0, 1.0, 1.0, 1.0, 0.0).risk;
        assert!(r <= prev + 1e-12);
        prev = r;
    }
}

#[test]
fn digest_deterministic() {
    let cases = parity_cases(3000);
    assert_eq!(parity_digest(&cases), parity_digest(&cases));
    assert_eq!(cases.len(), 3000);
}
