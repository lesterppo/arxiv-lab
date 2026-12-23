use evidence_gates::{
    action_a_single, action_b_single, certify_authorized, claim_regime, evaluate_report_contract,
    grade_direction, grade_equivalence, grade_point, half_width_p3r, half_width_u3r,
    half_width_v2r, reference_floor_check, run_sequential_action_a, run_sequential_action_b,
    sign_authorized, ActionA, ActionB, ClaimRegime, Contract, FloorVerdict, RefGrade,
};

#[test]
fn test_reference_floor() {
    assert_eq!(reference_floor_check(1.0, 0.5, 1.5), FloorVerdict::Pass);
    assert_eq!(reference_floor_check(3.0, 0.5, 2.0), FloorVerdict::Fail);
    assert_eq!(reference_floor_check(1.5, 1.0, 2.0), FloorVerdict::Unresolved);
    assert_eq!(reference_floor_check(0.0, 2.5, 2.0), FloorVerdict::Unresolved);
}

#[test]
fn test_half_widths() {
    let hu = half_width_u3r(2.0, 3.0, 4, 5.694);
    let hp = half_width_p3r(2.0, 4, 4.857);
    let hv = half_width_v2r(2.0, 4, 3.0, 4);
    assert!((hu - 14.235).abs() < 1e-6);
    assert!((hp - 4.857).abs() < 1e-6);
    assert!(hv > 0.0);
}

#[test]
fn test_observation_1_and_regimes() {
    let looks = [(4, 20.0, 8.0), (12, 18.0, 6.5), (20, 17.0, 5.5)];
    let bundled = evaluate_report_contract(&looks, 5.0, Contract::Bundled);
    let separated = evaluate_report_contract(&looks, 5.0, Contract::Separated);
    assert!(!bundled.estimate_released);
    assert!(bundled.estimate_r.is_none());
    assert!(!bundled.certified);
    assert_eq!(bundled.sign_claim, Some(1));
    assert_eq!(bundled.regime, ClaimRegime::SignOnly);

    assert!(separated.estimate_released);
    assert_eq!(separated.estimate_r, Some(17.0));
    assert_eq!(claim_regime(1.0, 6.0, 5.0), ClaimRegime::Neither);
    assert_eq!(claim_regime(10.0, 6.0, 5.0), ClaimRegime::SignOnly);
    assert_eq!(claim_regime(1.0, 4.0, 5.0), ClaimRegime::CertifyOnly);
    assert_eq!(claim_regime(10.0, 4.0, 5.0), ClaimRegime::Both);
    assert!(certify_authorized(10.002, 10.0, 4.99, 5.0));
    assert!(!certify_authorized(10.02, 10.0, 4.99, 5.0));
    assert!(sign_authorized(-5.1, 5.0));
    assert!(!sign_authorized(-5.0, 5.0));
}

#[test]
fn test_proposition_1_nesting_and_adaptive_divergence() {
    assert_eq!(action_b_single(12.0, 6.0, 5.0, 5.0, true), ActionB::Abstain);
    assert_eq!(action_b_single(12.0, 6.0, 5.0, 5.0, false), ActionB::Reject);
    assert_eq!(action_b_single(0.0, 4.5, 5.0, 5.0, true), ActionB::Accept);
    assert_eq!(action_a_single(8.0, 6.0, 5.0, true), ActionA::Abstain);
    assert_eq!(action_a_single(8.0, 6.0, 5.0, false), ActionA::Pos);

    let looks_early = [(4, 0.0, 6.0), (12, 0.0, 4.0), (20, 0.0, 3.0)];
    assert_eq!(run_sequential_action_b(&looks_early, 5.0, 8.0, true), (12, ActionB::Accept));
    assert_eq!(run_sequential_action_b(&looks_early, 5.0, 8.0, false), (4, ActionB::Accept));

    let looks_small = [(4, 2.5, 4.0), (12, 6.5, 2.0), (20, 6.5, 1.5)];
    assert_eq!(run_sequential_action_b(&looks_small, 5.0, 2.0, true), (4, ActionB::Abstain));
    assert_eq!(run_sequential_action_b(&looks_small, 5.0, 2.0, false), (12, ActionB::Reject));

    assert_eq!(run_sequential_action_a(&[(4, 9.0, 6.0), (12, 9.0, 4.0)], 5.0, true), (12, ActionA::Pos));
    assert_eq!(run_sequential_action_a(&[(4, 9.0, 6.0), (12, 9.0, 4.0)], 5.0, false), (4, ActionA::Pos));
}

#[test]
fn test_blind_reference_grading() {
    assert_eq!(grade_point(10.0, 5.0, 6.0, 14.0), RefGrade::Supported);
    assert_eq!(grade_point(10.0, 5.0, -2.0, 4.0), RefGrade::Contradicted);
    assert_eq!(grade_point(10.0, 5.0, 4.0, 8.0), RefGrade::Unresolved);
    assert_eq!(grade_direction(1, 0.5, 3.0), RefGrade::Supported);
    assert_eq!(grade_direction(1, -3.0, -0.5), RefGrade::Contradicted);
    assert_eq!(grade_direction(1, -0.5, 2.0), RefGrade::Unresolved);
    assert_eq!(grade_equivalence(ActionB::Accept, 5.0, -4.0, 4.0), RefGrade::Supported);
    assert_eq!(grade_equivalence(ActionB::Reject, 5.0, 6.0, 9.0), RefGrade::Supported);
    assert_eq!(grade_equivalence(ActionB::Abstain, 5.0, -4.0, 4.0), RefGrade::Abstain);
}
