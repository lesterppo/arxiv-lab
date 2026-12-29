use corva_rs::{
    box_iou, box_l_inf_residual, parity_digest, select_budget, settle_round, validate_array, BBox,
    BudgetVector, Candidate, DecisionKind, RouteKind,
};
use std::collections::BTreeSet;

#[test]
fn test_coordinate_frame_anchor() {
    let orig = BBox { x: 100.0, y: 80.0, w: 415.03, h: 240.0, original_frame: true };
    let resized = BBox { x: 50.0, y: 40.0, w: 207.515, h: 120.0, original_frame: false };
    let relabeled = resized.relabel_only();
    let inv = resized.inverse_scale(0.5, 0.5);
    assert!(resized.in_bounds(640.0, 480.0));
    assert!(relabeled.in_bounds(640.0, 480.0));
    assert!((box_l_inf_residual(resized, orig) - 207.515).abs() < 1e-3);
    assert!((box_l_inf_residual(relabeled, orig) - 207.515).abs() < 1e-3);
    assert!(box_l_inf_residual(inv, orig).abs() < 1e-9);
    assert!((box_iou(inv, orig) - 1.0).abs() < 1e-9);
}

#[test]
fn test_all_or_nothing_admission() {
    let c = [
        Candidate {
            id: "ok", target_group: "g1", functional_sig: "s1", gap_is_delivery: true,
            stage_allowance: BudgetVector::new(50, 10_000), checker_reserve: BudgetVector::new(8, 2_000),
            missing_input: false, permission_violation: false, unregistered_predicate: false,
            contract_violation: false, is_correction: false, attested_from: false,
        },
        Candidate {
            id: "bad", target_group: "g2", functional_sig: "s2", gap_is_delivery: false,
            stage_allowance: BudgetVector::new(50, 10_000), checker_reserve: BudgetVector::new(8, 2_000),
            missing_input: false, permission_violation: true, unregistered_predicate: false,
            contract_violation: false, is_correction: false, attested_from: false,
        },
    ];
    assert!(!validate_array(&c));
    let dec = select_budget(&c, BudgetVector::new(500, 128_000), &[], &BTreeSet::new(), &BTreeSet::new(), None, false, false);
    assert_eq!(dec.decision, DecisionKind::Stop);
}

#[test]
fn test_accept_vs_reuse_eq12() {
    let mut acc = BTreeSet::new();
    let mut prom = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let res = settle_round(
        BudgetVector::new(100, 20_000), BudgetVector::new(2, 500), BudgetVector::new(8, 3_500),
        "a1".into(), true, true, true, false, true, "p1".into(),
        &mut acc, &mut prom, &mut seen, "att1".into(),
    );
    assert_eq!(res.l_t, 1);
    assert_eq!(res.o_t, 0);
    assert!(acc.contains("a1"));
    assert!(!prom.contains("p1"));
    assert_eq!(res.b_after, BudgetVector::new(90, 16_000));
    assert_eq!(res.c_bud, BudgetVector::new(0, 0));
}

#[test]
fn test_delivery_priority_and_keep_reroll() {
    let c = [
        Candidate {
            id: "c_qual", target_group: "gq", functional_sig: "sq", gap_is_delivery: false,
            stage_allowance: BudgetVector::new(50, 10_000), checker_reserve: BudgetVector::new(8, 2_000),
            missing_input: false, permission_violation: false, unregistered_predicate: false,
            contract_violation: false, is_correction: false, attested_from: false,
        },
        Candidate {
            id: "c_deliv", target_group: "gd", functional_sig: "sd", gap_is_delivery: true,
            stage_allowance: BudgetVector::new(50, 10_000), checker_reserve: BudgetVector::new(8, 2_000),
            missing_input: false, permission_violation: false, unregistered_predicate: false,
            contract_violation: false, is_correction: false, attested_from: false,
        },
    ];
    let d1 = select_budget(&c, BudgetVector::new(200, 50_000), &[], &BTreeSet::new(), &BTreeSet::new(), None, false, false);
    assert_eq!(d1.decision, DecisionKind::Reroll);
    assert_eq!(d1.selected_id.as_deref(), Some("c_deliv"));
    assert_eq!(d1.route, RouteKind::Probe);
    let d2 = select_budget(&c, BudgetVector::new(200, 50_000), &[], &BTreeSet::new(), &BTreeSet::new(), Some(("gd", "sd")), false, false);
    assert_eq!(d2.decision, DecisionKind::Keep);
}

#[test]
fn test_python_parity_digest_2000() {
    let d = parity_digest(20261229, 2000);
    assert_eq!(d, "6c0990ad72cce684");
}

#[test]
fn test_independent_soak_25000() {
    let mut rng = corva_rs::SplitMix64::new(9_988_776_655);
    for i in 0..25_000 {
        let balance = BudgetVector::new(1 + rng.next_range(200), 100 + rng.next_range(128_000));
        let r_calls = 1 + rng.next_range(15);
        let r_tok = 100 + rng.next_range(4_000);
        let s_calls = r_calls + 1 + rng.next_range(100);
        let s_tok = r_tok + 100 + rng.next_range(32_000);
        let c = [Candidate {
            id: "c0", target_group: "g0", functional_sig: "s0", gap_is_delivery: rng.next_bool(1, 2),
            stage_allowance: BudgetVector::new(s_calls, s_tok), checker_reserve: BudgetVector::new(r_calls, r_tok),
            missing_input: false, permission_violation: false, unregistered_predicate: false,
            contract_violation: false, is_correction: false, attested_from: false,
        }];
        let dec = select_budget(&c, balance, &[], &BTreeSet::new(), &BTreeSet::new(), None, false, false);
        if dec.decision != DecisionKind::Stop {
            let cap = BudgetVector::cmin(c[0].stage_allowance, balance);
            assert!(c[0].checker_reserve.leq(cap));
            assert!(cap.sub(c[0].checker_reserve).non_negative());
        }
        let ctrl = BudgetVector::new(rng.next_range(3), rng.next_range(1000));
        let exc = BudgetVector::new(rng.next_range(12), rng.next_range(5000));
        let mut acc = BTreeSet::new();
        let mut prom = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let r1 = settle_round(
            balance, ctrl, exc, format!("a{i}"), rng.next_bool(1, 2), rng.next_bool(1, 2),
            rng.next_bool(1, 2), rng.next_bool(1, 2), rng.next_bool(1, 2), format!("p{i}"),
            &mut acc, &mut prom, &mut seen, format!("att{i}"),
        );
        assert_eq!(r1.b_after, balance.sub(ctrl).sub(exc));
        assert_eq!(r1.c_bud, BudgetVector::new(0, 0));
    }
}
