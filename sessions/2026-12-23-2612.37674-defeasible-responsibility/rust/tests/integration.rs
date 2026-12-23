use defeasible_responsibility::{
    compute_parity_digest, junction_game, Rat, Record1, TwoStepGame, Verdict,
};

#[test]
fn test_junction_anchors() {
    let g = junction_game();
    let cr = g.act_cr_s0();
    assert_eq!(cr[0], Rat::new(9, 20));
    assert_eq!(cr[1], Rat::new(9, 20));

    assert_eq!(g.expected_risk(1, false, 1), Rat::new(54, 100));
    assert_eq!(g.expected_risk(0, true, 1), Rat::new(27, 100));

    let r1 = Record1 { agent: 0, complete: true, certified: true, content_mask: 3 };
    let r2 = Record1 { agent: 1, complete: true, certified: true, content_mask: 1 };
    let v0 = g.adjudicate(0, &[r1.clone(), r2.clone()], Rat::new(3, 10), Rat::ZERO, false);
    let v1 = g.adjudicate(1, &[r1.clone(), r2.clone()], Rat::new(3, 10), Rat::ZERO, false);
    assert_eq!(v0.verdict, Verdict::NotResponsible);
    assert_eq!(v1.verdict, Verdict::Responsible);
    assert_eq!(v1.degree, Rat::new(9, 20));

    // Adverse inference when r2 missing and agent 1 in D
    let v1_adv = g.adjudicate(1, &[r1.clone()], Rat::new(3, 10), Rat::ZERO, true);
    assert_eq!(v1_adv.verdict, Verdict::Responsible);
    assert!(v1_adv.adverse);

    // Conflicting uncertified records -> contested at theta=0.3, cleared at theta=0.6
    let r2u = Record1 { agent: 1, complete: true, certified: false, content_mask: 1 };
    let d2u = Record1 { agent: 1, complete: true, certified: false, content_mask: 3 };
    let vc03 = g.adjudicate(1, &[r1.clone(), r2u.clone(), d2u.clone()], Rat::new(3, 10), Rat::ZERO, false);
    let vc06 = g.adjudicate(1, &[r1, r2u, d2u], Rat::new(6, 10), Rat::ZERO, false);
    assert_eq!(vc03.verdict, Verdict::Contested);
    assert_eq!(vc03.num_scenarios, 2);
    assert_eq!(vc06.verdict, Verdict::NotResponsible);
}

#[test]
fn test_example11_prop5_decomposition() {
    let g = TwoStepGame {
        p_mid0: [Rat::ZERO, Rat::new(1, 2)],
        p_bad: [[Rat::ONE, Rat::ZERO], [Rat::ZERO, Rat::ONE]],
        robot_blind: true,
    };
    let (lhs, sum_cr, sum_chi, exp_chi0) = g.check_prop5(1, 0, 0);
    assert_eq!(lhs, Rat::ONE);
    assert_eq!(sum_cr, Rat::new(3, 2)); // 1/2 + 1
    assert_eq!(sum_chi, Rat::new(-1, 2));
    assert_eq!(lhs, sum_cr + sum_chi);
    assert_eq!(exp_chi0, Rat::new(-1, 2));
}

#[test]
fn test_parity_digest_deterministic() {
    let d1 = compute_parity_digest(0x1234_5678_9abc_def0, 200);
    let d2 = compute_parity_digest(0x1234_5678_9abc_def0, 200);
    assert_eq!(d1, d2);
}

#[test]
fn test_trust_failure_fallback() {
    let g = junction_game();
    // Impossible certified complete record claiming {dry} at icy
    let bad = Record1 { agent: 0, complete: true, certified: true, content_mask: 2 };
    let (sc, oc) = g.scenarios(0, &[bad]);
    assert_eq!(oc.len(), 2);
    assert_eq!(sc.len(), 1);
}
