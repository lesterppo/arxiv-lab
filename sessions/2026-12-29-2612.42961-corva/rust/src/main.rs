use corva_rs::{parity_digest, BBox, BudgetVector, Candidate, DecisionKind, select_budget, settle_round, SplitMix64, box_l_inf_residual, box_iou};
use std::collections::BTreeSet;

fn main() {
    let orig = BBox { x: 100.0, y: 80.0, w: 415.03, h: 240.0, original_frame: true };
    let resized = BBox { x: 50.0, y: 40.0, w: 207.515, h: 120.0, original_frame: false };
    let inv = resized.inverse_scale(0.5, 0.5);
    println!(
        "case_study e_inf_keep={:.3} e_inf_inv={:.6} iou_inv={:.6}",
        box_l_inf_residual(resized, orig),
        box_l_inf_residual(inv, orig),
        box_iou(inv, orig)
    );

    let pd = parity_digest(20261229, 2000);
    println!("parity_digest_2000={pd}");

    // Independent-seed soak: 25,000 cases
    let mut rng = SplitMix64::new(9_988_776_655);
    let mut violations = 0usize;
    for i in 0..25_000 {
        let balance = BudgetVector::new(1 + rng.next_range(200), 100 + rng.next_range(128_000));
        let r_calls = 1 + rng.next_range(15);
        let r_tok = 100 + rng.next_range(4_000);
        let s_calls = r_calls + 1 + rng.next_range(100);
        let s_tok = r_tok + 100 + rng.next_range(32_000);
        let c = [Candidate {
            id: "c0",
            target_group: "g0",
            functional_sig: "s0",
            gap_is_delivery: rng.next_bool(1, 2),
            stage_allowance: BudgetVector::new(s_calls, s_tok),
            checker_reserve: BudgetVector::new(r_calls, r_tok),
            missing_input: false,
            permission_violation: false,
            unregistered_predicate: false,
            contract_violation: false,
            is_correction: false,
            attested_from: false,
        }];
        let dec = select_budget(&c, balance, &[], &BTreeSet::new(), &BTreeSet::new(), None, false, false);
        if dec.decision != DecisionKind::Stop {
            let cap = BudgetVector::cmin(c[0].stage_allowance, balance);
            if !c[0].checker_reserve.leq(cap) || !cap.sub(c[0].checker_reserve).non_negative() {
                violations += 1;
            }
        }
        let ctrl = BudgetVector::new(rng.next_range(3), rng.next_range(1000));
        let exc = BudgetVector::new(rng.next_range(12), rng.next_range(5000));
        let w_t = rng.next_bool(1, 2);
        let p_ok = rng.next_bool(1, 2);
        let s_ok = rng.next_bool(1, 2);
        let t_ok = rng.next_bool(1, 2);
        let o_ok = rng.next_bool(1, 2);
        let mut acc = BTreeSet::new();
        let mut prom = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let r1 = settle_round(
            balance, ctrl, exc, format!("a{i}"), w_t, p_ok, s_ok, t_ok, o_ok, format!("p{i}"),
            &mut acc, &mut prom, &mut seen, format!("att{i}"),
        );
        if r1.b_after != balance.sub(ctrl).sub(exc) || r1.c_bud != BudgetVector::new(0, 0) {
            violations += 1;
        }
        if (!w_t || !p_ok || !s_ok) && acc.contains(&format!("a{i}")) {
            violations += 1;
        }
        if (!w_t || !p_ok || !s_ok || !t_ok || !o_ok) && prom.contains(&format!("p{i}")) {
            violations += 1;
        }
        let r2 = settle_round(
            r1.b_after, ctrl, exc, format!("a{i}"), w_t, p_ok, s_ok, t_ok, o_ok, format!("p{i}"),
            &mut acc, &mut prom, &mut seen, format!("att{i}"),
        );
        if r2.b_after != r1.b_after {
            violations += 1;
        }
    }
    println!("soak_25000_violations={violations}");
    assert_eq!(violations, 0);
}
