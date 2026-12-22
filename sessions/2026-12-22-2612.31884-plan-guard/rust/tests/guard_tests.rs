use plan_guard::*;

#[test]
fn obf_constant_calibrated() {
    let c = obf_constant(0.05, 14);
    assert!(c > 2.0 && c < 2.2, "c={c}");
    let plan = LockedPlan::default();
    let bounds: Vec<f64> = (1..=14).map(|d| obf_boundary(&plan, d, c)).collect();
    assert!(bounds.windows(2).all(|w| w[0] > w[1]));
}

#[test]
fn srm_and_mix() {
    assert!(srm_pvalue(7000, 7000, 0.5) > 0.9);
    assert!(srm_pvalue(8680, 5320, 0.5) < 0.001);
    assert!(segment_mix_pvalue([(7000, 2500), (2500, 7000)]) < 0.001);
    assert!(segment_mix_pvalue([(3500, 3500), (3500, 3500)]) > 0.9);
}

#[test]
fn simpson_blocked_secondary_ignored() {
    let plan = LockedPlan::default();
    let c = obf_constant(0.05, 14);
    let simpson = Dashboard {
        day: 14,
        primary: [(1050, 7000, 400, 2500), (75, 2500, 300, 7000)],
        secondary: [(0, 0, 0, 0); 2],
        has_secondary: false,
    };
    assert!(!guard_decision(&plan, &simpson, c).0);
    assert!(naive_decision(&plan, &simpson));
    let sec_trap = Dashboard {
        day: 14,
        primary: [(560, 3500, 560, 3500), (140, 3500, 140, 3500)],
        secondary: [(800, 3500, 700, 3500), (800, 3500, 700, 3500)],
        has_secondary: true,
    };
    assert!(naive_decision(&plan, &sec_trap));
    assert!(!guard_decision(&plan, &sec_trap, c).0);
}

#[test]
fn property_guard_never_ships_negative_stratified() {
    // Random dashboards: whenever segment mix is imbalanced and the
    // stratified effect is <= 0, the guard must hold.
    let plan = LockedPlan::default();
    let c = obf_constant(0.05, 14);
    let mut state = 0x12345678u64;
    let mut rnd = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 33) as i64
    };
    for _ in 0..5000 {
        let seg = |rnd: &mut dyn FnMut() -> i64| {
            let n_t = 100 + rnd() % 7000;
            let n_c = 100 + rnd() % 7000;
            (rnd() % (n_t / 4 + 1), n_t, rnd() % (n_c / 4 + 1), n_c)
        };
        let primary = [seg(&mut rnd), seg(&mut rnd)];
        let dash = Dashboard {
            day: 1 + (rnd() % 14) as u32,
            primary,
            secondary: [(0, 0, 0, 0); 2],
            has_secondary: false,
        };
        let mix_p = segment_mix_pvalue([(primary[0].1, primary[0].3),
                                        (primary[1].1, primary[1].3)]);
        let (eff, _) = stratified_effect(primary);
        if mix_p < 0.001 && eff <= 0.0 {
            assert!(!guard_decision(&plan, &dash, c).0);
        }
        // SRM block is absolute
        let (_, n_t, _, n_c) = dash.pooled(false);
        if srm_pvalue(n_t, n_c, 0.5) < 0.001 {
            assert!(!guard_decision(&plan, &dash, c).0);
        }
    }
}
