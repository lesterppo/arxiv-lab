use certified_recovery::*;

#[test]
fn ug_valid_gu_invalid() {
    assert!(plan_valid_world(&[(0b1, 0), (0, 0b1)], 0, 1));
    assert!(!plan_valid_world(&[(0, 0b1), (0b1, 0)], 0, 1));
    assert!(!plan_valid_world(&[(0, 0b1), (0b1, 0)], 1, 1));
}

#[test]
fn guard_idempotent_append_duplicates() {
    let (counts, ok) = simulate(&[(0, 0b1), (0, 0b1)], 0b1, 1);
    assert_eq!(counts, vec![1]);
    assert!(ok);
    let (counts, ok) = simulate(&[(0b1, 0)], 0b1, 1);
    assert_eq!(counts, vec![2]);
    assert!(!ok);
}

#[test]
fn intro_guarded_singles_zero_reads() {
    let belief: Vec<u64> = (0..16u64).filter(|w| w.count_ones() == 2).collect();
    let plan: Vec<Action> = (0..4).map(|e| (0, 1 << e)).collect();
    let (lo, hi) = belief_lh(&belief, 4);
    assert_eq!((lo, hi), (0, 0b1111));
    assert!(plan_valid_bruteforce(&plan, &belief, 4));
    assert!(plan_valid_criterion(&plan, lo, hi, 4));
}

#[test]
fn prop1_non_helly() {
    let catalog: Vec<Action> = (0..3).map(|i| (1 << i, 0b111 ^ (1 << i))).collect();
    let belief = vec![0b001, 0b010, 0b100];
    let (lo, hi) = belief_lh(&belief, 3);
    assert_eq!(solve_lh(&catalog, lo, hi, 3), None);
    for drop in 0..3 {
        let sub: Vec<u64> = belief
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != drop)
            .map(|(_, &w)| w)
            .collect();
        let (slo, shi) = belief_lh(&sub, 3);
        assert_eq!(solve_lh(&catalog, slo, shi, 3).map(|p| p.len()), Some(1));
    }
}

#[test]
fn projection_strings() {
    let plan = vec![(0b01, 0b10), (0, 0b01), (0b10, 0)];
    assert_eq!(projection(&plan, 0), "UG");
    assert_eq!(projection(&plan, 1), "GU");
}

#[test]
fn criterion_matches_bruteforce_exhaustive_n3_len2() {
    let n = 3;
    let actions = all_actions(n);
    let mut plans: Vec<Vec<Action>> = vec![Vec::new()];
    for &a in &actions {
        plans.push(vec![a]);
        for &b in &actions {
            plans.push(vec![a, b]);
        }
    }
    for b in 1..(1usize << 8) {
        let belief: Vec<u64> = (0..8u64).filter(|w| (b >> w) & 1 == 1).collect();
        let (lo, hi) = belief_lh(&belief, n);
        for plan in &plans {
            assert_eq!(
                plan_valid_bruteforce(plan, &belief, n),
                plan_valid_criterion(plan, lo, hi, n)
            );
        }
    }
}

#[test]
fn solver_u_blocked_by_h() {
    assert_eq!(solve_lh(&[(0b1, 0)], 0, 0b1, 1), None);
    assert_eq!(solve_lh(&[(0b1, 0)], 0, 0, 1), Some(vec![0]));
    assert_eq!(solve_lh(&[(0b1, 0)], 0b1, 0b1, 1), Some(vec![]));
}

#[test]
#[should_panic]
fn empty_belief_rejected() {
    belief_lh(&[], 2);
}
