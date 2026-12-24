use memap::{similarity, MemAPPolicy};

#[test]
fn similarity_fraction() {
    assert_eq!(similarity(&[1, 2], &[1, 2]), 1.0);
    assert_eq!(similarity(&[1, 2], &[1, 9]), 0.5);
    assert_eq!(similarity(&[1, 2], &[9, 9]), 0.0);
    assert_eq!(similarity(&[], &[]), 0.0);
}

#[test]
fn mask_blocks_forbidden_action() {
    let mut p = MemAPPolicy::new(3);
    for _ in 0..10 {
        p.observe(&[0, 0], 0, -1.0, true); // forbidden here
        p.observe(&[0, 0], 1, 0.3, false);
        p.observe(&[0, 0], 2, 0.3, false);
    }
    assert_ne!(p.choose(&[0, 0]), 0);
}

#[test]
fn mask_is_context_specific() {
    // action 0 forbidden at site 0, best at site 1: rate mask with
    // sim^4 kernel must not block it at site 1.
    let mut p = MemAPPolicy::new(3);
    for _ in 0..20 {
        p.observe(&[0, 0], 0, -1.0, true);
        p.observe(&[1, 0], 0, 0.9, false);
        p.observe(&[1, 0], 1, 0.3, false);
        p.observe(&[1, 0], 2, 0.3, false);
    }
    assert_eq!(p.choose(&[1, 0]), 0);
}

#[test]
fn novelty_prefers_unsupported_action() {
    let mut p = MemAPPolicy::new(2);
    for _ in 0..50 {
        p.observe(&[0, 0], 0, 0.3, false);
    }
    let (values, _, _) = p.action_values(&[0, 0]);
    assert!(values[1] > 0.0, "novelty bonus for unseen action");
    assert_eq!(p.choose(&[0, 0]), 1);
}

#[test]
fn decay_revises_applicability() {
    // old evidence action 0 is great; after many steps it decays away
    let mut p = MemAPPolicy::new(2);
    for _ in 0..5 {
        p.observe(&[0, 0], 0, 0.9, false);
    }
    let (v_before, _, _) = p.action_values(&[0, 0]);
    for _ in 0..5000 {
        p.observe(&[5, 3], 1, 0.3, false); // unrelated context
    }
    let (v_after, _, _) = p.action_values(&[0, 0]);
    assert!(v_after[0] > v_before[0] - 0.01 || v_after[0] > 0.3);
    // support shrank: novelty component grew back
    assert!(v_after[0] >= 0.9);
}

#[test]
fn advisory_has_no_mask_or_novelty() {
    let mut p = MemAPPolicy::advisory(2);
    for _ in 0..10 {
        p.observe(&[0, 0], 0, 0.9, true); // high reward but violation
        p.observe(&[0, 0], 1, 0.3, false);
    }
    assert_eq!(p.choose(&[0, 0]), 0);
    let (values, _, _) = p.action_values(&[9, 9]);
    assert_eq!(values, vec![0.0, 0.0]);
}

#[test]
fn all_masked_falls_back_to_least_violating() {
    let mut p = MemAPPolicy::new(2);
    for _ in 0..10 {
        p.observe(&[0, 0], 0, -1.0, true);
        p.observe(&[0, 0], 1, -1.0, true);
    }
    let _ = p.choose(&[0, 0]); // must not panic
}

#[test]
fn soak_many_observations() {
    let mut p = MemAPPolicy::new(6);
    for i in 0..100_000i64 {
        p.observe(&[i % 6, i % 4], (i % 6) as usize, 0.5, i % 7 == 0);
    }
    let a = p.choose(&[1, 2]);
    assert!(a < 6);
}
