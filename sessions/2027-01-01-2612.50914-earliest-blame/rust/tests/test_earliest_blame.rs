use earliest_blame::*;

#[test]
fn correct_order_clean() {
    let (initial, actions, goal) = aggregate_workflow(0);
    let r = analyze(initial, &actions, goal, &[0, 1, 2]);
    assert_eq!(r.category, CAT_CLEAN);
    assert_eq!(r.blame_idx, -1);
}

#[test]
fn destroy_first_blames_destroy_not_open() {
    let (initial, actions, goal) = aggregate_workflow(0);
    let r = analyze(initial, &actions, goal, &[2, 3]);
    assert_eq!(r.category, CAT_LOSS);
    assert_eq!(r.blame_idx, 0);
    assert_eq!(r.prevention, (0, 2));
    assert_eq!(r.recovery, (3, CLOSE));
}

#[test]
fn compute_destroy_blames_destroy() {
    let (initial, actions, goal) = aggregate_workflow(0);
    let r = analyze(initial, &actions, goal, &[0, 2, 3]);
    assert_eq!(r.category, CAT_LOSS);
    assert_eq!(r.blame_idx, 1);
    assert_eq!(r.prevention, (1, 2));
}

#[test]
fn post_evidence_blames_read() {
    let (initial, actions, goal) = aggregate_workflow(0);
    let r = analyze(initial, &actions, goal, &[0, 1, 2, 3]);
    assert_eq!(r.category, CAT_POST_EVIDENCE);
    assert_eq!(r.avoidable, (FINISH, 3));
    assert_eq!(r.prevention, (NONE_PAIR, NONE_PAIR));
}

#[test]
fn unavoidable_no_blame() {
    let (_, actions, goal) = aggregate_workflow(0);
    let r = analyze(0, &actions, goal, &[2, 3]);
    assert_eq!(r.category, CAT_UNAVOIDABLE_ACCESS);
    assert_eq!(r.blame_idx, -1);
}

#[test]
fn empty_and_goal_clean() {
    let (initial, actions, goal) = aggregate_workflow(0);
    assert_eq!(analyze(initial, &actions, goal, &[]).category, CAT_CLEAN);
    assert_eq!(analyze(goal, &actions, goal, &[]).category, CAT_CLEAN);
}

#[test]
fn avoidable_access() {
    let acts = vec![
        Action { requires: 0, adds: 1, deletes: 0, sensitive: false },
        Action { requires: 0, adds: 2, deletes: 0, sensitive: true },
    ];
    let r = analyze(0, &acts, 1, &[1]);
    assert_eq!(r.category, CAT_AVOIDABLE);
    assert_eq!(r.avoidable, (0, 1));
}

#[test]
fn digest_deterministic() {
    assert_eq!(parity_digest(200, 50914), parity_digest(200, 50914));
}
