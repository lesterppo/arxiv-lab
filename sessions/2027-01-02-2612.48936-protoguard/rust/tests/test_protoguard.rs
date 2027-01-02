use protoguard::*;

fn proto(terminals: Vec<i64>, tr: Vec<Transition>) -> Protocol {
    Protocol { n_states: 4, n_roles: 3, initial: 0, terminals, transitions: tr }
}

#[test]
fn valid_chain_clean() {
    let p = proto(vec![3], vec![
        (0, 0, 1, 10, KIND_DECISION, 1),
        (1, 1, 2, 11, KIND_ACTION, 2),
        (2, 2, 0, 12, KIND_NORMAL, 3),
    ]);
    assert_eq!(validate(&p), 0);
}

#[test]
fn defect_classes() {
    assert!(validate(&Protocol { n_states: 0, n_roles: 3, initial: 0,
        terminals: vec![], transitions: vec![] }) & D_EMPTY != 0);
    let p = proto(vec![3], vec![(0, 0, 1, 1, KIND_NORMAL, 1)]);
    assert!(validate(&p) & D_DEADLOCK != 0);
    assert!(validate(&p) & D_UNREACHABLE != 0);
    let p = proto(vec![2], vec![
        (0, 0, 1, 1, KIND_NORMAL, 1), (0, 0, 1, 1, KIND_NORMAL, 2),
        (1, 1, 0, 2, KIND_NORMAL, 2)]);
    assert!(validate(&p) & D_NONDET != 0);
    let p = proto(vec![2], vec![
        (0, 0, 1, 10, KIND_DECISION, 1), (1, 2, 0, 11, KIND_ACTION, 2)]);
    assert!(validate(&p) & D_PREMATURE != 0);
    let p = proto(vec![1], vec![(0, 0, 0, 1, KIND_NORMAL, 1)]);
    assert!(validate(&p) & D_BAD_ENDPOINT != 0);
    let p = proto(vec![], vec![(0, 0, 1, 1, KIND_NORMAL, 1)]);
    assert!(validate(&p) & D_NO_TERMINAL != 0);
    let p = proto(vec![1], vec![
        (0, 0, 1, 1, KIND_NORMAL, 1), (1, 1, 0, 2, KIND_NORMAL, 1)]);
    assert!(validate(&p) & D_TERMINAL_OUTGOING != 0);
}

#[test]
fn monitor_gates_premature_and_completes() {
    let p = proto(vec![3], vec![
        (0, 0, 1, 10, KIND_DECISION, 1),
        (1, 1, 2, 11, KIND_ACTION, 2),
        (2, 2, 0, 12, KIND_NORMAL, 3),
    ]);
    let mut mon = Monitor::new(p);
    assert!(!mon.propose(1, 2, 11));
    assert_eq!(mon.state, 0);
    assert!(mon.propose(0, 1, 10));
    assert!(mon.propose(1, 2, 11));
    assert!(mon.propose(2, 0, 12));
    assert!(mon.complete());
    assert_eq!(mon.delivered_violations, 0);
    assert!(!mon.propose(0, 1, 10));
}

#[test]
fn parity_digest_deterministic() {
    assert_eq!(parity_digest(2500), parity_digest(2500));
    println!("parity fnv1a_digest={}", parity_digest(2500));
}
