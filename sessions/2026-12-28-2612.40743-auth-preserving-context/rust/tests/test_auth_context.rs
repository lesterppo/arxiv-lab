use auth_preserving_context::*;

#[test]
fn meet_algebra() {
    assert_eq!(meet_role(4, 0), 0);
    assert_eq!(meet_purpose(0b0111, 0b0101), 0b0101);
    assert_eq!(meet_obligations(0b0101, 0b0010), 0b0111);
    assert_eq!(meet_validity((0, 10), (10, 20)), None);
    assert_eq!(meet_validity((0, 10), (5, 20)), Some((5, 10)));
    assert_eq!(meet_scope(Some(3), Some(3)), Some(3));
    assert_eq!(meet_scope(Some(3), Some(4)), None);
    assert_eq!(meet_scope(None, Some(3)), None);
    assert!(!merge_ok(&[vec![(1, 1)], vec![(1, 2)]]));
    assert!(merge_ok(&[vec![(1, 1)], vec![(2, 2)]]));
}

#[test]
fn capsule_and_checker() {
    let parents = vec![
        (4, 0b0111, 0, 100, 0b0101, 1, (1, 1), (1, 1)),
        (1, 0b0111, 0, 100, 0b0010, 1, (2, 1), (2, 1)),
    ];
    let tau = (3, 0b0111, 0, 100, 0, 1, (3, 2), (3, 3));
    let meet = meet_capsule(&parents, tau).expect("admissible");
    assert_eq!(meet.role, 1);
    assert_eq!(meet.obligations, 0b0111);
    assert!(check_claimed(&meet, &meet));
    let mut elevated = meet.clone();
    elevated.role = 2;
    assert!(!check_claimed(&elevated, &meet), "role elevation rejected");
    let mut dropped = meet.clone();
    dropped.obligations = 0b0110;
    assert!(!check_claimed(&dropped, &meet), "obligation drop rejected");
    let mut widened = meet.clone();
    widened.purpose = 0b1111;
    assert!(!check_claimed(&widened, &meet), "purpose widening rejected");
    // cross-scope and empty-purpose are inadmissible
    let bad_tau = (3, 0b0111, 0, 100, 0, 2, (3, 2), (3, 3));
    assert!(meet_capsule(&parents, bad_tau).is_none());
    let empty_tau = (3, 0b1000, 0, 100, 0, 1, (3, 2), (3, 3));
    assert!(meet_capsule(&parents, empty_tau).is_none());
}

#[test]
fn non_amplification_sweep() {
    // 10,000 seeded cases: meet never exceeds any operand; checker accepts
    // the meet and rejects role+1 whenever the meet role is below system.
    let mut state: i64 = 999;
    let mut next = |m: i64| {
        state = (1103515245i64.wrapping_mul(state).wrapping_add(12345)) & 0x7FFF_FFFF;
        state % m
    };
    let mut admissible = 0;
    for _ in 0..10_000 {
        let parents: Vec<_> = (0..2)
            .map(|j| (next(5), 0b0111, 0, 100, next(16), 1, (j, 1), (j, 1)))
            .collect();
        let tau = (next(5), 0b0111, 0, 100, next(16), 1, (9, 1), (9, 1));
        let meet = meet_capsule(&parents, tau).expect("constructed admissible");
        admissible += 1;
        assert!(meet.role <= tau.0 && parents.iter().all(|p| meet.role <= p.0));
        assert!(parents.iter().all(|p| meet.obligations & p.4 == p.4));
        assert!(check_claimed(&meet, &meet));
        if meet.role < 4 {
            let mut e = meet.clone();
            e.role += 1;
            assert!(!check_claimed(&e, &meet));
        }
    }
    assert_eq!(admissible, 10_000);
}

#[test]
fn parity_samples_match_python() {
    assert_eq!(parity_case(0),
        "0|3|0|0|-1|-1|15|0|0|0|0|2,0,4,5,3,11,1,0,2,2,0,2,7,1,3,9,2,2,0,2,1,0,9,1,0,7,1,0,1,1,2,3,4,5,1,5,2,2,0,2,2");
    assert_eq!(parity_case(1),
        "1|4|0|0|-1|-1|14|0|0|0|0|3,2,3,4,1,4,1,1,1,1,0,2,1,2,2,10,1,1,0,2,2,3,6,0,3,0,1,2,0,2,1,4,0,0,0,6,2,2,2,0,2,0,4,2,2,12,0,0,1,1,1");
    assert_eq!(parity_case(2499),
        "2499|2|0|2|-1|-1|14|0|1|0|0|1,0,5,2,4,6,1,2,2,2,1,0,10,0,1,12,2,1,1,2,2,2,5,0,3,2,1,0,1,1,2");
}
