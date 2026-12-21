use decision_certificate::*;

#[test]
fn paper_example() {
    let groups: Vec<Group> = (0..3)
        .map(|_| Group {
            s: 5,
            lows: vec![3, 0],
            highs: vec![3, 5],
        })
        .collect();
    assert_eq!(total_bounds(&groups, 2), (0, 9));
    assert_eq!(optimistic_bounds(&groups, 2, 1), (3, 6));
    assert!(!reachable(&groups, 2, 5, 1));
    assert!(reachable(&groups, 2, 5, 2));
}

#[test]
fn sharp_bounds() {
    assert_eq!(group_bounds(10, &[7, 6], &[7, 6], 2), (3, 6));
    assert_eq!(group_bounds(10, &[10, 10], &[10, 10], 2), (10, 10));
    assert_eq!(group_bounds(10, &[0, 9], &[0, 9], 2), (0, 0));
    assert_eq!(group_bounds(10, &[3, 4], &[3, 4], 1), (4, 7));
}

#[test]
fn optimistic_monotone_in_budget() {
    let mut rng = Lcg::new(99);
    for _ in 0..200 {
        let scn = gen_scenario(&mut rng);
        let mut prev = optimistic_bounds(&scn.groups, scn.k, 0);
        assert_eq!(prev, total_bounds(&scn.groups, scn.k));
        for b in 1..=6 {
            let cur = optimistic_bounds(&scn.groups, scn.k, b);
            assert!(cur.0 >= prev.0 && cur.1 <= prev.1);
            prev = cur;
        }
    }
}

#[test]
fn stopping_preserves_verdict() {
    let mut rng = Lcg::new(12345);
    for _ in 0..500 {
        let scn = gen_scenario(&mut rng);
        let (v_g, r_g) = run_greedy(&scn, 4, false);
        let (v_s, r_s) = run_greedy(&scn, 4, true);
        assert_eq!(v_g, v_s);
        assert!(r_s <= r_g);
    }
}

#[test]
fn thread_identity() {
    // Stateless mechanism: identical results across threads.
    let handles: Vec<_> = (0..4)
        .map(|_| {
            std::thread::spawn(|| {
                let mut rng = Lcg::new(31337);
                let mut acc = 0i64;
                for _ in 0..1000 {
                    let scn = gen_scenario(&mut rng);
                    let (v, r) = run_greedy(&scn, 4, true);
                    acc += r as i64 + if v == "met" { 100 } else if v == "below" { 10 } else { 1 };
                }
                acc
            })
        })
        .collect();
    let results: Vec<i64> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(results.windows(2).all(|w| w[0] == w[1]));
}
