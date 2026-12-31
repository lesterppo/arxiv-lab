use undo_repair::*;

fn op(kind: u8, target: usize, param: Option<i64>, src: i32) -> Op {
    Op { kind, target, param, src }
}

#[test]
fn capacity_diverges_and_defers() {
    let s: State = [Some(120), Some(5), Some(9), Some(2)];
    let cands = candidates_for(&s, &[Some(130), Some(5), Some(9), Some(2)], 0);
    assert!(cands.contains(&op(0, 0, Some(130), -1)));
    assert!(cands.contains(&op(1, 0, Some(10), -1)));
    assert_eq!(
        undo_final_unanimity(&[Some(100), Some(5), Some(9), Some(2)], &[cands.clone()]),
        None
    );
    assert_eq!(undo_final_unanimity(&s, &[cands]), Some([Some(130), Some(5), Some(9), Some(2)]));
}

#[test]
fn undefined_branch_defers() {
    let cands = candidates_for(
        &[Some(9), Some(1), Some(2), Some(3)],
        &[Some(9), Some(1), Some(9), Some(3)],
        2,
    );
    assert_eq!(undo_final_unanimity(&[None, Some(1), Some(2), Some(3)], &[cands]), None);
}

#[test]
fn empty_and_identity() {
    let s: State = [Some(1), Some(2), Some(3), Some(4)];
    assert_eq!(undo_final_unanimity(&s, &[vec![]]), None);
    assert_eq!(undo_final_unanimity(&s, &[]), Some(s));
}

#[test]
fn example_distinguishes_add() {
    let s: State = [Some(120), Some(5), Some(9), Some(2)];
    let cands = candidates_for(&s, &[Some(130), Some(5), Some(9), Some(2)], 0);
    let kept = filter_by_example(
        &cands,
        &[Some(127), Some(5), Some(9), Some(2)],
        &Some([Some(137), Some(5), Some(9), Some(2)]),
    );
    assert!(kept.contains(&op(1, 0, Some(10), -1)));
    assert!(!kept.contains(&op(0, 0, Some(130), -1)));
}

#[test]
fn soak_and_parity_digest() {
    // 20,000-history soak + 2,000-case parity digest; expected digest is
    // the Python experiment's parity_fnv1a64 in ../results.json.
    let mut rng = Lcg::new(20261231);
    let (mut exact, mut wrong, mut unique_exact) = (0u64, 0u64, 0u64);
    let mut parity = String::new();
    for i in 0..20000 {
        let (states, true_ops, withdraw) = gen_history(&mut rng);
        let with_ex = journal(&mut rng, &states, &true_ops, withdraw);
        let start = states[withdraw];
        let truth = truth_replay(&start, &true_ops[withdraw + 1..]);
        let fin = undo_final_unanimity(&start, &with_ex);
        let inter = undo_intermediate_unanimity(&start, &with_ex);
        let uniq = undo_unique_operation(&start, &with_ex);
        match (&fin, &truth) {
            (Some(r), Some(t)) if r == t => exact += 1,
            (Some(_), _) => wrong += 1,
            _ => {}
        }
        if let (Some(r), Some(t)) = (&uniq, &truth) {
            if r == t {
                unique_exact += 1;
            }
        }
        if i < 2000 {
            parity.push_str(&format!(
                "{}|{}|{}|{};",
                enc(&fin),
                enc(&inter),
                enc(&uniq),
                enc(&truth)
            ));
        }
    }
    assert_eq!(wrong, 0);
    assert!(exact >= 2 * unique_exact);
    assert_eq!(format!("{:016x}", fnv1a64(parity.as_bytes())), "8a5e63717b25b8b8");
}
