//! Integration tests for the SCOPE Rust port (arXiv:2612.50002).

use scope::{
    code_answers, code_predicates, eval_predicate, invariant_sweep,
    parity_digest, run_episode, Selector, Solver, SplitMix64, EQ, LT,
    PARITY, CONTRADICTION, INDETERMINABLE, SOLVED,
};

#[test]
fn space_and_pool_sizes() {
    assert_eq!(code_answers().len(), 256);
    assert_eq!(code_predicates().len(), 65);
    assert_eq!(code_answers()[137], vec![2, 0, 2, 1]);
}

#[test]
fn first_query_balanced() {
    let solver = Solver::new(code_answers(), code_predicates());
    let pid = solver.select_query().expect("splitting query exists");
    assert_eq!(solver.split_sizes(pid), (128, 128));
    assert_eq!(solver.status(), "OPEN");
    assert!(!solver.should_stop());
}

#[test]
fn truth_never_eliminated() {
    let answers = code_answers();
    let preds = code_predicates();
    let mut solver = Solver::new(answers.clone(), preds.clone());
    let mut rng = SplitMix64::new(42);
    for _ in 0..200 {
        let truth = rng.randbelow(256) as usize;
        solver.reset();
        let mut prev = 256usize;
        for _ in 0..12 {
            let p = rng.randbelow(65) as usize;
            solver.apply(p, eval_predicate(&preds[p], &answers[truth]));
            assert!(solver.consistent.contains(&truth));
            assert!(solver.consistent.len() <= prev);
            prev = solver.consistent.len();
            assert_eq!(solver.should_stop(), solver.consistent.len() == 1);
        }
    }
}

#[test]
fn symbolic_solves_every_code_in_eight() {
    let mut solver = Solver::new(code_answers(), code_predicates());
    for truth in 0..256 {
        let mut rng = SplitMix64::new(truth as u64);
        let r = run_episode(&mut solver, truth, Selector::Symbolic, &mut rng, 60);
        assert_eq!(r.reason, SOLVED);
        assert_eq!(r.guess, truth as i64);
        assert!(r.evidence_supported_completion);
        assert_eq!(r.query_ids.len(), 8);
    }
}

#[test]
fn selector_balance_maximal_and_splitting() {
    let answers = code_answers();
    let preds = code_predicates();
    let mut solver = Solver::new(answers.clone(), preds.clone());
    let mut rng = SplitMix64::new(7);
    for _ in 0..300 {
        let truth = rng.randbelow(256) as usize;
        solver.reset();
        for _ in 0..rng.randbelow(9) {
            let p = rng.randbelow(65) as usize;
            solver.apply(p, eval_predicate(&preds[p], &answers[truth]));
        }
        if let Some(sel) = solver.select_query() {
            let (t, f) = solver.split_sizes(sel);
            assert!(t > 0 && f > 0, "selected query must split");
            let bal = t.min(f);
            for p in 0..65 {
                let (pt, pf) = solver.split_sizes(p);
                assert!(pt.min(pf) <= bal, "balance must be maximal");
            }
        }
    }
}

#[test]
fn contradictory_evidence() {
    let mut solver = Solver::new(code_answers(), code_predicates());
    solver.apply(0, true); // attr0 == 0
    solver.apply(1, true); // attr0 == 1
    assert_eq!(solver.consistent_count(), 0);
    assert_eq!(solver.status(), CONTRADICTION);
    assert!(!solver.should_stop());
    assert!(solver.select_query().is_none());
}

#[test]
fn already_singleton_zero_queries() {
    let mut single = Solver::new(vec![vec![1, 2, 3, 0]], code_predicates());
    assert!(single.should_stop());
    assert_eq!(single.status(), SOLVED);
    let mut rng = SplitMix64::new(1);
    let r = run_episode(&mut single, 0, Selector::Symbolic, &mut rng, 60);
    assert_eq!(r.query_ids.len(), 0);
    assert!(r.evidence_supported_completion);
}

#[test]
fn indistinguishable_answers_terminate() {
    let mut dup = Solver::new(
        vec![vec![1, 1, 1, 1], vec![1, 1, 1, 1], vec![2, 2, 2, 2]],
        code_predicates(),
    );
    let mut rng = SplitMix64::new(1);
    let r = run_episode(&mut dup, 0, Selector::Symbolic, &mut rng, 60);
    assert_eq!(r.reason, INDETERMINABLE);
    assert_eq!(r.remaining, vec![0, 1]);
    let mut rng = SplitMix64::new(1);
    let r = run_episode(&mut dup, 0, Selector::Random, &mut rng, 60);
    assert!(r.query_ids.len() <= 60);
}

#[test]
fn empty_and_tiny_spaces() {
    let empty = Solver::new(vec![], code_predicates());
    assert_eq!(empty.status(), CONTRADICTION);
    assert!(empty.select_query().is_none());
    let mut tiny = Solver::new(
        vec![vec![0], vec![1]],
        vec![scope::Predicate::new(EQ, 0, 0, 0, 0)],
    );
    let mut rng = SplitMix64::new(0);
    let r = run_episode(&mut tiny, 1, Selector::Symbolic, &mut rng, 60);
    assert_eq!(r.reason, SOLVED);
    assert_eq!(r.guess, 1);
    assert_eq!(r.query_ids.len(), 1);
}

#[test]
fn predicate_kinds_evaluate() {
    assert!(eval_predicate(&scope::Predicate::new(EQ, 0, 2, 0, 0), &[2, 9]));
    assert!(!eval_predicate(&scope::Predicate::new(LT, 1, 3, 0, 0), &[2, 9]));
    assert!(eval_predicate(
        &scope::Predicate::new(PARITY, 0, 0, 0, 0),
        &[2, 9]
    ));
}

#[test]
fn random_selector_asks_more_than_symbolic() {
    let mut solver = Solver::new(code_answers(), code_predicates());
    let mut rng = SplitMix64::new(99);
    let truths: Vec<usize> = (0..500).map(|_| rng.randbelow(256) as usize).collect();
    let total: usize = truths
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let mut r = SplitMix64::new(3000 + i as u64);
            run_episode(&mut solver, t, Selector::Random, &mut r, 60)
                .query_ids
                .len()
        })
        .sum();
    assert!(total as f64 / 500.0 > 8.0);
}

#[test]
fn invariant_sweep_clean() {
    let sweep = invariant_sweep(10000);
    assert_eq!(sweep.steps_checked, 80000);
    assert_eq!(sweep.violations, 0);
    assert_eq!(sweep.stop_mismatches, 0);
    assert_eq!(sweep.selector_violations, 0);
}

#[test]
fn parity_digest_stable() {
    // Cross-language value is verified against Python in README/results;
    // here we pin determinism within Rust.
    assert_eq!(parity_digest(2000), parity_digest(2000));
    assert_eq!(parity_digest(2000).len(), 16);
}
