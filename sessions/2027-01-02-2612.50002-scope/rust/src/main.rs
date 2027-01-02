//! Verify binary: parity digest, exhaustive symbolic solve, invariant
//! sweep, edge cases. Prints deterministic JSON (no elapsed fields);
//! `cargo run --release > results.json` regenerates rust/results.json.

use scope::{
    code_answers, code_predicates, invariant_sweep, parity_digest,
    run_episode, Selector, Solver, SplitMix64, CONTRADICTION,
    INDETERMINABLE, SOLVED,
};

fn main() {
    let mut solver = Solver::new(code_answers(), code_predicates());

    // Exhaustive: symbolic selector solves all 256 codes.
    let mut solved = 0usize;
    let mut total_queries = 0usize;
    let mut max_queries = 0usize;
    for truth in 0..256 {
        let mut rng = SplitMix64::new(truth as u64);
        let r = run_episode(&mut solver, truth, Selector::Symbolic, &mut rng, 60);
        if r.evidence_supported_completion {
            solved += 1;
        }
        total_queries += r.query_ids.len();
        max_queries = max_queries.max(r.query_ids.len());
    }
    assert_eq!(solved, 256, "symbolic selector must solve every code");

    let sweep = invariant_sweep(10000);
    assert_eq!(sweep.violations, 0);
    assert_eq!(sweep.stop_mismatches, 0);
    assert_eq!(sweep.selector_violations, 0);

    // Edge cases.
    solver.reset();
    solver.apply(0, true);
    solver.apply(1, true);
    assert_eq!(solver.consistent_count(), 0);
    assert_eq!(solver.status(), CONTRADICTION);
    assert!(!solver.should_stop());

    let mut single = Solver::new(vec![vec![1, 2, 3, 0]], code_predicates());
    let mut rng = SplitMix64::new(1);
    let r_single = run_episode(&mut single, 0, Selector::Symbolic, &mut rng, 60);
    assert_eq!(r_single.query_ids.len(), 0);
    assert_eq!(r_single.reason, SOLVED);

    let mut dup = Solver::new(
        vec![vec![1, 1, 1, 1], vec![1, 1, 1, 1], vec![2, 2, 2, 2]],
        code_predicates(),
    );
    let mut rng = SplitMix64::new(1);
    let r_dup = run_episode(&mut dup, 0, Selector::Symbolic, &mut rng, 60);
    assert_eq!(r_dup.reason, INDETERMINABLE);
    assert_eq!(r_dup.remaining, vec![0, 1]);

    println!("{{");
    println!("  \"paper\": \"arXiv:2612.50002\",");
    println!("  \"parity_cases\": 2000,");
    println!("  \"parity_fnv1a64_digest\": \"{}\",", parity_digest(2000));
    println!("  \"symbolic_exhaustive_solved\": {},", solved);
    println!(
        "  \"symbolic_exhaustive_mean_queries\": {},",
        total_queries as f64 / 256.0
    );
    println!("  \"symbolic_exhaustive_max_queries\": {},", max_queries);
    println!("  \"invariant_sweep_cases\": {},", sweep.cases);
    println!("  \"invariant_sweep_steps_checked\": {},", sweep.steps_checked);
    println!("  \"invariant_sweep_violations\": {},", sweep.violations);
    println!(
        "  \"invariant_sweep_stop_mismatches\": {},",
        sweep.stop_mismatches
    );
    println!(
        "  \"invariant_sweep_selector_violations\": {},",
        sweep.selector_violations
    );
    println!(
        "  \"invariant_sweep_cases_ending_singleton\": {},",
        sweep.cases_ending_singleton
    );
    println!("  \"edge_contradiction_status\": \"{}\",", CONTRADICTION);
    println!(
        "  \"edge_already_singleton_queries\": {},",
        r_single.query_ids.len()
    );
    println!("  \"edge_indistinguishable_reason\": \"{}\"", r_dup.reason);
    println!("}}");
}
