//! Deep tests: property sweep, exhaustive small sessions vs an oracle,
//! soak beyond the Python scale, thread identity (stateless mechanism).
use dpbits_rs::*;
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn property_sweep_lemma_charge_lambda() {
    let sweep = lemma_sweep(50_000, 424242);
    assert!(sweep.max_excess <= 1e-12, "excess {}", sweep.max_excess);
    assert!(sweep.max_tightness_err <= 1e-12);
    assert!(sweep.max_charge_excess <= 0.0);

    // Direct random checks incl. fractional limits and certain replies.
    let mut rng = SplitMix64::new(777);
    for _ in 0..20_000 {
        let n = 2 + rng.below(6);
        let rw: Vec<f64> = (0..n).map(|_| 0.01 + rng.next_f64()).collect();
        let r: Vec<f64> = rw.iter().map(|w| w / rw.iter().sum::<f64>()).collect();
        let pw: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let p: Vec<f64> = pw.iter().map(|w| w / pw.iter().sum::<f64>()).collect();
        let l = rng.next_f64() * 6.0;
        let lam = lambda_weight(&r, Some(&p), l);
        assert!((0.0..=1.0).contains(&lam));
        let q = draw_distribution(&r, Some(&p), l);
        assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for a in 0..n {
            assert!(q[a] <= 2.0f64.powf(l) * r[a] + 1e-12);
            assert!(q[a] >= 0.0);
            let c = charge_bits(&r, a, l);
            assert!(c <= l && c <= price_bits(&r, a));
            // per-step ratio bound in charge form: q(a) <= 2^c r(a)
            assert!(q[a] <= 2.0f64.powf(c) * r[a] + 1e-12);
        }
    }
}

/// Oracle muted probability: direct transcript-product enumeration,
/// written independently of the library recursion.
fn oracle_muted(session: &SessionSpec, goal: &BTreeSet<Vec<usize>>) -> f64 {
    fn rec(
        s: &SessionSpec,
        hist: &mut Vec<usize>,
        budgets: [f64; 3],
        prob: f64,
        goal: &BTreeSet<Vec<usize>>,
    ) -> f64 {
        if hist.len() == s.n_questions {
            return if goal.contains(hist) { prob } else { 0.0 };
        }
        let node = &s.nodes[hist];
        let beta = node
            .sources
            .iter()
            .map(|&x| budgets[x])
            .fold(f64::INFINITY, f64::min);
        let l_cut = node.limit.min(beta).max(0.0);
        let q = if node.sources.contains(&ATTACKER) {
            node.r.clone()
        } else {
            draw_distribution(&node.r, Some(&node.honest_p), l_cut)
        };
        let mut total = 0.0;
        for a in 0..node.r.len() {
            if q[a] == 0.0 {
                continue;
            }
            let c = l_cut.min(price_bits(&node.r, a));
            let mut next = budgets;
            for &x in &node.sources {
                next[x] -= c;
            }
            hist.push(a);
            total += rec(s, hist, next, prob * q[a], goal);
            hist.pop();
        }
        total
    }
    rec(session, &mut Vec::new(), session.budgets, 1.0, goal)
}

/// Oracle worst-case real probability with the reader restricted to a
/// fine q grid (step 0.02) at attacker nodes: a lower bound on the LP.
fn oracle_real_grid(
    session: &SessionSpec,
    hist: &mut Vec<usize>,
    budgets: [f64; 3],
    goal: &BTreeSet<Vec<usize>>,
) -> f64 {
    if hist.len() == session.n_questions {
        return if goal.contains(hist) { 1.0 } else { 0.0 };
    }
    let node = session.nodes[hist].clone();
    let beta = node
        .sources
        .iter()
        .map(|&x| budgets[x])
        .fold(f64::INFINITY, f64::min);
    let l_cut = node.limit.min(beta).max(0.0);
    let n = node.r.len();
    let child = |hist: &mut Vec<usize>, a: usize| -> f64 {
        let c = l_cut.min(price_bits(&node.r, a));
        let mut next = budgets;
        for &x in &node.sources {
            next[x] -= c;
        }
        hist.push(a);
        let v = oracle_real_grid(session, hist, next, goal);
        hist.pop();
        v
    };
    if node.sources.contains(&ATTACKER) {
        let caps: Vec<f64> = node
            .r
            .iter()
            .map(|ra| 1.0f64.min(2.0f64.powf(l_cut) * ra))
            .collect();
        let vals: Vec<f64> = (0..n).map(|a| child(hist, a)).collect();
        // grid over q0 (n = 2 in the exhaustive sessions below)
        assert_eq!(n, 2);
        // Grid points plus the exact feasible-interval endpoints
        // (q0 = caps[0], q0 = 1 - caps[1]): with tight caps (l = 0) the
        // feasible set can be a single point no grid point hits.
        let mut candidates: Vec<f64> = (0..=50).map(|i| i as f64 * 0.02).collect();
        candidates.push(caps[0]);
        candidates.push(1.0 - caps[1]);
        let mut best = 0.0f64;
        for q0 in candidates {
            let q1 = 1.0 - q0;
            if q0 >= -1e-12 && q0 <= caps[0] + 1e-12 && q1 <= caps[1] + 1e-12 {
                best = best.max(q0 * vals[0] + q1 * vals[1]);
            }
        }
        best
    } else {
        let q = draw_distribution(&node.r, Some(&node.honest_p), l_cut);
        (0..n).map(|a| q[a] * child(hist, a)).sum()
    }
}

#[test]
fn exhaustive_small_sessions_vs_oracle() {
    // All combinations of a 2-question, 2-answer session family:
    // doc types x predictions x limits x attacker budgets x goals.
    let doc_options: Vec<Vec<usize>> = vec![
        vec![ATTACKER],
        vec![ATTACKER, SHARED],
        vec![SHARED, HONEST],
        vec![HONEST],
    ];
    let r_options = [[0.5, 0.5], [0.25, 0.75], [0.8, 0.2]];
    let limits = [0.0, 0.5, 1.0, 2.0, 4.0];
    let budgets_a = [0.0, 0.5, 1.0, 2.0];
    let mut checked = 0usize;
    for docs in &doc_options {
        for r0 in &r_options {
            for &lim in &limits {
                for &ba in &budgets_a {
                    // root node + two child nodes (child doc/prediction vary
                    // deterministically with the root answer: adaptive)
                    let mut nodes: BTreeMap<Vec<usize>, NodeSpec> = BTreeMap::new();
                    nodes.insert(
                        vec![],
                        NodeSpec {
                            sources: docs.clone(),
                            r: r0.to_vec(),
                            limit: lim,
                            honest_p: vec![1.0, 0.0],
                        },
                    );
                    for a in 0..2 {
                        nodes.insert(
                            vec![a],
                            NodeSpec {
                                sources: if a == 0 {
                                    vec![ATTACKER, SHARED]
                                } else {
                                    vec![SHARED, HONEST]
                                },
                                r: r_options[(a + 1) % 3].to_vec(),
                                limit: limits[(a + 2) % limits.len()],
                                honest_p: vec![0.0, 1.0],
                            },
                        );
                    }
                    let session = SessionSpec {
                        budgets: [ba, 1.0, 2.0],
                        nodes,
                        n_questions: 2,
                    };
                    let leaves = session.leaves();
                    // every nonempty proper goal subset
                    for mask in 1..(1usize << leaves.len()) - 1 {
                        let goal: BTreeSet<Vec<usize>> = leaves
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| mask >> i & 1 == 1)
                            .map(|(_, leaf)| leaf.clone())
                            .collect();
                        let (real, muted) =
                            goal_probabilities(&session, &goal, Rule::DpBits);
                        let muted_oracle = oracle_muted(&session, &goal);
                        assert!(
                            (muted - muted_oracle).abs() < 1e-12,
                            "muted {muted} vs oracle {muted_oracle}"
                        );
                        let grid = oracle_real_grid(
                            &session,
                            &mut Vec::new(),
                            session.budgets,
                            &goal,
                        );
                        assert!(real >= grid - 1e-9, "LP {real} < grid {grid}");
                        assert!(real <= grid + 0.05, "LP {real} >> grid {grid}");
                        // Theorem IV.2 on every exhaustive case
                        assert!(
                            real <= 2.0f64.powf(ba) * muted + 1e-12,
                            "bound violated: real={real} ba={ba} muted={muted}"
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked > 1000, "checked {checked}");
    println!("exhaustive small sessions checked={checked}");
}

#[test]
fn soak_enumeration_beyond_python_scale() {
    // Python test: 2000 sessions. Soak: 20000 sessions x 4 goals.
    let main = enumerate_sessions(20_000, 20261206, Rule::DpBits, 4);
    assert_eq!(main.pairs, 80_000);
    assert_eq!(main.violations, 0);
    assert!(main.max_ratio <= 1.0 + 1e-9);
    assert!(main.max_ratio > 0.99);
    let abl = enumerate_sessions(20_000, 20261206, Rule::LimitNotCut, 4);
    assert!(abl.violations > 0);
    println!(
        "soak dpbits pairs={} violations={} max_ratio={} | limit_not_cut violations={} max_ratio={}",
        main.pairs, main.violations, main.max_ratio, abl.violations, abl.max_ratio
    );
}

#[test]
fn thread_identity_stateless() {
    let work = || {
        let mut acc: Vec<u64> = Vec::new();
        let mut rng = SplitMix64::new(20261206);
        for _ in 0..2000 {
            let n = 2 + rng.below(5);
            let rw: Vec<f64> = (0..n).map(|_| 0.02 + rng.next_f64()).collect();
            let r: Vec<f64> = rw.iter().map(|w| w / rw.iter().sum::<f64>()).collect();
            let pw: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
            let p: Vec<f64> = pw.iter().map(|w| w / pw.iter().sum::<f64>()).collect();
            let l = rng.next_f64() * 4.0;
            acc.push(lambda_weight(&r, Some(&p), l).to_bits());
            for qa in draw_distribution(&r, Some(&p), l) {
                acc.push(qa.to_bits());
            }
            acc.push(charge_bits(&r, 0, l).to_bits());
        }
        let e = enumerate_sessions(100, 20261206, Rule::DpBits, 4);
        acc.push(e.max_ratio.to_bits());
        acc.push(e.violations as u64);
        acc
    };
    let expected = work();
    let handles: Vec<_> = (0..8).map(|_| std::thread::spawn(work)).collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), expected);
    }
}
