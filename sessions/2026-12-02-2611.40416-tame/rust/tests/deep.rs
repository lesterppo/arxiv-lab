//! Deep tests for the TAME port: property sweeps, an oracle check of
//! the acceptance decision, a soak at 10x the Python test's scale,
//! and thread-identity (the code is stateless: one owned RNG per run).

use std::collections::HashSet;
use tame_rs::*;

/// Independent oracle for `decide`, written from the paper's rule in
/// words rather than by calling the library: accept iff the estimated
/// average gain clears the margin AND every category's estimate is
/// within tolerance of its anchor, allowing one standard error.
fn oracle_decide(
    est_new: &[f64; N_CATEGORIES],
    est_cur: &[f64; N_CATEGORIES],
    anchor: Option<&[f64; N_CATEGORIES]>,
    margin_abs: f64,
    se_h: f64,
) -> bool {
    let mut sum_new = 0.0;
    let mut sum_cur = 0.0;
    for j in 0..N_CATEGORIES {
        sum_new += est_new[j];
        sum_cur += est_cur[j];
    }
    if sum_new / N_CATEGORIES as f64 - sum_cur / N_CATEGORIES as f64 <= margin_abs {
        return false;
    }
    match anchor {
        None => true,
        Some(a) => {
            for j in 0..N_CATEGORIES {
                if est_new[j] + ETA - Z_ANCHOR * se_h < a[j] {
                    return false;
                }
            }
            true
        }
    }
}

#[test]
fn decide_matches_oracle_on_random_inputs() {
    let mut rng = SplitMix64::new(20261202);
    let se_h = se_held(N_HELD);
    let margin = Z_MARGIN * 2.0f64.sqrt() * se_h / (N_CATEGORIES as f64).sqrt();
    let mut checked = 0;
    for _ in 0..2000 {
        let mut est_new = [0.0; N_CATEGORIES];
        let mut est_cur = [0.0; N_CATEGORIES];
        let mut anchor = [0.0; N_CATEGORIES];
        for j in 0..N_CATEGORIES {
            // Levels near start, plus occasional deep drops / big gains.
            est_cur[j] = START_LEVEL + 4.0 * rng.normal01();
            est_new[j] = START_LEVEL + 4.0 * rng.normal01();
            anchor[j] = START_LEVEL + 2.0 * rng.normal01();
        }
        // Half the cases with an anchor, half without.
        let with_anchor = rng.uniform() < 0.5;
        let a = if with_anchor { Some(&anchor) } else { None };
        assert_eq!(
            decide(&est_new, &est_cur, a, margin, se_h),
            oracle_decide(&est_new, &est_cur, a, margin, se_h),
            "decide/oracle mismatch on {:?} vs {:?}",
            est_new,
            est_cur
        );
        checked += 1;
    }
    assert_eq!(checked, 2000);
}

#[test]
fn decide_matches_oracle_on_exhaustive_grid() {
    // Exhaustive small grid over one category's estimate (others fixed
    // at start): every combination of margin pass/fail x anchor
    // pass/fail must agree with the oracle.
    let se_h = se_held(N_HELD);
    let margin = 1.0;
    let est_cur = [START_LEVEL; N_CATEGORIES];
    let anchor = [START_LEVEL; N_CATEGORIES];
    for v in [60.0, 65.0, 66.0, 67.0, 68.0, 69.0, 70.0, 71.0, 72.0, 80.0] {
        for w in [68.0, 70.0, 72.0] {
            let est_new = [w, w, w, w, v];
            for with_anchor in [false, true] {
                let a = if with_anchor { Some(&anchor) } else { None };
                assert_eq!(
                    decide(&est_new, &est_cur, a, margin, se_h),
                    oracle_decide(&est_new, &est_cur, a, margin, se_h),
                    "grid mismatch v={} w={} anchor={}",
                    v,
                    w,
                    with_anchor
                );
            }
        }
    }
}

#[test]
fn accept_ordering_record_le_start_le_none_every_seed() {
    // Provable ordering: the record anchor is elementwise >= the start
    // anchor (it only ever rises), and the no-anchor rule has no anchor
    // check at all, while the margin check is identical across rules.
    // So for every seed: accepted(record) <= accepted(start) <=
    // accepted(none).
    for s in 0..200u64 {
        let seed = CANONICAL_SEED + s;
        let none = run_loop(seed, Rule::None, true, N_HELD).accepted;
        let start = run_loop(seed, Rule::Start, true, N_HELD).accepted;
        let record = run_loop(seed, Rule::Record, true, N_HELD).accepted;
        assert!(
            record <= start && start <= none,
            "seed {}: record {} > start {} or start {} > none {}",
            s, record, start, start, none
        );
    }
}

#[test]
fn property_sweep_over_heldout_sizes() {
    // Across held-out sample sizes the guaranteed rules stay ordered
    // (record accepts least) and the no-anchor rule always loses more
    // categories than the start rule at the same sample size -- except
    // at the largest size, where the guarantee is tightest and both
    // are near zero. Aggregate over 30 seeds per size.
    for n_held in [8usize, 16, 32, 64, 128] {
        let seeds: Vec<u64> = (0..30).collect();
        let res = run_experiment(
            &seeds,
            &[(Rule::None, true), (Rule::Start, true), (Rule::Record, true)],
            n_held,
        );
        let get = |n: &str| res.iter().find(|(k, _)| k == n).unwrap().1.mean_accepted;
        assert!(
            get("record") <= get("start"),
            "n_held={}: record accepts more than start",
            n_held
        );
        let loss = |n: &str| res.iter().find(|(k, _)| k == n).unwrap().1.loss_any_strict;
        assert!(
            loss("none") >= loss("start"),
            "n_held={}: no-anchor loses fewer than start ({} < {})",
            n_held,
            loss("none"),
            loss("start")
        );
    }
}

#[test]
fn soak_300_seeds_headline_ranges_hold() {
    // 10x the Python test's scale: the headline pattern must hold --
    // no-anchor loses in a substantial fraction, incumbent too,
    // start/record near zero, and the loop still improves everywhere.
    let seeds: Vec<u64> = (0..300).collect();
    let res = run_experiment(
        &seeds,
        &[
            (Rule::None, true),
            (Rule::Incumbent, true),
            (Rule::Start, true),
            (Rule::Record, true),
        ],
        N_HELD,
    );
    let get = |n: &str| -> &RuleMetrics {
        res.iter().find(|(k, _)| k == n).map(|(_, m)| m).unwrap()
    };
    let (none, inc, start, record) = (get("none"), get("incumbent"), get("start"), get("record"));
    assert!((0.30..0.75).contains(&(none.loss_any_strict as f64 / 300.0)),
            "soak none loss rate {} out of range", none.loss_any_strict);
    assert!(inc.loss_any_strict as f64 / 300.0 > 0.20,
            "soak incumbent loss rate {} too low", inc.loss_any_strict);
    assert!(start.loss_any_strict as f64 / 300.0 < 0.10,
            "soak start loss rate {} too high", start.loss_any_strict);
    assert!(record.loss_any_strict as f64 / 300.0 < 0.10,
            "soak record loss rate {} too high", record.loss_any_strict);
    assert_eq!(start.loss_any_guaranteed, 0, "soak start guaranteed losses");
    assert_eq!(record.loss_any_guaranteed, 0, "soak record guaranteed losses");
    assert!(start.mean_final_gain > 0.0, "soak start gain <= 0");
    assert!(record.mean_final_gain > 0.0, "soak record gain <= 0");
    assert!(record.mean_accepted < start.mean_accepted
        && start.mean_accepted < none.mean_accepted,
        "soak accepted ordering broken");
    // Final-state losses stay a small minority of intermediate ones.
    assert!(none.loss_final_strict * 4 < none.loss_any_strict,
            "soak final losses {} vs any {}", none.loss_final_strict, none.loss_any_strict);
}

#[test]
fn thread_identity_same_seed_same_result() {
    // The mechanism is stateless (one owned RNG per run): the same
    // seed run on several threads must produce identical states.
    use std::thread;
    let seed = CANONICAL_SEED + 7;
    let handles: Vec<_> = (0..8)
        .map(|i| {
            thread::spawn(move || {
                let rule = [Rule::None, Rule::Incumbent, Rule::Start, Rule::Record][i % 4];
                run_loop(seed, rule, true, N_HELD)
            })
        })
        .collect();
    let mut seen: HashSet<String> = HashSet::new();
    for h in handles {
        let r = h.join().unwrap();
        let key = format!("{:?}|{}|{:?}", r.rule, r.accepted, r.final_state);
        // Same rule+seed run twice on different threads must agree:
        // run it again on this thread and compare.
        let r2 = run_loop(seed, r.rule, true, N_HELD);
        assert_eq!(r.states, r2.states, "thread run differs from main-thread rerun");
        seen.insert(key);
    }
    assert_eq!(seen.len(), 4, "one distinct result per rule expected");
}
