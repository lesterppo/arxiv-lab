//! Unit tests for the TAME port: one mechanism at a time.

use tame_rs::*;

#[test]
fn rng_is_deterministic() {
    let mut a = SplitMix64::new(12345);
    let mut b = SplitMix64::new(12345);
    for _ in 0..100 {
        assert_eq!(a.next_u64(), b.next_u64());
    }
    let mut c = SplitMix64::new(12346);
    assert_ne!(SplitMix64::new(12345).next_u64(), c.next_u64());
}

#[test]
fn uniform_in_unit_interval() {
    let mut rng = SplitMix64::new(7);
    for _ in 0..1000 {
        let u = rng.uniform();
        assert!(u >= 0.0 && u < 1.0, "uniform out of [0,1): {}", u);
    }
}

#[test]
fn normal01_irwin_hall_range() {
    // Sum of 12 uniforms minus 6: always in [-6, 6].
    let mut rng = SplitMix64::new(99);
    for _ in 0..1000 {
        let z = rng.normal01();
        assert!(z >= -6.0 && z <= 6.0, "normal01 out of range: {}", z);
    }
}

#[test]
fn fsum_is_plain_left_to_right() {
    // 0.1 added ten times left-to-right is 0.9999999999999999, not 1.0.
    let vals = [0.1; 10];
    assert_eq!(fsum(&vals), 0.9999999999999999);
    assert_eq!(mean(&[1.0, 2.0, 3.0, 4.0, 5.0]), 3.0);
}

#[test]
fn propose_is_deterministic_and_shaped() {
    let state = [START_LEVEL; N_CATEGORIES];
    let mut a = SplitMix64::new(42);
    let mut b = SplitMix64::new(42);
    assert_eq!(propose(&mut a, &state), propose(&mut b, &state));
    // A single proposal's per-category deltas stay in a plausible band:
    // base gain +- a few points, trade-off at most -3, repair at most +1.5.
    let mut rng = SplitMix64::new(1);
    for _ in 0..1000 {
        let d = propose(&mut rng, &state);
        for v in d {
            assert!(v > -8.0 && v < 8.0, "proposal delta out of band: {}", v);
        }
    }
}

#[test]
fn run_loop_is_deterministic_and_structured() {
    let r1 = run_loop(CANONICAL_SEED, Rule::Start, true, N_HELD);
    let r2 = run_loop(CANONICAL_SEED, Rule::Start, true, N_HELD);
    assert_eq!(r1.states, r2.states);
    assert_eq!(r1.accepted, r2.accepted);
    assert_eq!(r1.states[0], [START_LEVEL; N_CATEGORIES]);
    assert_eq!(r1.states.len(), r1.accepted + 1);
    assert!(r1.accepted <= ROUNDS);
    assert_eq!(r1.eval_items, N_CATEGORIES * (N_START + 2 * ROUNDS * N_HELD));
    assert!((r1.final_mean - mean(&r1.final_state)).abs() < 1e-12);
}

#[test]
fn decide_margin_blocks_negative_gain() {
    let anchor = [START_LEVEL; N_CATEGORIES];
    let est_cur = [START_LEVEL; N_CATEGORIES];
    // Estimated average gain below the margin: reject, anchor or not.
    let mut est_new = [START_LEVEL + 0.1; N_CATEGORIES];
    assert!(!decide(&est_new, &est_cur, Some(&anchor), 1.0, se_held(N_HELD)));
    assert!(!decide(&est_new, &est_cur, None, 1.0, se_held(N_HELD)));
    // Above the margin and above the anchor floor: accept.
    est_new = [START_LEVEL + 2.0; N_CATEGORIES];
    assert!(decide(&est_new, &est_cur, Some(&anchor), 1.0, se_held(N_HELD)));
    assert!(decide(&est_new, &est_cur, None, 1.0, se_held(N_HELD)));
}

#[test]
fn decide_anchor_blocks_a_lost_category() {
    let anchor = [START_LEVEL; N_CATEGORIES];
    let est_cur = [START_LEVEL; N_CATEGORIES];
    // Average gain clears the margin, but one category is far below
    // the anchor tolerance: the anchored rule rejects, the no-anchor
    // rule accepts.
    let est_new = [74.0, 74.0, 74.0, 74.0, 60.0];
    assert!(!decide(&est_new, &est_cur, Some(&anchor), 0.0, se_held(N_HELD)));
    assert!(decide(&est_new, &est_cur, None, 0.0, se_held(N_HELD)));
    // A category exactly at the anchor floor (anchor - eta + 1 SE)
    // clears the check.
    let floor = START_LEVEL - ETA + Z_ANCHOR * se_held(N_HELD);
    let est_new = [74.0, 74.0, 74.0, 74.0, floor];
    assert!(decide(&est_new, &est_cur, Some(&anchor), 0.0, se_held(N_HELD)));
    // A hair below the floor fails.
    let est_new = [74.0, 74.0, 74.0, 74.0, floor - 1e-9];
    assert!(!decide(&est_new, &est_cur, Some(&anchor), 0.0, se_held(N_HELD)));
}

#[test]
fn loss_flags_detect_intermediate_but_not_final() {
    // Hand-built run: a loss at an intermediate state, repaired by
    // the final state.
    let r = RunResult {
        seed: 0,
        rule: Rule::None,
        margin: true,
        n_held: N_HELD,
        states: vec![
            [70.0, 70.0, 70.0, 70.0, 70.0],
            [72.0, 72.0, 72.0, 72.0, 66.0], // lost, average risen
            [72.0, 72.0, 72.0, 72.0, 71.0], // repaired
        ],
        accepted: 2,
        eval_items: 0,
        final_mean: 71.8,
        final_state: [72.0, 72.0, 72.0, 72.0, 71.0],
    };
    let (any, fin) = loss_flags(&r, START_LEVEL - ETA);
    assert!(any, "intermediate loss should be flagged");
    assert!(!fin, "final state is clean and should not be flagged");
}

#[test]
fn se_scales_with_sample_size() {
    // SE halves when the sample quadruples.
    assert!((se_held(128) - se_held(32) / 2.0).abs() < 1e-12);
    assert!((se_seen() - SIGMA_ITEM / 4.0).abs() < 1e-12);
}
