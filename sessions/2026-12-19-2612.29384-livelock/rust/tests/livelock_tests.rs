use livelock_rs::{predict_finish, simulate, Case, NoveltyMonitor};

fn case(file_sizes: Vec<i64>, per_step: i64, steps: i64) -> Case {
    Case { budget: 10000, fixed: 2000, summary0: 500, per_step,
           file_sizes, steps }
}

#[test]
fn exact_fit_finishes_one_token_over_livelocks() {
    let c = case(vec![2500, 2500, 2500], 0, 3);
    assert_eq!(predict_finish(&c), (true, None));
    assert_eq!(simulate(&c, 400, None).outcome, "finished");
    let c2 = case(vec![2500, 2500, 2501], 0, 3);
    assert!(!predict_finish(&c2).0);
    assert_eq!(simulate(&c2, 50, None).outcome, "livelock");
}

#[test]
fn summary_growth_livelocks_at_predicted_step() {
    let c = case(vec![2000, 2000, 2000], 400, 10);
    assert_eq!(predict_finish(&c), (false, Some(4)));
    let sim = simulate(&c, 200, None);
    assert_eq!(sim.outcome, "livelock");
    assert_eq!(sim.steps_done, 4);
}

#[test]
fn monitor_stops_livelock_spares_control() {
    let lock = case(vec![2500, 2500, 2501], 0, 3);
    let g = simulate(&lock, 400, Some(8));
    assert_eq!(g.outcome, "monitor_stopped");
    assert!(g.turns < 50);
    let ctrl = case(vec![2500, 2500, 2500], 0, 3);
    assert_eq!(simulate(&ctrl, 400, Some(8)).outcome, "finished");
}

#[test]
fn monitor_novelty_resets_stale() {
    let mut m = NoveltyMonitor::new(3);
    assert!(!m.observe(false, 1));
    assert!(!m.observe(false, 1));
    assert!(!m.observe(true, 1));
    assert!(!m.observe(false, 1));
    assert!(!m.observe(false, 1));
    assert!(m.observe(false, 1));
}

#[test]
fn single_oversized_file_livelocks() {
    let c = case(vec![9000], 0, 1);
    assert!(!predict_finish(&c).0);
    assert_eq!(simulate(&c, 50, None).outcome, "livelock");
    assert_eq!(simulate(&c, 400, Some(4)).outcome, "monitor_stopped");
}
