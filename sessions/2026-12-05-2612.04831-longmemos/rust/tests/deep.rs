use longmemos_rs::*;
use std::collections::HashMap;

/// Property sweep: for random histories, LongMemOS current/previous must
/// equal ground truth derived independently from the extracted fact stream,
/// the hash chain must verify, and abstention must be exact.
#[test]
fn property_sweep_random_histories() {
    for seed in 0..200u64 {
        let mut rng = SplitMix64::new(9000 + seed);
        let turns = 50 + (seed as usize % 300);
        let (texts, history) = gen_history(&mut rng, turns, 0.0);
        let mut m = LongMemOS::new();
        for t in &texts {
            m.write(t);
        }
        assert!(m.store.verify(), "seed {}", seed);
        for entity in ENTITIES {
            for (attr, _) in ATTRS {
                let key = (entity.to_string(), attr.to_string());
                match history.get(&key) {
                    Some(hist) => {
                        assert_eq!(m.current(entity, attr).as_deref(),
                                   hist.last().map(|s| s.as_str()),
                                   "seed {} {:?} current", seed, key);
                        let expect_prev = if hist.len() >= 2 {
                            Some(hist[hist.len() - 2].as_str())
                        } else {
                            None
                        };
                        assert_eq!(m.previous(entity, attr).as_deref(), expect_prev,
                                   "seed {} {:?} previous", seed, key);
                    }
                    None => assert_eq!(m.current(entity, attr), None),
                }
            }
        }
    }
}

/// Unseen-phrasing degradation is monotone-ish: more unseen -> no better.
#[test]
fn unseen_degradation() {
    let acc = |p: f64| {
        run_benchmark(60, 240, 20261205, 0.10, 24, p).systems[0].1.current_acc()
    };
    let (a0, a1, a3) = (acc(0.0), acc(0.1), acc(0.3));
    assert!(a0 >= a1 && a1 >= a3, "{} {} {}", a0, a1, a3);
    assert!(a1 >= 0.85);
}

/// Generous summary matches current but never history (structural).
#[test]
fn summary_structural_limits() {
    let b = run_benchmark(60, 240, 20261205, 0.0, 96, 0.0);
    let summ = &b.systems[3].1;
    assert!(summ.current_acc() >= 0.99);
    assert_eq!(summ.prev_ok, 0);
}

/// Thread identity: stateless benchmark gives identical counts in threads.
#[test]
fn thread_identity() {
    let handles: Vec<_> = (0..4)
        .map(|_| std::thread::spawn(|| {
            run_benchmark(50, 240, 20261205, 0.10, 24, 0.0)
                .systems.into_iter().map(|(_, c)| c).collect::<Vec<_>>()
        }))
        .collect();
    let first = handles.into_iter().next().unwrap().join().unwrap();
    // re-run in main thread as oracle
    let oracle: Vec<Counts> = run_benchmark(50, 240, 20261205, 0.10, 24, 0.0)
        .systems.into_iter().map(|(_, c)| c).collect();
    assert_eq!(first, oracle);
}

/// Soak at a scale the Python test does not reach (2000 users x 240 turns).
#[test]
fn soak_2000_users() {
    let b = run_benchmark(2000, 240, 20261205, 0.10, 24, 0.0);
    let lm = &b.systems[0].1;
    let rag1 = &b.systems[1].1;
    assert_eq!(b.total_turns, 480_000);
    assert!(lm.current_acc() >= 0.99, "lm cur {}", lm.current_acc());
    assert!(lm.previous_acc() >= 0.99);
    assert!(rag1.updated_acc() <= 0.35, "rag upd {}", rag1.updated_acc());
    assert!(rag1.stale_rate() >= 0.60);
}

/// Exhaustive small histories: every sequence of 3 fact turns over
/// 2 entities x 1 attr x 2 values; current = last write per key.
#[test]
fn exhaustive_small() {
    let entities = ["Ana", "Ben"];
    let values = ["Oslo", "Perth"];
    let mut options: Vec<(usize, usize)> = Vec::new();
    for e in 0..2 {
        for v in 0..2 {
            options.push((e, v));
        }
    }
    for a in &options {
        for b in &options {
            for c in &options {
                let seq = [a, b, c];
                let mut m = LongMemOS::new();
                let mut truth: HashMap<&str, &str> = HashMap::new();
                for (e, v) in seq {
                    m.write(&format!("{}'s city is {}.", entities[*e], values[*v]));
                    truth.insert(entities[*e], values[*v]);
                }
                for e in entities {
                    assert_eq!(m.current(e, "city").as_deref(),
                               truth.get(e).copied());
                }
                assert!(m.store.verify());
            }
        }
    }
}
