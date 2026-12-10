use std::thread;
use tmerge_rs::{make_group, naive_merge, serial_execute, tmerge, AgentTask, Rng, Step};

/// Property sweep: TMerge == serial oracle for every random group at
/// every conflict rate; recall+reuse partitions the steps; naive is
/// exact iff... (only asserted at p=0, where keys are disjoint).
#[test]
fn property_sweep_tmerge_always_serializable() {
    let mut rng = Rng::new(0x261214219);
    for trial in 0..2000 {
        let p = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0][trial % 7];
        let (tasks, initial) = make_group(&mut rng, p);
        let oracle = serial_execute(&tasks, &initial);
        let tm = tmerge(&tasks, &initial);
        assert_eq!(tm.final_ws, oracle.final_ws, "trial {trial} p={p}");
        let n: i64 = tasks.iter().map(|t| t.steps.len() as i64).sum();
        assert_eq!(tm.merge_model_calls + tm.reused, n);
        assert_eq!(tm.model_calls, n + tm.merge_model_calls);
        if p == 0.0 {
            assert_eq!(tm.merge_model_calls, 0);
            assert_eq!(naive_merge(&tasks, &initial).final_ws, oracle.final_ws);
        }
    }
}

/// Exhaustive small case: all read/write patterns of 2 agents x 2 steps
/// over 2 keys with fixed salts -- TMerge must equal serial everywhere,
/// and naive must diverge somewhere (design discriminates).
#[test]
fn exhaustive_small_patterns() {
    let initial = vec![5i64, 9];
    let mut naive_divergences = 0;
    let mut total = 0;
    // each step: read key in {0,1}, write key in {0,1} -> 4 options/step,
    // 4 steps -> 256 patterns
    for code in 0..256u32 {
        let mut opts = Vec::new();
        let mut c = code;
        for _ in 0..4 {
            opts.push(c % 4);
            c /= 4;
        }
        let mk = |agent: i64, o1: u32, o2: u32| AgentTask {
            agent_id: agent,
            steps: vec![
                Step { read_keys: vec![(o1 % 2) as usize], write_key: (o1 / 2) as usize, salt: 11 },
                Step { read_keys: vec![(o2 % 2) as usize], write_key: (o2 / 2) as usize, salt: 23 },
            ],
        };
        let tasks = vec![mk(0, opts[0], opts[1]), mk(1, opts[2], opts[3])];
        let oracle = serial_execute(&tasks, &initial);
        assert_eq!(tmerge(&tasks, &initial).final_ws, oracle.final_ws, "code {code}");
        if naive_merge(&tasks, &initial).final_ws != oracle.final_ws {
            naive_divergences += 1;
        }
        total += 1;
    }
    assert_eq!(total, 256);
    assert!(naive_divergences > 0, "naive never diverges: design broken");
}

/// Soak: one large group far beyond Python-suite scale.
#[test]
fn soak_large_group() {
    let mut rng = Rng::new(424242);
    let n_agents = 64usize;
    let hot = 16usize;
    let private = 8usize;
    let initial: Vec<i64> = (0..hot + private * n_agents)
        .map(|_| rng.range(0, 99))
        .collect();
    let mut tasks = Vec::new();
    for a in 0..n_agents {
        let mut steps = Vec::new();
        for _ in 0..200 {
            let pick = |rng: &mut Rng| {
                if rng.chance(0.5) {
                    rng.below(hot as u64) as usize
                } else {
                    hot + private * a + rng.below(private as u64) as usize
                }
            };
            let read_keys: Vec<usize> = (0..3).map(|_| pick(&mut rng)).collect();
            let write_key = pick(&mut rng);
            steps.push(Step { read_keys, write_key, salt: rng.range(0, 999) });
        }
        tasks.push(AgentTask { agent_id: a as i64, steps });
    }
    let oracle = serial_execute(&tasks, &initial);
    let tm = tmerge(&tasks, &initial);
    assert_eq!(tm.final_ws, oracle.final_ws);
    assert_eq!(tm.merge_model_calls + tm.reused, 64 * 200);
    assert!(tm.merge_model_calls > 0 && tm.merge_model_calls < 64 * 200);
}

/// Thread identity: the mechanism is stateless; 8 threads merging the
/// same group must produce identical results.
#[test]
fn thread_identity() {
    let mut rng = Rng::new(1357);
    let (tasks, initial) = make_group(&mut rng, 0.9);
    let expected = tmerge(&tasks, &initial);
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let tasks = tasks.clone();
            let initial = initial.clone();
            thread::spawn(move || tmerge(&tasks, &initial))
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), expected);
    }
}
