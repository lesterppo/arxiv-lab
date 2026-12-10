use tmerge_rs::{
    input_hash, make_group, model_reply, naive_merge, serial_execute, tmerge,
    AgentTask, Rng, Step,
};

#[test]
fn hash_and_reply_deterministic_and_input_sensitive() {
    let step = Step { read_keys: vec![0, 1], write_key: 2, salt: 42 };
    let h = input_hash(0, 0, &step, &[10, 20], -1);
    assert_eq!(h, input_hash(0, 0, &step, &[10, 20], -1));
    assert_ne!(h, input_hash(0, 0, &step, &[10, 21], -1));
    assert_ne!(h, input_hash(0, 0, &step, &[10, 20], 7));
    assert_eq!(
        model_reply(0, 0, &step, &[10, 20], -1),
        model_reply(0, 0, &step, &[10, 20], -1)
    );
    assert_ne!(
        model_reply(0, 0, &step, &[10, 20], -1),
        model_reply(0, 0, &step, &[10, 21], -1)
    );
}

#[test]
fn no_conflict_zero_recalls_naive_exact() {
    let mut rng = Rng::new(7);
    for _ in 0..100 {
        let (tasks, initial) = make_group(&mut rng, 0.0);
        let oracle = serial_execute(&tasks, &initial);
        let tm = tmerge(&tasks, &initial);
        assert_eq!(tm.final_ws, oracle.final_ws);
        assert_eq!(tm.merge_model_calls, 0);
        assert_eq!(naive_merge(&tasks, &initial).final_ws, oracle.final_ws);
        assert!(tm.wall_cost < oracle.wall_cost);
    }
}

#[test]
fn high_conflict_tmerge_exact_naive_diverges() {
    let mut rng = Rng::new(261214219);
    let (mut naive_ok, mut tm_ok) = (0, 0);
    for _ in 0..300 {
        let (tasks, initial) = make_group(&mut rng, 0.9);
        let oracle = serial_execute(&tasks, &initial);
        naive_ok += (naive_merge(&tasks, &initial).final_ws == oracle.final_ws) as i32;
        tm_ok += (tmerge(&tasks, &initial).final_ws == oracle.final_ws) as i32;
    }
    assert_eq!(tm_ok, 300);
    assert!(naive_ok as f64 / 300.0 < 0.1, "naive_ok={naive_ok}");
}

#[test]
fn moderate_conflict_savings() {
    let mut rng = Rng::new(99);
    let (mut recalls, mut steps) = (0i64, 0i64);
    for _ in 0..300 {
        let (tasks, initial) = make_group(&mut rng, 0.2);
        let tm = tmerge(&tasks, &initial);
        assert_eq!(tm.final_ws, serial_execute(&tasks, &initial).final_ws);
        recalls += tm.merge_model_calls;
        steps += tasks.iter().map(|t| t.steps.len() as i64).sum::<i64>();
    }
    assert!(recalls > 0 && recalls < steps);
    assert!((recalls as f64 / steps as f64) < 0.6);
}

#[test]
fn single_agent_and_empty() {
    let tasks = vec![AgentTask {
        agent_id: 0,
        steps: vec![
            Step { read_keys: vec![0], write_key: 1, salt: 5 },
            Step { read_keys: vec![1], write_key: 0, salt: 6 },
        ],
    }];
    let initial = vec![3, 4];
    let tm = tmerge(&tasks, &initial);
    assert_eq!(tm.final_ws, serial_execute(&tasks, &initial).final_ws);
    assert_eq!(tm.merge_model_calls, 0);
    assert_eq!(tmerge(&[], &initial).final_ws, initial);
    assert_eq!(serial_execute(&[], &initial).final_ws, initial);
}
