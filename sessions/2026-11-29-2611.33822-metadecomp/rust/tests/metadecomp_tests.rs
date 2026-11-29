//! Rust tests for the MetaDecomp port (arXiv:2611.33822).
//!
//! - Unit tests for schema / DAG / memory / env primitives.
//! - Python-vs-Rust parity sweep over `tests/parity_cases.txt`
//!   (generated from the Python implementation by `../parity_dump.py`):
//!   200 `effect_satisfied` cases, 27 DAG acyclicity cases, and 73
//!   `reachable_paths` recall cases against a dumped trained memory
//!   (45 methods, 40 states).
//! - The full E1-E6 experiment mirror lives in `src/bin/verify.rs`.

use metadecomp::{
    effect_satisfied, field_from_name, Env, Kind, Label, Difficulty, MetaDecompAgent, Op,
    OuterLoop, ProceduralMemory, Realization, Schema, Task, TransitionDag, V_FALSE, V_TRUE,
    GOAL,
};
use std::collections::HashSet;

fn parse_state(s: &str) -> Vec<u8> {
    s.split(',').map(|x| x.parse::<u8>().unwrap()).collect()
}

fn parse_obs(s: &str) -> [u8; 6] {
    let v = parse_state(s);
    assert_eq!(v.len(), 6);
    [v[0], v[1], v[2], v[3], v[4], v[5]]
}

fn parse_ops(s: &str) -> Vec<Op> {
    if s.is_empty() {
        return Vec::new();
    }
    s.split(',').map(|x| Op::from_name(x).unwrap()).collect()
}

#[test]
fn schema_project_and_expand() {
    let mut s = Schema::new();
    assert_eq!(s.fields, vec![0, 1, 2]);
    assert_eq!(
        s.project(&[V_TRUE, 0, V_FALSE, 0, 0, 0]),
        vec![V_TRUE, 0, V_FALSE]
    );
    assert!(s.expand(3));
    assert_eq!(s.fields, vec![0, 1, 2, 3]);
    assert!(!s.expand(3));
}

#[test]
fn dag_acyclic_and_topo() {
    let dag = TransitionDag::new(
        vec![Op::Search, Op::Take, Op::Place],
        vec![(Op::Search, Op::Take), (Op::Take, Op::Place)],
    );
    assert!(dag.is_acyclic());
    assert_eq!(
        dag.topological_order(),
        Some(vec![Op::Search, Op::Take, Op::Place])
    );
    let cyc = TransitionDag::new(
        vec![Op::Clean, Op::Place],
        vec![(Op::Clean, Op::Place), (Op::Place, Op::Clean)],
    );
    assert!(!cyc.is_acyclic());
    assert_eq!(cyc.topological_order(), None);
}

#[test]
fn memory_coarse_schema_hides_cleaning() {
    let mut mem = ProceduralMemory::new(Schema::new());
    mem.add_realization(Realization::new(
        [V_TRUE, V_TRUE, V_FALSE, V_FALSE, 0, 0],
        [V_TRUE, V_TRUE, V_FALSE, V_TRUE, 0, 0],
        vec![Op::Clean],
    ));
    assert_eq!(mem.n_methods(), 0);
    mem.schema.expand(3);
    mem.add_realization(Realization::new(
        [V_TRUE, V_TRUE, V_FALSE, V_FALSE, 0, 0],
        [V_TRUE, V_TRUE, V_FALSE, V_TRUE, 0, 0],
        vec![Op::Clean],
    ));
    assert_eq!(mem.n_methods(), 1);
    mem.add_realization(Realization::new(
        [V_TRUE, V_TRUE, V_FALSE, V_FALSE, 0, 0],
        [V_TRUE, V_TRUE, V_FALSE, V_TRUE, 0, 0],
        vec![Op::Scrub],
    ));
    assert_eq!(mem.n_methods(), 2);
    mem.reproject(Schema::with_fields(&[0, 1, 2, 3]));
    assert_eq!(mem.n_methods(), 2);
}

#[test]
fn effect_satisfied_units() {
    // place is satisfied only when placed is true.
    assert!(effect_satisfied(
        Op::Place,
        &[V_TRUE, V_TRUE, V_TRUE, V_TRUE, 0, 0]
    ));
    assert!(!effect_satisfied(
        Op::Place,
        &[V_TRUE, V_TRUE, V_FALSE, V_TRUE, 0, 0]
    ));
    // search is satisfied when found is true, regardless of the rest.
    assert!(effect_satisfied(Op::Search, &[V_TRUE, 0, 0, 0, 0, 0]));
    assert!(!effect_satisfied(Op::Search, &[V_FALSE, 0, 0, 0, 0, 0]));
    // unknown values never satisfy an effect.
    assert!(!effect_satisfied(Op::Clean, &[0, V_TRUE, 0, 0, 0, 0]));
}

#[test]
fn env_place_needs_clean_and_open() {
    // Dirt-A task in a closed container: place fails until open.
    let task = Task::new(Kind::A, Label::Pick, Difficulty::Easy, true);
    let mut env = Env::new(task, 1);
    // Force success probabilities to 1 by seeding repeatedly is not
    // possible; instead drive the env through its public step API and
    // assert the structural property: place is rejected while the
    // container is closed even with clean == 1.
    env.true_state[1] = V_TRUE; // possessed
    env.true_state[3] = V_TRUE; // clean
    env.true_state[4] = V_FALSE; // open == 0 (closed)
    let (_obs, ok, _done) = env.step(Op::Place);
    assert!(!ok, "place must fail while the container is closed");
    env.true_state[4] = V_TRUE; // open
    // Now place may succeed (0.97) or fail on the random draw; either
    // way the precondition gate has passed, so retry a few seeds.
    let mut succeeded = false;
    for seed in 0..50u64 {
        let mut e2 = Env::new(
            Task::new(Kind::A, Label::Pick, Difficulty::Easy, true),
            seed,
        );
        e2.true_state[1] = V_TRUE;
        e2.true_state[3] = V_TRUE;
        e2.true_state[4] = V_TRUE;
        let (_, ok2, done2) = e2.step(Op::Place);
        if ok2 && done2 {
            succeeded = true;
            break;
        }
    }
    assert!(succeeded, "place should succeed on some seed once open");
}

#[test]
fn outer_loop_learns_schema_on_mixed_tasks() {
    let mut outer = OuterLoop::new();
    metadecomp::train_memory(
        &mut outer,
        8,
        8,
        20261129,
        &metadecomp::DEFAULT_KINDS,
    );
    assert!(
        outer.schema.fields.contains(&3),
        "schema should have learned the clean field: {:?}",
        outer.schema.fields
    );
    assert!(outer.memory.n_methods() >= 4);
}

#[test]
fn agent_runs_and_is_deterministic() {
    let mut outer = OuterLoop::new();
    metadecomp::train_memory(
        &mut outer,
        8,
        8,
        20261129,
        &metadecomp::DEFAULT_KINDS,
    );
    let agent = MetaDecompAgent::new();
    let tasks = metadecomp::make_tasks(20, 20261129, &metadecomp::DEFAULT_KINDS, 0.5);
    let r1: Vec<bool> = tasks
        .iter()
        .enumerate()
        .map(|(i, t)| agent.run(&outer, t, 20261129 * 1_000_003 + i as u64, None).success)
        .collect();
    let r2: Vec<bool> = tasks
        .iter()
        .enumerate()
        .map(|(i, t)| agent.run(&outer, t, 20261129 * 1_000_003 + i as u64, None).success)
        .collect();
    assert_eq!(r1, r2, "agent runs must be deterministic given a seed");
    assert!(r1.iter().any(|&s| s), "some tasks should succeed");
}

/// Python-vs-Rust parity sweep over `parity_cases.txt`.
#[test]
fn parity_cases() {
    let text = include_str!("parity_cases.txt");
    let mut n_eff = 0usize;
    let mut n_dag = 0usize;
    let mut n_recall = 0usize;
    let mut schema_fields: Vec<usize> = Vec::new();
    let mut mem: Option<ProceduralMemory> = None;
    let mut mem_lines: Vec<String> = Vec::new();

    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('|').collect();
        match parts[0] {
            "eff" => {
                let op = Op::from_name(parts[1]).unwrap();
                let obs = parse_obs(parts[2]);
                let expected = parts[3] == "1";
                assert_eq!(
                    effect_satisfied(op, &obs),
                    expected,
                    "effect_satisfied mismatch on line: {}",
                    line
                );
                n_eff += 1;
            }
            "dag" => {
                let ops = parse_ops(parts[1]);
                let edges: Vec<(Op, Op)> = if parts[2].is_empty() {
                    Vec::new()
                } else {
                    parts[2]
                        .split(',')
                        .map(|e| {
                            let (a, b) = e.split_once('>').unwrap();
                            (Op::from_name(a).unwrap(), Op::from_name(b).unwrap())
                        })
                        .collect()
                };
                let dag = TransitionDag::new(ops, edges);
                let expected = parts[3] == "1";
                assert_eq!(dag.is_acyclic(), expected, "dag mismatch on line: {}", line);
                n_dag += 1;
            }
            "schema" => {
                schema_fields = parts[1]
                    .split(',')
                    .map(|f| field_from_name(f).unwrap())
                    .collect();
            }
            "mem" => {
                mem_lines.push(line.to_string());
            }
            "recall" => {
                // Build the memory lazily on the first recall line.
                if mem.is_none() {
                    let schema = Schema::with_fields(&schema_fields);
                    let mut m = ProceduralMemory::new(schema);
                    for ml in &mem_lines {
                        let mp: Vec<&str> = ml.split('|').collect();
                        let u = parse_state(mp[1]);
                        let v = parse_state(mp[2]);
                        let ops = parse_ops(mp[3]);
                        let dag = TransitionDag::from_ops(&ops);
                        // Insert directly, preserving dump order.
                        let key = (u, v);
                        if let Some(pos) =
                            m.methods.iter().position(|(k, _)| *k == key)
                        {
                            if !m.methods[pos].1.contains(&dag) {
                                m.methods[pos].1.push(dag);
                            }
                        } else {
                            m.methods.push((key, vec![dag]));
                        }
                    }
                    mem = Some(m);
                }
                let m = mem.as_ref().unwrap();
                let state = parse_state(parts[1]);
                let expected = parts[2];
                let paths = m.reachable_paths(&state, &GOAL, &HashSet::new(), 3);
                let got = if paths.is_empty() {
                    "NONE".to_string()
                } else {
                    let ops: Vec<String> = paths[0]
                        .1
                        .iter()
                        .flat_map(|d| d.ops.iter().map(|o| o.name().to_string()))
                        .collect();
                    if ops.is_empty() {
                        "EMPTY".to_string()
                    } else {
                        ops.join(",")
                    }
                };
                assert_eq!(got, expected, "recall mismatch on line: {}", line);
                n_recall += 1;
            }
            _ => panic!("unknown parity line: {}", line),
        }
    }
    assert_eq!(n_eff, 200, "expected 200 effect_satisfied cases");
    assert_eq!(n_dag, 27, "expected 27 DAG cases");
    assert!(n_recall >= 70, "expected >= 70 recall cases, got {}", n_recall);
    let m = mem.unwrap();
    assert_eq!(m.n_methods(), 45, "dumped memory should have 45 methods");
    assert_eq!(m.n_states(), 40, "dumped memory should have 40 states");
}
