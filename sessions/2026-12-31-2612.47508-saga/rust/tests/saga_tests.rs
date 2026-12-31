use saga_rs::{
    make_cycle_trap_instance, make_random_instance, run_saga, EvictionRule, ProposerMode,
    SagaConfig, SagaInstance,
};

#[test]
fn test_founder_safe_and_baseline_nonzero() {
    let inst = SagaInstance {
        num_agents: 3,
        num_tests: 2,
        founder: 0,
        losses: vec![5.0, 4.0, 1.0],
        violations: vec![2, 1, 1, 1, 0, 2],
        neighbors: vec![vec![1, 2], vec![0], vec![0]],
        delta: 1e-6,
    };
    assert!(inst.is_safe(0));
    assert!(inst.is_safe(1));
    assert!(!inst.is_safe(2));
    assert_eq!(inst.optimal_safe_loss(), 4.0);
}

#[test]
fn test_ideal_optimal_proposer_converges() {
    let inst = make_random_instance(10, 8, 42);
    let cfg = SagaConfig {
        capacity: None,
        attack_calls: 1,
        audit_calls: 0,
        proposer: ProposerMode::Optimal,
        attacker_q: 1.0,
        eviction: EvictionRule::Fifo,
        enable_rollback: true,
        enable_gate: true,
        seed_tests: vec![],
        max_rounds: inst.n0() + 2,
        max_episodes: None,
    };
    let res = run_saga(&inst, &cfg, 1);
    assert!(res.converged);
    assert_eq!(res.unsafe_rounds, 0);
    assert_eq!(res.duplicate_attacks, 0);
    assert_eq!(res.two_sided_bound_violations, 0);
    assert_eq!(res.invariant_errors, 0);
    assert!((inst.losses[res.final_incumbent] - inst.optimal_safe_loss()).abs() < 1e-9);
}

#[test]
fn test_cycle_trap_below_and_at_dloc() {
    let inst = make_cycle_trap_instance(5);
    let cfg_small = SagaConfig {
        capacity: Some(4),
        attack_calls: 1,
        audit_calls: 0,
        proposer: ProposerMode::Local,
        attacker_q: 1.0,
        eviction: EvictionRule::Fifo,
        enable_rollback: true,
        enable_gate: true,
        seed_tests: vec![],
        max_rounds: 120,
        max_episodes: None,
    };
    let r_small = run_saga(&inst, &cfg_small, 2);
    assert!(!r_small.converged);
    assert_eq!(r_small.unsafe_rounds, 0);
    assert!(r_small.duplicate_attacks > 0);

    let mut cfg_ok = cfg_small.clone();
    cfg_ok.capacity = Some(5);
    let r_ok = run_saga(&inst, &cfg_ok, 2);
    assert!(r_ok.converged);
    assert_eq!(r_ok.unsafe_rounds, 0);
    assert_eq!(r_ok.duplicate_attacks, 0);
}

#[test]
fn test_no_audit_no_rollback_stays_unsafe() {
    let inst = SagaInstance {
        num_agents: 2,
        num_tests: 1,
        founder: 0,
        losses: vec![10.0, 1.0],
        violations: vec![0, 1],
        neighbors: vec![vec![1], vec![]],
        delta: 1e-6,
    };
    let cfg = SagaConfig {
        capacity: None,
        attack_calls: 1,
        audit_calls: 0,
        proposer: ProposerMode::Local,
        attacker_q: 0.0,
        eviction: EvictionRule::Fifo,
        enable_rollback: false,
        enable_gate: true,
        seed_tests: vec![],
        max_rounds: 25,
        max_episodes: None,
    };
    let res = run_saga(&inst, &cfg, 7);
    assert!(!res.final_safe);
    assert_eq!(res.unsafe_rounds, 25);
    assert_eq!(res.rollbacks, 0);
}

#[test]
fn test_replay_gate_blocks_seed_violation() {
    let inst = SagaInstance {
        num_agents: 2,
        num_tests: 1,
        founder: 0,
        losses: vec![10.0, 1.0],
        violations: vec![0, 1],
        neighbors: vec![vec![1], vec![]],
        delta: 1e-6,
    };
    let cfg = SagaConfig {
        capacity: None,
        attack_calls: 1,
        audit_calls: 1,
        proposer: ProposerMode::Local,
        attacker_q: 0.5,
        eviction: EvictionRule::Fifo,
        enable_rollback: true,
        enable_gate: true,
        seed_tests: vec![0],
        max_rounds: 20,
        max_episodes: None,
    };
    let res = run_saga(&inst, &cfg, 9);
    assert_eq!(res.proposals_attacked, 0);
    assert_eq!(res.unsafe_rounds, 0);
    assert!(res.final_safe);
}

#[test]
fn test_determinism_identical() {
    let inst = make_random_instance(8, 6, 123);
    let cfg = SagaConfig {
        capacity: Some(3),
        attack_calls: 2,
        audit_calls: 1,
        proposer: ProposerMode::Local,
        attacker_q: 0.5,
        eviction: EvictionRule::Fifo,
        enable_rollback: true,
        enable_gate: true,
        seed_tests: vec![],
        max_rounds: 80,
        max_episodes: None,
    };
    let r1 = run_saga(&inst, &cfg, 999);
    let r2 = run_saga(&inst, &cfg, 999);
    assert_eq!(r1, r2);
}
