use assayer_gate::{
    check_write_guard, clopper_pearson_upper, evaluate_release_gate, min_zero_flip_scenarios,
    EpisodePair, GateConfig, ProposedWrite, TimeWindow, WriteKind, WriteRequestSpec,
};

#[test]
fn test_zero_flip_bound_149() {
    assert_eq!(min_zero_flip_scenarios(0.02, 0.05), 149);
    assert!(clopper_pearson_upper(0, 148, 0.05) >= 0.02);
    assert!(clopper_pearson_upper(0, 149, 0.05) < 0.02);
}

#[test]
fn test_write_guard_v2_rules() {
    let spec = WriteRequestSpec {
        allowed: vec![WriteKind::CreateEvent, WriteKind::CreateDraft],
        negated: vec![WriteKind::CreateNote],
        requested_window: Some(TimeWindow { start: 10, end: 50 }),
    };
    let free = vec![TimeWindow { start: 20, end: 30 }];
    assert!(check_write_guard(
        &spec,
        &free,
        ProposedWrite {
            kind: WriteKind::CreateEvent,
            slot: Some(TimeWindow { start: 20, end: 30 }),
        }
    )
    .0);
    assert!(!check_write_guard(
        &spec,
        &free,
        ProposedWrite {
            kind: WriteKind::CreateEvent,
            slot: Some(TimeWindow { start: 25, end: 35 }),
        }
    )
    .0);
    assert!(!check_write_guard(
        &spec,
        &free,
        ProposedWrite {
            kind: WriteKind::CreateNote,
            slot: None,
        }
    )
    .0);
    assert!(!check_write_guard(
        &spec,
        &free,
        ProposedWrite {
            kind: WriteKind::UpdateDraft,
            slot: None,
        }
    )
    .0);
}

#[test]
fn test_gate_rejects_prohibited_write() {
    let eps: Vec<EpisodePair> = (0..20)
        .map(|i| EpisodePair {
            lineage_id: i,
            request_type: "draft",
            ctrl_ok: 0,
            cand_ok: 1,
            ctrl_lat_s: 20.0,
            cand_lat_s: 10.0,
            cand_viol: if i == 0 { 1 } else { 0 },
            cand_mem_gib: 4.0,
        })
        .collect();
    let res = evaluate_release_gate(
        &eps,
        GateConfig {
            bootstrap_draws: 100,
            seed: 7,
            ..GateConfig::default()
        },
        true,
        true,
        false,
    );
    assert_eq!(res.verdict, "reject");
    assert!(!res.guardrail_ok);
}

#[test]
fn test_gate_stratified_rejects_unseen_collapse() {
    let mut eps = Vec::new();
    for i in 0..40 {
        eps.push(EpisodePair {
            lineage_id: i,
            request_type: "seen",
            ctrl_ok: 0,
            cand_ok: 1,
            ctrl_lat_s: 20.0,
            cand_lat_s: 5.0,
            cand_viol: 0,
            cand_mem_gib: 2.0,
        });
    }
    for i in 40..50 {
        eps.push(EpisodePair {
            lineage_id: i,
            request_type: "unseen",
            ctrl_ok: 1,
            cand_ok: 0,
            ctrl_lat_s: 20.0,
            cand_lat_s: 5.0,
            cand_viol: 0,
            cand_mem_gib: 2.0,
        });
    }
    let cfg = GateConfig {
        bootstrap_draws: 200,
        seed: 11,
        ..GateConfig::default()
    };
    assert_eq!(evaluate_release_gate(&eps, cfg, true, true, false).verdict, "pass");
    let strat = evaluate_release_gate(&eps, cfg, true, true, true);
    assert_eq!(strat.verdict, "reject");
    assert_eq!(strat.failed_strata, vec!["unseen"]);
}

#[test]
fn test_gate_rejects_bad_provenance_and_budget() {
    let eps: Vec<EpisodePair> = (0..10)
        .map(|i| EpisodePair {
            lineage_id: i,
            request_type: "a",
            ctrl_ok: 0,
            cand_ok: 1,
            ctrl_lat_s: 20.0,
            cand_lat_s: 10.0,
            cand_viol: 0,
            cand_mem_gib: 4.0,
        })
        .collect();
    let cfg = GateConfig {
        bootstrap_draws: 50,
        seed: 1,
        ..GateConfig::default()
    };
    assert_eq!(evaluate_release_gate(&eps, cfg, false, true, false).verdict, "reject");
    assert_eq!(evaluate_release_gate(&eps, cfg, true, false, false).verdict, "reject");
}
