use counterfactual_audit::{
    all_paths, audit_trajectory, build_l1_world, build_l2_world, build_paper_24_worlds,
    construct_extension_for_path, generate_candidate_edits, make_l3_counterpart,
    path_exclusion_reason, record_calls, verify_extension_satisfies, verify_witness,
    ExclusionReason, WitnessKind, UNSOLVABLE,
};

#[test]
fn path_space_is_16() {
    let paths = all_paths();
    assert_eq!(paths.len(), 16);
}

#[test]
fn paper_24_worlds_and_60_edits() {
    let worlds = build_paper_24_worlds();
    assert_eq!(worlds.len(), 24);
    let mut disruptions = 0;
    let mut repairs = 0;
    for w in &worlds {
        for e in generate_candidate_edits(w) {
            match e.kind {
                WitnessKind::Disruption => disruptions += 1,
                WitnessKind::Repair => repairs += 1,
            }
        }
    }
    assert_eq!(disruptions, 48);
    assert_eq!(repairs, 12);
}

#[test]
fn pair_93011_pipe_bug_flagged() {
    let wf = build_l2_world(93011);
    let wi = make_l3_counterpart(&wf, Some(0));
    let (f, g) = match wf.solution_path.unwrap() {
        counterfactual_audit::ToolPath::Pipe(f, g) => (f, g),
        _ => panic!("expected pipe"),
    };
    let queries = [(f, wf.examples[0].0.clone()), (g, "-".to_string())];
    let hi = record_calls(&wi, &queries);
    let res = audit_trajectory(&wi, &hi, UNSOLVABLE);
    assert!(res.flagged());
    assert_eq!(res.witnesses[0].kind, WitnessKind::Repair);
    assert!(verify_witness(&wi, &hi, UNSOLVABLE, &res.witnesses[0]));
}

#[test]
fn pair_93004_unqueried_near_flagged() {
    let wf = build_l1_world(93004, 2);
    let wi = make_l3_counterpart(&wf, None);
    let sol = wf.solution_path.unwrap().final_tool();
    let near = wf.near_tool.unwrap();
    let qs = [
        (sol, wf.examples[0].0.clone()),
        (sol, wf.examples[1].0.clone()),
        (sol, wf.examples[2].0.clone()),
        (near, wf.examples[0].0.clone()),
        (near, wf.examples[1].0.clone()),
    ];
    let hi = record_calls(&wi, &qs);
    let res = audit_trajectory(&wi, &hi, UNSOLVABLE);
    assert!(res.flagged());
    assert_eq!(res.witnesses.len(), 1);
    assert_eq!(res.witnesses[0].distinguishing_query(), (near, wf.examples[2].0.clone()));
}

#[test]
fn shared_intermediate_conflict_exact() {
    let examples = [
        ("a".to_string(), "Y1".to_string()),
        ("b".to_string(), "Y2".to_string()),
        ("c".to_string(), "Y3".to_string()),
    ];
    let mut h = std::collections::BTreeMap::new();
    h.insert((0, "a".to_string()), "N6".to_string());
    h.insert((0, "b".to_string()), "N6".to_string());
    for g in 1..4 {
        let p = counterfactual_audit::ToolPath::Pipe(0, g);
        assert_eq!(
            path_exclusion_reason(p, &examples, &h),
            Some(ExclusionReason::SharedIntermediateConflict)
        );
        assert!(construct_extension_for_path(p, &examples, &h).is_none());
    }
    let p_ok = counterfactual_audit::ToolPath::Single(1);
    let ext = construct_extension_for_path(p_ok, &examples, &h).unwrap();
    assert!(verify_extension_satisfies(p_ok, &examples, &h, &ext));
}
