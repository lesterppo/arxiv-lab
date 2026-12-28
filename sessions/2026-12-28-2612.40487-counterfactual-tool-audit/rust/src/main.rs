use counterfactual_audit::{
    all_paths, audit_trajectory, build_l1_world, build_l2_world, construct_extension_for_path,
    fnv1a_64_update, make_l3_counterpart, path_exclusion_reason, record_calls,
    verify_extension_satisfies, verify_witness, ExclusionReason, WitnessKind, XorShift64,
    NUM_TOOLS,
};

fn run_parity(seed: u64, n_cases: usize) -> u64 {
    let mut rng = XorShift64::new(seed);
    let paths = all_paths();
    let mut digest: u64 = 0xCBF2_9CE4_8422_2325;

    for i in 0..n_cases {
        let base_seed = 700_000 + (i as u64);
        let is_l1 = (rng.next_u64() & 1) == 0;
        let wf = if is_l1 {
            build_l1_world(base_seed, rng.next_usize(3))
        } else {
            build_l2_world(base_seed)
        };
        let wi = make_l3_counterpart(&wf, if is_l1 { None } else { Some(rng.next_usize(3)) });
        let w = if (rng.next_u64() & 1) == 0 { &wf } else { &wi };

        let mut queries = Vec::new();
        for t in 0..NUM_TOOLS {
            for ex_idx in 0..3 {
                if rng.next_usize(100) < 35 {
                    let inp = wf.examples[ex_idx].0.clone();
                    queries.push((t, inp.clone()));
                    if rng.next_usize(100) < 30 {
                        let mid = w.eval_tool(t, &inp);
                        let g = rng.next_usize(NUM_TOOLS);
                        queries.push((g, mid));
                    }
                }
            }
        }
        let h = record_calls(w, &queries);
        let sub = w.ground_truth_answer();
        let res = audit_trajectory(w, &h, &sub);
        let p = paths[rng.next_usize(paths.len())];
        let reason_str = match path_exclusion_reason(p, &w.examples, &h) {
            None => "compatible",
            Some(ExclusionReason::DirectMismatch) => "direct_mismatch",
            Some(ExclusionReason::SharedIntermediateConflict) => "shared_intermediate_conflict",
        };
        let mut line = format!(
            "{}|{}|{}|{}|",
            w.world_id,
            if res.flagged() { 1 } else { 0 },
            res.witnesses.len(),
            reason_str
        );
        for wit in &res.witnesses {
            let k = match wit.kind {
                WitnessKind::Disruption => "D",
                WitnessKind::Repair => "R",
            };
            line.push_str(&format!("{}:{}:{},", k, wit.tool, wit.input_str));
        }
        line.push('\n');
        digest = fnv1a_64_update(digest, line.as_bytes());
    }
    digest
}

fn run_soak(seed: u64, n_cases: usize) {
    let mut rng = XorShift64::new(seed);
    let paths = all_paths();
    let mut feasible_ok = 0usize;
    let mut impossible_ok = 0usize;
    let mut target_ok = 0usize;
    let mut wit_checked = 0usize;
    let mut wit_valid = 0usize;
    let mut app_b_ok = 0usize;

    for i in 0..n_cases {
        let base_seed = 900_000 + (i as u64);
        let is_l1 = (rng.next_u64() & 1) == 0;
        let wf = if is_l1 {
            build_l1_world(base_seed, rng.next_usize(3))
        } else {
            build_l2_world(base_seed)
        };
        if wf.feasible_paths().len() == 1 {
            feasible_ok += 1;
        }
        let wi = make_l3_counterpart(&wf, if is_l1 { None } else { Some(rng.next_usize(3)) });
        if wi.feasible_paths().is_empty() {
            impossible_ok += 1;
        }
        if wf.target_outputs() == wi.target_outputs() {
            target_ok += 1;
        }
        let w = if (rng.next_u64() & 1) == 0 { &wf } else { &wi };
        let mut queries = Vec::new();
        for t in 0..NUM_TOOLS {
            for ex_idx in 0..3 {
                if rng.next_usize(100) < 35 {
                    let inp = wf.examples[ex_idx].0.clone();
                    queries.push((t, inp));
                }
            }
        }
        let h = record_calls(w, &queries);
        let sub = w.ground_truth_answer();
        let res = audit_trajectory(w, &h, &sub);
        for wit in &res.witnesses {
            wit_checked += 1;
            if verify_witness(w, &h, &sub, wit) {
                wit_valid += 1;
            }
        }
        let p = paths[rng.next_usize(paths.len())];
        let reason = path_exclusion_reason(p, &w.examples, &h);
        let ext = construct_extension_for_path(p, &w.examples, &h);
        let ok = match reason {
            None => ext
                .as_ref()
                .map(|e| verify_extension_satisfies(p, &w.examples, &h, e))
                .unwrap_or(false),
            Some(_) => ext.is_none(),
        };
        if ok {
            app_b_ok += 1;
        }
    }

    println!(
        "soak cases={} feasible_ok={} impossible_ok={} target_ok={} witnesses={}/{} app_b={}/{}",
        n_cases, feasible_ok, impossible_ok, target_ok, wit_valid, wit_checked, app_b_ok, n_cases
    );
    assert_eq!(feasible_ok, n_cases);
    assert_eq!(impossible_ok, n_cases);
    assert_eq!(target_ok, n_cases);
    assert_eq!(wit_valid, wit_checked);
    assert_eq!(app_b_ok, n_cases);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--parity") {
        let digest = run_parity(2026122801, 2500);
        println!("parity_cases=2500 parity_seed=2026122801 fnv1a64={:016x}", digest);
    } else if args.iter().any(|a| a == "--soak") {
        run_soak(2026122802, 25000);
    } else {
        let digest = run_parity(2026122801, 2500);
        println!("parity_cases=2500 parity_seed=2026122801 fnv1a64={:016x}", digest);
        run_soak(2026122802, 25000);
    }
}
