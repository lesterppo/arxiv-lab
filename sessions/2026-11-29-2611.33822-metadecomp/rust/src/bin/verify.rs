//! `verify` binary mirroring the Python CPU test's experiments (E1-E6)
//! and assertions. Prints the results table and writes `results.json`
//! next to the binary's working directory (pass the output path as the
//! first argument, default `results.json`; pass a seed as the second
//! argument, default 20261129).
//!
//! The Rust RNG is SplitMix64 while the Python side uses Mersenne
//! Twister, so sampled task streams differ and absolute numbers differ
//! from the Python run; the asserted properties are the same.

use metadecomp::{
    run_experiment, run_transfer_experiment, ProceduralMemory, Realization, Schema, TransitionDag,
    V_FALSE, V_TRUE,
};
use std::collections::HashSet;
use std::io::Write;

const DEFAULT_SEED: u64 = 20261129;
const N: usize = 200;

fn check(name: &str, cond: bool, detail: &str, failures: &mut Vec<String>) {
    println!(
        "{} {}{}",
        if cond { "ok" } else { "FAIL" },
        name,
        if detail.is_empty() {
            String::new()
        } else {
            format!(" [{}]", detail)
        }
    );
    if !cond {
        failures.push(name.to_string());
    }
}

fn main() {
    let seed: u64 = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_SEED);
    println!("seed={}", seed);
    let mut failures: Vec<String> = Vec::new();

    // E1: units -- schema, DAGs, memory.
    let mut s = Schema::new();
    check(
        "E1 schema initial fields",
        s.fields == vec![0, 1, 2],
        &format!("{:?}", s.fields),
        &mut failures,
    );
    check(
        "E1 schema project unknown",
        s.project(&[V_TRUE, 0, V_FALSE, 0, 0, 0]) == vec![V_TRUE, 0, V_FALSE],
        "",
        &mut failures,
    );
    let expanded = s.expand(3);
    check(
        "E1 schema expand",
        expanded && s.fields == vec![0, 1, 2, 3],
        &format!("{:?}", s.fields),
        &mut failures,
    );
    check("E1 schema expand twice", !s.expand(3), "", &mut failures);

    let dag = TransitionDag::new(
        vec![
            metadecomp::Op::Search,
            metadecomp::Op::Take,
            metadecomp::Op::Place,
        ],
        vec![
            (metadecomp::Op::Search, metadecomp::Op::Take),
            (metadecomp::Op::Take, metadecomp::Op::Place),
        ],
    );
    check("E1 dag acyclic", dag.is_acyclic(), "", &mut failures);
    check(
        "E1 dag topo order",
        dag.topological_order()
            == Some(vec![
                metadecomp::Op::Search,
                metadecomp::Op::Take,
                metadecomp::Op::Place,
            ]),
        "",
        &mut failures,
    );
    // A cyclic DAG over placeholder ops: use two distinct ops with a
    // back edge (clean -> place, place -> clean).
    let cyc = TransitionDag::new(
        vec![metadecomp::Op::Clean, metadecomp::Op::Place],
        vec![
            (metadecomp::Op::Clean, metadecomp::Op::Place),
            (metadecomp::Op::Place, metadecomp::Op::Clean),
        ],
    );
    check("E1 cyclic dag rejected", !cyc.is_acyclic(), "", &mut failures);

    let mut mem = ProceduralMemory::new(Schema::new());
    // Under the coarse schema (no clean field) a cleaning realization
    // is invisible: its endpoints coincide, so it is not stored.
    mem.add_realization(Realization::new(
        [V_TRUE, V_TRUE, V_FALSE, V_FALSE, 0, 0],
        [V_TRUE, V_TRUE, V_FALSE, V_TRUE, 0, 0],
        vec![metadecomp::Op::Clean],
    ));
    check(
        "E1 coarse schema hides cleaning",
        mem.n_methods() == 0,
        &format!("methods={}", mem.n_methods()),
        &mut failures,
    );
    mem.schema.expand(3);
    mem.add_realization(Realization::new(
        [V_TRUE, V_TRUE, V_FALSE, V_FALSE, 0, 0],
        [V_TRUE, V_TRUE, V_FALSE, V_TRUE, 0, 0],
        vec![metadecomp::Op::Clean],
    ));
    check(
        "E1 memory stores method",
        mem.n_methods() == 1,
        &format!("methods={}", mem.n_methods()),
        &mut failures,
    );
    mem.add_realization(Realization::new(
        [V_TRUE, V_TRUE, V_FALSE, V_FALSE, 0, 0],
        [V_TRUE, V_TRUE, V_FALSE, V_TRUE, 0, 0],
        vec![metadecomp::Op::Scrub],
    ));
    check("E1 two methods one pair", mem.n_methods() == 2, "", &mut failures);
    // Reprojection keeps methods when the schema gains a field.
    let s2 = Schema::with_fields(&[0, 1, 2, 3]);
    mem.reproject(s2);
    check(
        "E1 reprojection keeps methods",
        mem.n_methods() == 2,
        "",
        &mut failures,
    );
    mem.add_realization(Realization::new(
        [V_TRUE, V_TRUE, V_FALSE, V_TRUE, 0, 0],
        [V_TRUE, V_TRUE, V_TRUE, V_TRUE, 0, 0],
        vec![metadecomp::Op::Place],
    ));
    let paths = mem.reachable_paths(
        &[V_TRUE, V_TRUE, V_FALSE, V_FALSE],
        &[(2, V_TRUE)],
        &HashSet::new(),
        3,
    );
    check(
        "E1 recall finds path",
        !paths.is_empty(),
        &format!("paths={}", paths.len()),
        &mut failures,
    );

    // E2-E4: main experiment.
    let results = run_experiment(N, metadecomp::N_TRAIN_ROUNDS, seed);
    let m = &results.methods;
    let mut names: Vec<&String> = m.keys().collect();
    names.sort();
    for name in names {
        let v = &m[name.as_str()];
        println!(
            "  {}: success={:.3} tokens={:.0} steps={:.2}",
            name, v.success_rate, v.mean_tokens, v.mean_steps
        );
    }
    println!(
        "  memory: schema={:?} expansions={:?} methods={} states={} fixed={:?} noreproj_methods={}",
        results.memory.schema_fields,
        results.memory.expansions,
        results.memory.n_methods,
        results.memory.n_states,
        results.memory.fixed_schema_fields,
        results.memory.noreproj_methods
    );
    let full = &m["metadecomp"];
    check(
        "E2 full beats react",
        full.success_rate >= m["react"].success_rate + 0.03,
        &format!(
            "{:.3} vs {:.3}",
            full.success_rate, m["react"].success_rate
        ),
        &mut failures,
    );
    check(
        "E2 full beats cached plan",
        full.success_rate >= m["cached_plan"].success_rate + 0.03,
        &format!(
            "{:.3} vs {:.3}",
            full.success_rate, m["cached_plan"].success_rate
        ),
        &mut failures,
    );
    check(
        "E2 full cheaper than react",
        full.mean_tokens <= 0.85 * m["react"].mean_tokens,
        &format!("{:.0} vs {:.0}", full.mean_tokens, m["react"].mean_tokens),
        &mut failures,
    );
    check(
        "E3 fixed schema worse",
        m["fixed_schema"].success_rate <= full.success_rate - 0.01,
        &format!(
            "{:.3} vs {:.3}",
            m["fixed_schema"].success_rate, full.success_rate
        ),
        &mut failures,
    );
    check(
        "E3 no reprojection worse",
        m["no_reprojection"].success_rate <= full.success_rate - 0.01,
        &format!(
            "{:.3} vs {:.3}",
            m["no_reprojection"].success_rate, full.success_rate
        ),
        &mut failures,
    );
    check(
        "E3 no links worse",
        m["no_links"].success_rate <= full.success_rate - 0.01,
        &format!(
            "{:.3} vs {:.3}",
            m["no_links"].success_rate, full.success_rate
        ),
        &mut failures,
    );
    check(
        "E3 no refinement worse",
        m["no_refinement"].success_rate <= full.success_rate - 0.01,
        &format!(
            "{:.3} vs {:.3}",
            m["no_refinement"].success_rate, full.success_rate
        ),
        &mut failures,
    );
    check(
        "E4 schema expanded",
        results.memory.schema_fields.iter().any(|f| f == "clean"),
        &format!("{:?}", results.memory.schema_fields),
        &mut failures,
    );
    check(
        "E4 memory learned methods",
        results.memory.n_methods >= 4,
        &format!("n_methods={}", results.memory.n_methods),
        &mut failures,
    );

    // E5: transfer (Table 7 analogue).
    let tr = run_transfer_experiment(150, seed);
    for (name, v) in &tr {
        println!(
            "  transfer {}: visible={:.3} hidden={:.3} delta={:+.1}pp tokens {:.0} vs {:.0}",
            name, v.visible, v.hidden, v.delta_pp, v.visible_tokens, v.hidden_tokens
        );
    }
    check(
        "E5 high coverage helps",
        tr["high"].delta_pp > 0.0,
        &format!("{:+.1}pp", tr["high"].delta_pp),
        &mut failures,
    );
    check(
        "E5 partial coverage does not help",
        tr["partial"].delta_pp <= 0.0,
        &format!("{:+.1}pp", tr["partial"].delta_pp),
        &mut failures,
    );
    check(
        "E5 partial coverage costs tokens",
        tr["partial"].visible_tokens > tr["partial"].hidden_tokens,
        &format!(
            "{:.0} vs {:.0}",
            tr["partial"].visible_tokens, tr["partial"].hidden_tokens
        ),
        &mut failures,
    );
    check(
        "E5 low coverage neutral",
        tr["low"].delta_pp.abs() < 5.0,
        &format!("{:+.1}pp", tr["low"].delta_pp),
        &mut failures,
    );

    // E6: determinism.
    let r2 = run_experiment(N, metadecomp::N_TRAIN_ROUNDS, seed);
    check(
        "E6 determinism",
        r2.methods == results.methods && r2.memory == results.memory,
        "",
        &mut failures,
    );

    // Write results.json (methods + memory + transfer).
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "results.json".to_string());
    let mut methods_json = String::from("{\n");
    let mut mkeys: Vec<&String> = m.keys().collect();
    mkeys.sort();
    for (i, name) in mkeys.iter().enumerate() {
        let v = &m[name.as_str()];
        methods_json.push_str(&format!(
            "    \"{}\": {{\"success_rate\": {:.6}, \"mean_tokens\": {:.1}, \"mean_steps\": {:.3}, \"n\": {}}}{}\n",
            name,
            v.success_rate,
            v.mean_tokens,
            v.mean_steps,
            v.n,
            if i + 1 < mkeys.len() { "," } else { "" }
        ));
    }
    methods_json.push_str("  }");
    let mut tr_json = String::from("{\n");
    let mut tkeys: Vec<&String> = tr.keys().collect();
    tkeys.sort();
    for (i, name) in tkeys.iter().enumerate() {
        let v = &tr[name.as_str()];
        tr_json.push_str(&format!(
            "    \"{}\": {{\"visible\": {:.6}, \"hidden\": {:.6}, \"delta_pp\": {:.3}, \"visible_tokens\": {:.1}, \"hidden_tokens\": {:.1}}}{}\n",
            name,
            v.visible,
            v.hidden,
            v.delta_pp,
            v.visible_tokens,
            v.hidden_tokens,
            if i + 1 < tkeys.len() { "," } else { "" }
        ));
    }
    tr_json.push_str("  }");
    let mem = &results.memory;
    let json = format!(
        "{{\n  \"paper\": \"arXiv:2611.33822\",\n  \"seed\": {},\n  \"n_tasks\": {},\n  \"methods\": {},\n  \"memory\": {{\"schema_fields\": {:?}, \"expansions\": {:?}, \"n_methods\": {}, \"n_states\": {}, \"fixed_schema_fields\": {:?}, \"noreproj_methods\": {}}},\n  \"transfer\": {}\n}}\n",
        seed,
        N,
        methods_json,
        mem.schema_fields,
        mem.expansions,
        mem.n_methods,
        mem.n_states,
        mem.fixed_schema_fields,
        mem.noreproj_methods,
        tr_json
    );
    let mut f = std::fs::File::create(&out_path).expect("create results.json");
    f.write_all(json.as_bytes()).expect("write results.json");
    println!("wrote {}", out_path);

    println!();
    if failures.is_empty() {
        println!("ALL CHECKS PASSED");
    } else {
        println!("FAILED: {} checks: {:?}", failures.len(), failures);
        std::process::exit(1);
    }
}
