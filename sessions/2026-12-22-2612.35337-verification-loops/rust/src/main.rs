use std::io::{self, BufRead, Write};
use verification_loops::{
    accept_stop_accuracy, accept_stop_limit, chain_importance, chain_plain_accuracies,
    check_dag_conditional_non_harm, eval_chain, eval_dag_exact, fixed_round_accuracy,
    greedy_allocate_rounds, make_loop_from_target, pooled_prediction_audit, ChainNode, DagNode,
    LoopParams, SplitMix64,
};

const TOL: f64 = 1e-12;

fn run_parity() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let toks: Vec<&str> = line.split('\t').collect();
        match toks[0] {
            "FR" => {
                // FR x0 p q a b k
                let x0: f64 = toks[1].parse().unwrap();
                let lp = LoopParams::new(
                    toks[2].parse().unwrap(),
                    toks[3].parse().unwrap(),
                    toks[4].parse().unwrap(),
                    toks[5].parse().unwrap(),
                );
                let k: usize = toks[6].parse().unwrap();
                let val = fixed_round_accuracy(x0, lp, k);
                writeln!(out, "{:.17}", val).unwrap();
            }
            "AS" => {
                // AS x0 p q a b k
                let x0: f64 = toks[1].parse().unwrap();
                let lp = LoopParams::new(
                    toks[2].parse().unwrap(),
                    toks[3].parse().unwrap(),
                    toks[4].parse().unwrap(),
                    toks[5].parse().unwrap(),
                );
                let k: usize = toks[6].parse().unwrap();
                let acc = accept_stop_accuracy(x0, lp, k);
                let lim = accept_stop_limit(x0, lp).unwrap_or(-1.0);
                writeln!(out, "{:.17}\t{:.17}", acc, lim).unwrap();
            }
            "CH" => {
                // CH x1 h0_1 h1_1 h0_2 h1_2 xs0 lam0 k0 xs1 lam1 k1 xs2 lam2 k2
                let x1: f64 = toks[1].parse().unwrap();
                let nodes = vec![
                    ChainNode::new(toks[2].parse().unwrap(), toks[3].parse().unwrap()),
                    ChainNode::new(toks[4].parse().unwrap(), toks[5].parse().unwrap()),
                ];
                let loops = vec![
                    Some((
                        make_loop_from_target(toks[6].parse().unwrap(), toks[7].parse().unwrap()),
                        toks[8].parse().unwrap(),
                    )),
                    Some((
                        make_loop_from_target(toks[9].parse().unwrap(), toks[10].parse().unwrap()),
                        toks[11].parse().unwrap(),
                    )),
                    Some((
                        make_loop_from_target(toks[12].parse().unwrap(), toks[13].parse().unwrap()),
                        toks[14].parse().unwrap(),
                    )),
                ];
                let acc = eval_chain(x1, &nodes, &loops);
                let imp0 = chain_importance(&nodes, &loops, 0);
                writeln!(out, "{:.17}\t{:.17}", acc, imp0).unwrap();
            }
            "DAG" => {
                // DAG p0 n1_0 n1_1 n2_0 n2_1 k00 k01 k10 k11 xs1 lam1 k1
                let nodes = vec![
                    DagNode::new(vec![], vec![toks[1].parse().unwrap()]),
                    DagNode::new(
                        vec![0],
                        vec![toks[2].parse().unwrap(), toks[3].parse().unwrap()],
                    ),
                    DagNode::new(
                        vec![0],
                        vec![toks[4].parse().unwrap(), toks[5].parse().unwrap()],
                    ),
                    DagNode::new(
                        vec![1, 2],
                        vec![
                            toks[6].parse().unwrap(),
                            toks[7].parse().unwrap(),
                            toks[8].parse().unwrap(),
                            toks[9].parse().unwrap(),
                        ],
                    ),
                ];
                let loops = vec![
                    None,
                    Some((
                        make_loop_from_target(toks[10].parse().unwrap(), toks[11].parse().unwrap()),
                        toks[12].parse().unwrap(),
                    )),
                    None,
                    None,
                ];
                let (acc, m) = eval_dag_exact(&nodes, &loops);
                let ok = if check_dag_conditional_non_harm(&nodes, &loops) {
                    1
                } else {
                    0
                };
                writeln!(out, "{:.17}\t{:.17}\t{}", acc, m[1], ok).unwrap();
            }
            "POOL" => {
                // POOL w0 w1 w2 z0 z1 z2 c0 c1 c2 i0 i1 i2 d0 d1 d2
                let w = [
                    toks[1].parse().unwrap(),
                    toks[2].parse().unwrap(),
                    toks[3].parse().unwrap(),
                ];
                let z = [
                    toks[4].parse().unwrap(),
                    toks[5].parse().unwrap(),
                    toks[6].parse().unwrap(),
                ];
                let c = [
                    toks[7].parse().unwrap(),
                    toks[8].parse().unwrap(),
                    toks[9].parse().unwrap(),
                ];
                let imp = [
                    toks[10].parse().unwrap(),
                    toks[11].parse().unwrap(),
                    toks[12].parse().unwrap(),
                ];
                let d = [
                    toks[13].parse().unwrap(),
                    toks[14].parse().unwrap(),
                    toks[15].parse().unwrap(),
                ];
                let res = pooled_prediction_audit(&w, &z, &c, &imp, &d);
                writeln!(
                    out,
                    "{:.17}\t{:.17}\t{:.17}",
                    res.true_gain, res.pooled_product, res.obs_pooled_pred
                )
                .unwrap();
            }
            other => panic!("unknown parity op: {}", other),
        }
    }
    out.flush().unwrap();
}

fn run_verify() {
    let mut rng = SplitMix64::new(0x5EED_2612_3533_7001);

    // Suite A: exact paper examples
    let lp_p2 = LoopParams::new(0.3, 0.1, 0.9, 0.5);
    let a1 = accept_stop_accuracy(0.9, lp_p2, 1);
    let a_inf = accept_stop_limit(0.9, lp_p2).unwrap();
    let xs = lp_p2.x_star().unwrap();
    assert!((a1 - 0.882).abs() <= TOL);
    assert!((a_inf - 18.0 / 19.0).abs() <= TOL);
    assert!((xs - 27.0 / 32.0).abs() <= TOL);

    let ex1_nodes = [ChainNode::new(0.8, 0.6)];
    let ex1_plain = eval_chain(0.7, &ex1_nodes, &[None, None]);
    let ex1_looped = eval_chain(
        0.7,
        &ex1_nodes,
        &[Some((make_loop_from_target(0.95, 0.7), 3)), None],
    );
    assert!((ex1_plain - 0.66).abs() <= TOL);
    assert!((ex1_looped - 0.62715).abs() <= TOL);

    let ex3_nodes = [
        DagNode::new(vec![], vec![0.3]),
        DagNode::new(vec![0], vec![0.0, 0.7]),
        DagNode::new(vec![0], vec![0.0, 0.9]),
        DagNode::new(vec![1, 2], vec![0.0, 0.0, 0.0, 0.9]),
    ];
    let ex3_loops = [None, Some((make_loop_from_target(0.3, 0.5), 1)), None, None];
    let (ex3_plain, ex3_m) = eval_dag_exact(&ex3_nodes, &[None, None, None, None]);
    let (ex3_looped, _) = eval_dag_exact(&ex3_nodes, &ex3_loops);
    assert!((ex3_m[1] - 0.21).abs() <= TOL);
    assert!(!check_dag_conditional_non_harm(&ex3_nodes, &ex3_loops));
    assert!((ex3_plain - 0.1701).abs() <= TOL);
    assert!((ex3_looped - 0.1215).abs() <= TOL);

    // Suite C: 10,000 random chains
    let mut thm2c_tested = 0usize;
    let mut thm2c_viol = 0usize;
    let mut thm2d_tested = 0usize;
    let mut thm2d_viol = 0usize;
    let mut non_add_checks = 0usize;
    let mut non_add_hits = 0usize;
    for idx in 0..10_000usize {
        let length = rng.rand_usize(2, 7);
        let x1 = rng.uniform_range(0.05, 0.95);
        if idx < 8_000 {
            let mut nodes = Vec::with_capacity(length - 1);
            for _ in 0..(length - 1) {
                let h0 = rng.uniform_range(0.0, 0.7);
                let h1 = rng.uniform_range(h0, 1.0);
                nodes.push(ChainNode::new(h0, h1));
            }
            let plain = chain_plain_accuracies(x1, &nodes);
            let base = plain[length - 1];
            let mut loops = vec![None; length];
            let mut assigned = 0usize;
            for v in 0..length {
                if rng.uniform() < 0.5 {
                    let x_s = rng.uniform_range(plain[v], 1.0);
                    let lam = rng.uniform_range(0.0, 0.95);
                    let k = rng.rand_usize(1, 6);
                    loops[v] = Some((make_loop_from_target(x_s, lam), k));
                    assigned += 1;
                }
            }
            if assigned == 0 {
                let v = rng.rand_usize(0, length);
                let x_s = rng.uniform_range(plain[v], 1.0);
                loops[v] = Some((make_loop_from_target(x_s, 0.5), 2));
                assigned = 1;
            }
            let looped = eval_chain(x1, &nodes, &loops);
            thm2c_tested += 1;
            if looped + TOL < base {
                thm2c_viol += 1;
            }
            if assigned >= 2 {
                non_add_checks += 1;
                let last = (0..length).rev().find(|&v| loops[v].is_some()).unwrap();
                let mut sub = loops.clone();
                sub[last] = None;
                if looped + 1e-12 < eval_chain(x1, &nodes, &sub) {
                    non_add_hits += 1;
                }
            }
        } else {
            let mut nodes = Vec::with_capacity(length - 1);
            let neg_idx = rng.rand_usize(0, length - 1);
            for j in 0..(length - 1) {
                if j == neg_idx {
                    let h1 = rng.uniform_range(0.0, 0.6);
                    let h0 = rng.uniform_range(h1 + 0.05, 1.0);
                    nodes.push(ChainNode::new(h0, h1));
                } else {
                    let h0 = rng.uniform_range(0.0, 0.6);
                    let h1 = rng.uniform_range(h0 + 0.05, 1.0);
                    nodes.push(ChainNode::new(h0, h1));
                }
            }
            let none_loops = vec![None; length];
            let base = eval_chain(x1, &nodes, &none_loops);
            let x_s = rng.uniform_range((x1 + 0.02).min(0.99), 1.0);
            let lp = make_loop_from_target(x_s, rng.uniform_range(0.1, 0.8));
            let k = rng.rand_usize(1, 5);
            if fixed_round_accuracy(x1, lp, k) > x1 + 1e-9 {
                let mut lmap = vec![None; length];
                lmap[0] = Some((lp, k));
                let looped = eval_chain(x1, &nodes, &lmap);
                thm2d_tested += 1;
                if looped >= base - TOL {
                    thm2d_viol += 1;
                }
            }
        }
    }

    // Suite D: 2,000 diamonds
    let mut thm3_tested = 0usize;
    let mut thm3_viol = 0usize;
    let mut marg_tested = 0usize;
    let mut marg_harm = 0usize;
    for idx in 0..2_000usize {
        let p0 = rng.uniform_range(0.1, 0.6);
        let n1_0 = rng.uniform_range(0.0, 0.15);
        let n1_1 = rng.uniform_range(n1_0.max(0.4), 0.98);
        let n2_0 = rng.uniform_range(0.0, 0.2);
        let n2_1 = rng.uniform_range(n2_0.max(0.4), 0.98);
        let k00 = rng.uniform_range(0.0, 0.15);
        let k01 = rng.uniform_range(k00, 0.4);
        let k10 = rng.uniform_range(k00, 0.4);
        let k11 = rng.uniform_range(k01.max(k10).max(0.5), 1.0);
        let nodes = [
            DagNode::new(vec![], vec![p0]),
            DagNode::new(vec![0], vec![n1_0, n1_1]),
            DagNode::new(vec![0], vec![n2_0, n2_1]),
            DagNode::new(vec![1, 2], vec![k00, k01, k10, k11]),
        ];
        let (a_plain, m_plain) = eval_dag_exact(&nodes, &[None, None, None, None]);
        if idx < 1_000 {
            let xs1 = rng.uniform_range(n1_1, 1.0);
            let xs2 = rng.uniform_range(n2_1, 1.0);
            let loops = [
                None,
                Some((
                    make_loop_from_target(xs1, rng.uniform_range(0.1, 0.9)),
                    rng.rand_usize(1, 5),
                )),
                Some((
                    make_loop_from_target(xs2, rng.uniform_range(0.1, 0.9)),
                    rng.rand_usize(1, 5),
                )),
                None,
            ];
            assert!(check_dag_conditional_non_harm(&nodes, &loops));
            let (a_loop, _) = eval_dag_exact(&nodes, &loops);
            thm3_tested += 1;
            if a_loop + TOL < a_plain {
                thm3_viol += 1;
            }
        } else if m_plain[1] + 0.02 < n1_1 {
            let xs1 = rng.uniform_range(m_plain[1], n1_1 - 0.01);
            let loops = [
                None,
                Some((
                    make_loop_from_target(xs1, rng.uniform_range(0.1, 0.8)),
                    rng.rand_usize(1, 5),
                )),
                None,
                None,
            ];
            let (a_loop, _) = eval_dag_exact(&nodes, &loops);
            marg_tested += 1;
            if a_loop + 1e-9 < a_plain {
                marg_harm += 1;
            }
        }
    }

    // Suite E: 500 DR-submodular chains, budget B=4
    let budget = 4usize;
    let bound = 1.0 - (1.0 - 1.0 / (budget as f64)).powi(budget as i32);
    let mut greedy_viol = 0usize;
    let mut min_ratio = 1.0f64;
    for _ in 0..500 {
        let x1 = rng.uniform_range(0.1, 0.5);
        let nodes = [
            ChainNode::new(rng.uniform_range(0.0, 0.25), rng.uniform_range(0.55, 0.9)),
            ChainNode::new(rng.uniform_range(0.0, 0.25), rng.uniform_range(0.55, 0.9)),
        ];
        let avail = [
            Some(make_loop_from_target(
                rng.uniform_range(0.95, 1.0),
                rng.uniform_range(0.25, 0.85),
            )),
            Some(make_loop_from_target(
                rng.uniform_range(0.95, 1.0),
                rng.uniform_range(0.25, 0.85),
            )),
            Some(make_loop_from_target(
                rng.uniform_range(0.95, 1.0),
                rng.uniform_range(0.25, 0.85),
            )),
        ];
        let base = eval_chain(x1, &nodes, &[None, None, None]);
        let (_, g_acc) = greedy_allocate_rounds(x1, &nodes, &avail, budget);
        let mut opt_acc = base;
        for c0 in 0..=budget {
            for c1 in 0..=(budget - c0) {
                for c2 in 0..=(budget - c0 - c1) {
                    let lmap = [
                        if c0 > 0 { Some((avail[0].unwrap(), c0)) } else { None },
                        if c1 > 0 { Some((avail[1].unwrap(), c1)) } else { None },
                        if c2 > 0 { Some((avail[2].unwrap(), c2)) } else { None },
                    ];
                    let acc = eval_chain(x1, &nodes, &lmap);
                    if acc > opt_acc {
                        opt_acc = acc;
                    }
                }
            }
        }
        let gg = g_acc - base;
        let go = opt_acc - base;
        if go > 1e-12 {
            let ratio = gg / go;
            if ratio < min_ratio {
                min_ratio = ratio;
            }
            if gg + TOL < bound * go {
                greedy_viol += 1;
            }
        }
    }

    // Suite F: 2,000 pooled mixtures
    let mut pool_viol = 0usize;
    let mut max_gap = 0.0f64;
    for _ in 0..2_000 {
        let r0 = rng.uniform_range(0.1, 1.0);
        let r1 = rng.uniform_range(0.1, 1.0);
        let r2 = rng.uniform_range(0.1, 1.0);
        let s = r0 + r1 + r2;
        let w = [r0 / s, r1 / s, r2 / s];
        let mut z = [
            rng.uniform_range(0.05, 0.95),
            rng.uniform_range(0.05, 0.95),
            rng.uniform_range(0.05, 0.95),
        ];
        z.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut c = [
            rng.uniform_range(0.02, 0.85),
            rng.uniform_range(0.02, 0.85),
            rng.uniform_range(0.02, 0.85),
        ];
        c.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut imp = [
            rng.uniform_range(0.05, 0.95),
            rng.uniform_range(0.05, 0.95),
            rng.uniform_range(0.05, 0.95),
        ];
        imp.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut d = [
            rng.uniform_range(0.0, 0.4),
            rng.uniform_range(0.0, 0.4),
            rng.uniform_range(0.0, 0.4),
        ];
        d.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let res = pooled_prediction_audit(&w, &z, &c, &imp, &d);
        if !(res.true_gain <= res.pooled_product + TOL
            && res.pooled_product <= res.obs_pooled_pred + TOL)
        {
            pool_viol += 1;
        }
        let gap = res.obs_pooled_pred - res.true_gain;
        if gap > max_gap {
            max_gap = gap;
        }
    }

    let ok = thm2c_viol == 0
        && thm2d_viol == 0
        && thm3_viol == 0
        && marg_harm > 0
        && greedy_viol == 0
        && pool_viol == 0;

    println!("{{");
    println!("  \"suite_a_passed\": true,");
    println!("  \"thm2c_tested\": {}, \"thm2c_violations\": {},", thm2c_tested, thm2c_viol);
    println!("  \"thm2d_tested\": {}, \"thm2d_violations\": {},", thm2d_tested, thm2d_viol);
    println!("  \"non_additivity_checks\": {}, \"non_additivity_hits\": {},", non_add_checks, non_add_hits);
    println!("  \"thm3_tested\": {}, \"thm3_violations\": {},", thm3_tested, thm3_viol);
    println!("  \"marginal_only_tested\": {}, \"marginal_only_harmful\": {},", marg_tested, marg_harm);
    println!("  \"greedy_cases\": 500, \"greedy_min_ratio\": {:.6}, \"greedy_violations\": {},", min_ratio, greedy_viol);
    println!("  \"pooled_cases\": 2000, \"pooled_violations\": {}, \"pooled_max_gap\": {:.6},", pool_viol, max_gap);
    println!("  \"passed\": {}", if ok { "true" } else { "false" });
    println!("}}");

    if !ok {
        std::process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 && args[1] == "--parity" {
        run_parity();
    } else {
        run_verify();
    }
}
