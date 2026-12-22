use std::env;
use std::io::{self, BufRead, Write};

use recovery_eval::{
    additive_value, check_prop1, dual_score_episodes, first_change_price, implied_ratio_price,
    match_additive_to_ratio, matched_and_extra, paper_table_panels, recommend_additive,
    recommend_ratio, reordering_bound, score_exact_match, score_precision, upper_left_hull,
    OwnedMethodStats, SplitMix64, DEFAULT_WINDOW_HI, DEFAULT_WINDOW_LO, DEFAULT_WINDOW_STEPS,
};

fn run_verify(seed: u64) {
    // 1. Dual-score suite
    let rates = [0.0f64, 0.10, 0.25, 0.50];
    let inv_targets = [0usize, 11, 34, 55];
    let mut zero_res_all = true;
    for (r, inv_n) in rates.iter().zip(inv_targets.iter()) {
        let mut eps = Vec::with_capacity(80);
        for i in 0..80 {
            let gold = vec![1u32, 2, 3];
            let c0 = if i < 76 { vec![1, 2, 3] } else { vec![1, 2] };
            let delta = if i < *inv_n {
                vec![1]
            } else if i >= 76 && *r > 0.0 {
                vec![4]
            } else {
                vec![]
            };
            eps.push((c0, delta, gold));
        }
        let ds = dual_score_episodes(&eps);
        if ds.residual != 0 {
            zero_res_all = false;
        }
    }

    // 2. All 16 paper panels
    let panels = paper_table_panels();
    let mut indep_ok = 0usize;
    let mut finite_ok = 0usize;
    let mut prop2_viol = 0usize;
    let mut matched_ok = 0usize;
    let mut matched_total = 0usize;
    let mut add_chg = 0usize;
    let mut rat_chg = 0usize;
    let mut imp_maxes = Vec::new();

    for (_pid, methods, exp) in &panels {
        let rb = reordering_bound(methods);
        let fc = first_change_price(methods);
        match (rb.lambda_star, *exp) {
            (None, None) => {
                if fc.is_none() {
                    indep_ok += 1;
                }
            }
            (Some(got), Some(e)) => {
                let rel = ((got - e).abs()) / e.max(1e-12);
                if rel <= 0.01 || (got - e).abs() <= 0.002 {
                    finite_ok += 1;
                }
                if fc.is_none() || fc.unwrap() > got + 1e-9 {
                    prop2_viol += 1;
                }
            }
            _ => prop2_viol += 1,
        }

        let c_max = methods.iter().map(|m| m.tokens).fold(0.0f64, f64::max);
        let mut add_set = Vec::new();
        let mut rat_set = Vec::new();
        let mut p_max = 0.0f64;
        for i in 0..DEFAULT_WINDOW_STEPS {
            let w = DEFAULT_WINDOW_LO
                + (DEFAULT_WINDOW_HI - DEFAULT_WINDOW_LO) * (i as f64)
                    / ((DEFAULT_WINDOW_STEPS - 1) as f64);
            let wa = recommend_additive(methods, w);
            let wr = recommend_ratio(methods, w, c_max);
            if !add_set.contains(&wa) {
                add_set.push(wa.clone());
            }
            if !rat_set.contains(&wr) {
                rat_set.push(wr.clone());
            }
            let wm = methods.iter().find(|m| m.name == wa).unwrap();
            if let Some(r_star) = match_additive_to_ratio(wm.accuracy, wm.tokens, w, c_max) {
                matched_total += 1;
                if recommend_ratio(methods, r_star, c_max) == wa {
                    matched_ok += 1;
                }
            }
            let rm = methods.iter().find(|m| m.name == wr).unwrap();
            let p = implied_ratio_price(rm.accuracy, rm.tokens, w, c_max);
            if p > p_max {
                p_max = p;
            }
        }
        if add_set.len() >= 2 {
            add_chg += 1;
        }
        if rat_set.len() >= 2 {
            rat_chg += 1;
        }
        imp_maxes.push(p_max);
    }
    imp_maxes.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_imp_max = 0.5 * (imp_maxes[7] + imp_maxes[8]);

    // 3. Independent-seed randomized sweep: 12,000 cases (6,000 Prop 1 + 6,000 Prop 2)
    let mut rng = SplitMix64::new(seed);
    let mut p1_viol = 0usize;
    let mut p2_viol = 0usize;
    let mut hull_viol = 0usize;
    let mut match_viol = 0usize;

    for _ in 0..6000 {
        let g_len = 1 + rng.next_range_usize(8);
        let gold: Vec<u32> = (0..g_len).map(|_| rng.next_range_usize(6) as u32).collect();
        let c0: Vec<u32> = if rng.next_range_usize(4) == 0 {
            gold.clone()
        } else {
            let l = rng.next_range_usize(9);
            (0..l).map(|_| rng.next_range_usize(6) as u32).collect()
        };
        let d_len = 1 + rng.next_range_usize(5);
        let delta: Vec<u32> = (0..d_len).map(|_| rng.next_range_usize(6) as u32).collect();
        let res = check_prop1(&c0, &delta, &gold);
        if !res.exact_identity || !res.monotone_ok || (res.c0_equals_gold && !res.inverted_exact) {
            p1_viol += 1;
        }
    }

    for _ in 0..6000 {
        let k = 2 + rng.next_range_usize(11);
        let methods: Vec<OwnedMethodStats> = (0..k)
            .map(|i| OwnedMethodStats {
                name: format!("m{i}"),
                accuracy: rng.next_f64(),
                tokens: 100.0 + rng.next_f64() * 100_000.0,
            })
            .collect();
        let rb = reordering_bound(&methods);
        let fc = first_change_price(&methods);
        match rb.lambda_star {
            None => {
                if fc.is_some() {
                    p2_viol += 1;
                }
            }
            Some(ls) => {
                if fc.is_none() || fc.unwrap() > ls + 1e-9 {
                    p2_viol += 1;
                }
                let ka = methods.iter().find(|m| m.name == rb.k_acc).unwrap();
                let kc = methods.iter().find(|m| m.name == rb.k_cheap).unwrap();
                if (additive_value(ka.accuracy, ka.tokens, ls)
                    - additive_value(kc.accuracy, kc.tokens, ls))
                .abs()
                    > 1e-9
                {
                    p2_viol += 1;
                }
            }
        }
        let hull = upper_left_hull(&methods);
        for v in &hull {
            let lam_mid = match v.lam_hi {
                Some(hi) => 0.5 * (v.lam_lo + hi),
                None => v.lam_lo + 1.0,
            };
            if recommend_additive(&methods, lam_mid) != v.name {
                hull_viol += 1;
            }
        }
        let lam = 0.01 + rng.next_f64() * 2.0;
        let wa = recommend_additive(&methods, lam);
        let wm = methods.iter().find(|m| m.name == wa).unwrap();
        let c_max = methods.iter().map(|m| m.tokens).fold(0.0f64, f64::max);
        if let Some(r_star) = match_additive_to_ratio(wm.accuracy, wm.tokens, lam, c_max) {
            let p_check = implied_ratio_price(wm.accuracy, wm.tokens, r_star, c_max);
            let wr = recommend_ratio(&methods, r_star, c_max);
            if (p_check - lam).abs() > 1e-8 || wr != wa {
                match_viol += 1;
            }
        }
    }

    println!(
        "{{\"seed\":{},\"dual_zero_residual\":{},\"indep_ok\":{},\"finite_ok\":{},\"prop2_viol\":{},\"matched_ok\":{},\"matched_total\":{},\"add_chg\":{},\"rat_chg\":{},\"med_imp_max\":{:.6},\"sweep_p1_viol\":{},\"sweep_p2_viol\":{},\"sweep_hull_viol\":{},\"sweep_match_viol\":{}}}",
        seed,
        zero_res_all,
        indep_ok,
        finite_ok,
        prop2_viol,
        matched_ok,
        matched_total,
        add_chg,
        rat_chg,
        med_imp_max,
        p1_viol,
        p2_viol,
        hull_viol,
        match_viol
    );

    if !zero_res_all
        || indep_ok != 3
        || finite_ok != 13
        || prop2_viol != 0
        || matched_ok != matched_total
        || p1_viol != 0
        || p2_viol != 0
        || hull_viol != 0
        || match_viol != 0
    {
        std::process::exit(1);
    }
}

fn parse_u32_list(s: &str) -> Vec<u32> {
    if s.is_empty() {
        return vec![];
    }
    s.split(',').map(|x| x.parse::<u32>().unwrap()).collect()
}

fn run_parity_stdin() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.is_empty() {
            continue;
        }
        if parts[0] == "P1" {
            let c0 = parse_u32_list(parts[1]);
            let delta = parse_u32_list(parts[2]);
            let gold = parse_u32_list(parts[3]);
            let mut emitted = c0.clone();
            emitted.extend_from_slice(&delta);
            let (m, u) = matched_and_extra(&emitted, &gold);
            let ex = score_exact_match(&emitted, &gold);
            let pr = score_precision(&emitted, &gold);
            let res = check_prop1(&c0, &delta, &gold);
            writeln!(
                out,
                "P1\t{m}\t{u}\t{ex}\t{pr:.12}\t{}\t{}\t{}",
                res.hypothesis_holds as u8,
                res.exact_identity as u8,
                res.inverted_exact as u8
            )
            .unwrap();
        } else if parts[0] == "P2" {
            let lam: f64 = parts[1].parse().unwrap();
            let k: usize = parts[2].parse().unwrap();
            let mut methods = Vec::with_capacity(k);
            for i in 0..k {
                let name = parts[3 + i * 3].to_string();
                let acc: f64 = parts[3 + i * 3 + 1].parse().unwrap();
                let tok: f64 = parts[3 + i * 3 + 2].parse().unwrap();
                methods.push(OwnedMethodStats {
                    name,
                    accuracy: acc,
                    tokens: tok,
                });
            }
            let rb = reordering_bound(&methods);
            let fc = first_change_price(&methods);
            let hull = upper_left_hull(&methods);
            let hull_names: Vec<&str> = hull.iter().map(|v| v.name.as_str()).collect();
            let wa = recommend_additive(&methods, lam);
            let c_max = methods.iter().map(|m| m.tokens).fold(0.0f64, f64::max);
            let wm = methods.iter().find(|m| m.name == wa).unwrap();
            let r_star = match_additive_to_ratio(wm.accuracy, wm.tokens, lam, c_max);
            let wr_match = r_star
                .map(|r| recommend_ratio(&methods, r, c_max))
                .unwrap_or_else(|| "NONE".to_string());
            let ls_str = rb
                .lambda_star
                .map(|v| format!("{v:.10}"))
                .unwrap_or_else(|| "NONE".to_string());
            let fc_str = fc
                .map(|v| format!("{v:.10}"))
                .unwrap_or_else(|| "NONE".to_string());
            writeln!(
                out,
                "P2\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                rb.k_acc,
                rb.k_cheap,
                ls_str,
                fc_str,
                hull_names.join(","),
                wa,
                wr_match
            )
            .unwrap();
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 2 && args[1] == "parity" {
        run_parity_stdin();
    } else {
        let seed: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(998_244_353);
        run_verify(seed);
    }
}
