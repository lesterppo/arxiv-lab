use defeasible_responsibility::{
    compute_parity_digest, gen_parity_game, Rat, Record1, SplitMix64, TwoStepGame, Verdict,
};
use std::env;

fn run_verify(soak_cases: usize) {
    // Independent seed (different from Python's 20261223)
    let mut rng = SplitMix64::new(0xdead_beef_2026_1223);
    let mut violations = 0usize;

    // 1. Horizon-1 adjudication soak: Prop 4, Prop 8, Prop 11
    let h1_cases = soak_cases / 2;
    for _ in 0..h1_cases {
        let (game, recs, agent, th_hi, ep_hi, duty) = gen_parity_game(&mut rng);
        let th_lo = Rat::new(1, 20).min(th_hi);
        let ep_lo = Rat::ZERO;
        let v_hi = game.adjudicate(agent, &recs, th_hi, ep_hi, duty);
        let v_lo = game.adjudicate(agent, &recs, th_lo, ep_lo, duty);
        // Prop 8: lowering thresholds preserves responsibility and never lowers degree
        if v_hi.verdict == Verdict::Responsible
            && (v_lo.verdict != Verdict::Responsible || v_lo.degree < v_hi.degree)
        {
            violations += 1;
        }
        // Prop 8: exact critical values when not adverse
        if !v_hi.adverse && v_hi.num_scenarios == 1 && v_hi.cr_bar > Rat::ZERO {
            if let (Some(ts), Some(es)) = (v_hi.theta_star, v_hi.epsilon_star) {
                let expected = th_hi <= ts && ep_hi < es;
                if (v_hi.verdict == Verdict::Responsible) != expected {
                    violations += 1;
                }
            }
        }
        // Prop 11: under retention duty, withholding certified complete record never weakens DCR
        let with_rec = vec![Record1 {
            agent,
            complete: true,
            certified: true,
            content_mask: 1,
        }];
        let v_with = game.adjudicate(agent, &with_rec, th_hi, ep_hi, true);
        let v_without = game.adjudicate(agent, &[], th_hi, ep_hi, true);
        if v_with.verdict == Verdict::Responsible
            && (v_without.verdict != Verdict::Responsible || v_without.degree < v_with.degree)
        {
            violations += 1;
        }
    }

    // 2. Horizon-2 Prop 5 exact decomposition soak
    let h2_cases = soak_cases - h1_cases;
    for _ in 0..h2_cases {
        let p0 = Rat::new((1 + rng.next_range(9)) as i128, 10);
        let p1 = Rat::new((1 + rng.next_range(9)) as i128, 10);
        let pb = [
            [
                Rat::new(rng.next_range(11) as i128, 10),
                Rat::new(rng.next_range(11) as i128, 10),
            ],
            [
                Rat::new(rng.next_range(11) as i128, 10),
                Rat::new(rng.next_range(11) as i128, 10),
            ],
        ];
        let g = TwoStepGame {
            p_mid0: [p0, p1],
            p_bad: pb,
            robot_blind: rng.next_range(2) == 1,
        };
        let a0 = rng.next_range(2) as usize;
        let m = rng.next_range(2) as usize;
        let a1 = rng.next_range(2) as usize;
        let (lhs, sum_cr, sum_chi, exp_chi0) = g.check_prop5(a0, m, a1);
        if lhs != sum_cr + sum_chi || exp_chi0 > Rat::ZERO {
            violations += 1;
        }
    }

    println!(
        "verify soak_cases={} h1={} h2={} violations={}",
        soak_cases, h1_cases, h2_cases, violations
    );
    if violations != 0 {
        std::process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("verify");
    match cmd {
        "verify" => {
            let n = args
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(25_000);
            run_verify(n);
        }
        "parity" => {
            let n = args
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2_500);
            let digest = compute_parity_digest(0x1234_5678_9abc_def0, n);
            println!("parity cases={} digest={:016x}", n, digest);
        }
        _ => {
            eprintln!("Usage: defeasible-responsibility [verify [N] | parity [N]]");
            std::process::exit(2);
        }
    }
}
