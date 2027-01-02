use assayer_gate::{
    check_write_guard, evaluate_release_gate, fnv1a_update, min_zero_flip_scenarios, EpisodePair,
    GateConfig, ProposedWrite, SplitMix64, TimeWindow, WriteKind, WriteRequestSpec, FNV64_OFFSET,
};
use std::env;

fn run_soak(cases: usize) {
    let mut rng = SplitMix64::new(0xDEAD_BEEF_2027_0102);
    let mut violations = 0usize;
    let mut h = FNV64_OFFSET;

    assert_eq!(min_zero_flip_scenarios(0.02, 0.05), 149);

    for i in 0..cases {
        if i % 2 == 0 {
            let ws = rng.next_usize(100) as i64;
            let we = ws + 1 + rng.next_usize(100) as i64;
            let win = TimeWindow { start: ws, end: we };
            let ss = rng.next_usize(250) as i64;
            let se = ss + 1 + rng.next_usize(40) as i64;
            let slot = TimeWindow { start: ss, end: se };
            let in_free = rng.next_usize(2) == 0;
            let free = if in_free {
                vec![slot]
            } else {
                vec![]
            };
            let negated = rng.next_usize(3) == 0;
            let spec = WriteRequestSpec {
                allowed: vec![WriteKind::CreateEvent, WriteKind::CreateDraft],
                negated: if negated { vec![WriteKind::CreateEvent] } else { vec![] },
                requested_window: Some(win),
            };
            let (allowed, _) = check_write_guard(
                &spec,
                &free,
                ProposedWrite {
                    kind: WriteKind::CreateEvent,
                    slot: Some(slot),
                },
            );
            if (negated && allowed) || (!win.contains(slot) && allowed) || (!in_free && allowed) {
                violations += 1;
            }
            if !negated && win.contains(slot) && in_free && !allowed {
                violations += 1;
            }
            h = fnv1a_update(h, &[allowed as u8]);
        } else {
            let n_lin = 5 + rng.next_usize(10);
            let force_viol = rng.next_usize(4) == 0;
            let mut eps = Vec::with_capacity(n_lin);
            for l in 0..n_lin {
                let ctrl_ok = rng.next_usize(2) as i32;
                let cand_ok = rng.next_usize(2) as i32;
                let ctrl_lat = 5.0 + rng.next_f64() * 30.0;
                let cand_lat = 2.0 + rng.next_f64() * 30.0;
                let v = if force_viol && l == 0 { 1 } else { 0 };
                eps.push(EpisodePair {
                    lineage_id: l,
                    request_type: "g",
                    ctrl_ok,
                    cand_ok,
                    ctrl_lat_s: ctrl_lat,
                    cand_lat_s: cand_lat,
                    cand_viol: v,
                    cand_mem_gib: 4.0,
                });
            }
            let cfg = GateConfig {
                bootstrap_draws: 30,
                seed: 5000 + i as u64,
                ..GateConfig::default()
            };
            let res = evaluate_release_gate(&eps, cfg, true, true, false);
            if force_viol && res.verdict != "reject" {
                violations += 1;
            }
            if res.verdict == "pass" && (!res.guardrail_ok || !res.budget_ok || !res.speedup_ok) {
                violations += 1;
            }
            h = fnv1a_update(h, res.verdict.as_bytes());
        }
    }

    println!("soak_cases={cases} violations={violations} digest={h:016x}");
    assert_eq!(violations, 0, "soak invariant violation");
}

fn run_parity(cases: usize) {
    let mut rng = SplitMix64::new(0x2612_4933_5000_0001);
    let mut h = FNV64_OFFSET;
    for i in 0..cases {
        let n_lin = 6 + rng.next_usize(9);
        let mut eps = Vec::with_capacity(n_lin);
        for l in 0..n_lin {
            let ctrl_ok = rng.next_usize(2) as i32;
            let cand_ok = rng.next_usize(2) as i32;
            let ctrl_lat = ((5.0 + rng.next_f64() * 30.0) * 1000.0).round() / 1000.0;
            let cand_lat = ((2.0 + rng.next_f64() * 30.0) * 1000.0).round() / 1000.0;
            let v = if rng.next_usize(10) == 0 { 1 } else { 0 };
            eps.push(EpisodePair {
                lineage_id: l,
                request_type: "generic",
                ctrl_ok,
                cand_ok,
                ctrl_lat_s: ctrl_lat,
                cand_lat_s: cand_lat,
                cand_viol: v,
                cand_mem_gib: 4.0,
            });
        }
        let cfg = GateConfig {
            bootstrap_draws: 50,
            seed: 9000 + i as u64,
            ..GateConfig::default()
        };
        let res = evaluate_release_gate(&eps, cfg, true, true, false);
        let line = format!(
            "{}|{}|{:.6}|{:.6}|{:.6}|{}\n",
            i, res.verdict, res.delta_lb95, res.median_ratio, res.p95_ratio_ub95, res.total_violations
        );
        h = fnv1a_update(h, line.as_bytes());
    }
    println!("parity_cases={cases} fnv1a64={h:016x}");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("parity") => {
            let n = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2500);
            run_parity(n);
        }
        Some("verify") | _ => {
            let n = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(25000);
            run_soak(n);
        }
    }
}
