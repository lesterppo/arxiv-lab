use audit_starvation::{compute_parity_digest, solve_robust_lp, tv_distance, SplitMix64};

const PARITY_SEED: u64 = 0x9A8B_7C6D_4127_6001;
const PARITY_CASES: usize = 2048;
const SOAK_SEED: u64 = 0x5EED_4127_6C25_0001;
const SOAK_CASES: usize = 25_000;

fn main() {
    let parity_digest = compute_parity_digest(PARITY_CASES, PARITY_SEED);

    let mut rng = SplitMix64::new(SOAK_SEED);
    let mut budget_ok = 0usize;
    let mut bounds_ok = 0usize;
    let mut lower_bound_ok = 0usize;
    let mut vertex_ok = 0usize;
    let mut tv_ok = 0usize;
    let mut tv_total = 0usize;

    for idx in 0..SOAK_CASES {
        let t_count = (2 + (rng.next_u64() % 4)) as usize; // 2..=5
        let k_count = (4 + (rng.next_u64() % 12)) as usize; // 4..=15
        let mut f_types = Vec::with_capacity(t_count);
        for _ in 0..t_count {
            let mut raw = Vec::with_capacity(k_count);
            for _ in 0..k_count {
                raw.push(rng.next_f64() + 0.01);
            }
            let s: f64 = raw.iter().sum();
            for v in &mut raw {
                *v /= s;
            }
            f_types.push(raw);
        }
        let mut masses = Vec::with_capacity(k_count);
        for _ in 0..k_count {
            masses.push(rng.next_f64() + 0.05);
        }
        let sm: f64 = masses.iter().sum();
        for v in &mut masses {
            *v /= sm;
        }
        let weights = vec![1.0 / (t_count as f64); t_count];
        let budget = 0.05 + 0.80 * rng.next_f64();

        let sol = solve_robust_lp(&f_types, &weights, &masses, budget, 1.0, 0.0);
        if sol.audit_rate <= budget + 1e-8 {
            budget_ok += 1;
        }
        if sol.pi.iter().all(|&p| (-1e-9..=1.0 + 1e-9).contains(&p)) {
            bounds_ok += 1;
        }
        if sol.z_opt >= budget - 1e-8 {
            lower_bound_ok += 1;
        }
        if sol.fractional_strata <= t_count {
            vertex_ok += 1;
        }

        if idx % 50 == 0 {
            let sol_k = solve_robust_lp(&f_types, &weights, &masses, budget, 1.0, 0.05);
            let base = &f_types[0];
            let mut pert: Vec<f64> = base
                .iter()
                .map(|&v| (v + (rng.next_f64() * 0.02 - 0.01)).max(0.0))
                .collect();
            let sp: f64 = pert.iter().sum();
            for v in &mut pert {
                *v /= sp;
            }
            let tv = tv_distance(base, &pert);
            let r_base: f64 = base.iter().zip(sol_k.pi.iter()).map(|(a, b)| a * b).sum();
            let r_pert: f64 = pert.iter().zip(sol_k.pi.iter()).map(|(a, b)| a * b).sum();
            tv_total += 1;
            if r_pert + 1e-10 >= r_base - tv * sol_k.spread {
                tv_ok += 1;
            }
        }
    }

    let all_passed = budget_ok == SOAK_CASES
        && bounds_ok == SOAK_CASES
        && lower_bound_ok == SOAK_CASES
        && vertex_ok == SOAK_CASES
        && tv_ok == tv_total;

    println!(
        "{{\n  \"paper\": \"2612.41276\",\n  \"parity_cases\": {},\n  \"parity_digest\": \"{}\",\n  \"parity_seed\": \"{:016x}\",\n  \"soak_cases\": {},\n  \"soak_seed\": \"{:016x}\",\n  \"budget_ok\": {},\n  \"bounds_ok\": {},\n  \"lower_bound_ok\": {},\n  \"vertex_ok\": {},\n  \"tv_ok\": {},\n  \"tv_total\": {},\n  \"all_passed\": {}\n}}",
        PARITY_CASES,
        parity_digest,
        PARITY_SEED,
        SOAK_CASES,
        SOAK_SEED,
        budget_ok,
        bounds_ok,
        lower_bound_ok,
        vertex_ok,
        tv_ok,
        tv_total,
        all_passed
    );
}
