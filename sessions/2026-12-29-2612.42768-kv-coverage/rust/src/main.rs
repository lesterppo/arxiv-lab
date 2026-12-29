use kv_coverage::{parity_digest, run_soak};

fn main() {
    let soak_seed: u64 = 0x5A17_2612_4276_8001;
    let soak_cases: usize = 25_000;
    let report = run_soak(soak_cases, soak_seed);
    let digest = parity_digest(2_000, 261_242_768);

    println!(
        "{{\n  \"paper\": \"2612.42768\",\n  \"soak_seed\": \"0x{soak_seed:016x}\",\n  \"soak_cases\": {},\n  \"budget_failures\": {},\n  \"static_starve_failures\": {},\n  \"rotate_bound_failures\": {},\n  \"gini_order_failures\": {},\n  \"parity_cases\": 2000,\n  \"parity_digest\": \"{digest}\"\n}}",
        report.n_cases,
        report.budget_failures,
        report.static_starve_failures,
        report.rotate_bound_failures,
        report.gini_order_failures,
    );
}
