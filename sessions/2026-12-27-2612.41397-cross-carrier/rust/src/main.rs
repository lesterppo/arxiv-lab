use cross_carrier::{paper_table_invariants_ok, parity_digest, soak_verify};

fn main() {
    let soak_seed: u64 = 974_139_726;
    let soak_cases: usize = 25_000;
    let parity_seed: u64 = 20_261_227;
    let parity_count: usize = 2_000;

    let (cases, violations, valid_schema, passed_fact) = soak_verify(soak_seed, soak_cases);
    let digest = parity_digest(parity_seed, parity_count);
    let tables_ok = paper_table_invariants_ok();

    println!(
        "{{\"soak_seed\":{},\"soak_cases\":{},\"soak_violations\":{},\"valid_schema\":{},\"passed_factorial\":{},\"parity_seed\":{},\"parity_count\":{},\"parity_digest_fnv1a64\":\"{:016x}\",\"paper_tables_ok\":{}}}",
        soak_seed, cases, violations, valid_schema, passed_fact, parity_seed, parity_count, digest, tables_ok
    );
    if violations != 0 || !tables_ok {
        std::process::exit(1);
    }
}
