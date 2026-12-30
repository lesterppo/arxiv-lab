use mnembound::{run_parity_suite, run_soak_sweep};

fn main() {
    let (soak_n, soak_viol) = run_soak_sweep(25_000, 0x2026_1230_C0DE_0001);
    let (parity_n, parity_digest) = run_parity_suite(2_500, 0x4D4E_454D_424F_554E);
    println!("soak_trials={soak_n} soak_violations={soak_viol}");
    println!("parity_cases={parity_n} parity_digest={parity_digest}");
    if soak_viol != 0 {
        std::process::exit(1);
    }
}
