use s1bylsense_lab::{parity_fnv1a_hex, run_verify_soak};

fn main() {
    let parity_seed: u64 = 20261224;
    let parity_count: usize = 2500;
    let soak_seed: u64 = 987654321;
    let soak_cases: usize = 30000;

    let digest = parity_fnv1a_hex(parity_seed, parity_count);
    let soak = run_verify_soak(soak_seed, soak_cases);

    println!(
        "{{\n  \"paper\": \"2612.39510\",\n  \"parity_seed\": {},\n  \"parity_count\": {},\n  \"parity_fnv1a_hex\": \"{}\",\n  \"soak_seed\": {},\n  \"soak_cases\": {},\n  \"prop21_violations\": {},\n  \"high_lam_violations\": {},\n  \"prop31_branch_mismatches\": {},\n  \"lam_mono_violations\": {},\n  \"alpha_plus_mono_violations\": {},\n  \"alpha_minus_mono_violations\": {},\n  \"theta_plus_oob\": {},\n  \"theta_minus_oob\": {},\n  \"crossed_thresholds\": {},\n  \"pretest_bypasses\": {}\n}}",
        parity_seed,
        parity_count,
        digest,
        soak_seed,
        soak.cases,
        soak.prop21_violations,
        soak.high_lam_violations,
        soak.prop31_branch_mismatches,
        soak.lam_mono_violations,
        soak.alpha_plus_mono_violations,
        soak.alpha_minus_mono_violations,
        soak.theta_plus_oob,
        soak.theta_minus_oob,
        soak.crossed_thresholds,
        soak.pretest_bypasses
    );
}
