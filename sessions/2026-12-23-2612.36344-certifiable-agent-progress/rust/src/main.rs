//! Independent-seed verification and 2,500-case parity runner.
//!
//! Run with:
//!   cargo test
//!   cargo run --release

use arxiv_2612_36344_certifiable_progress::{
    chernoff_kl_lower_bound, chernoff_kl_paired_lower_bound, generate_parity_case,
    max_selection_bits, waudby_smith_ramdas_betting_lower_bound, SplitMix64,
};

fn main() {
    // 1. Paper-scale anchor + independent-seed randomized verify run
    let lb_500 = chernoff_kl_lower_bound(0.6, 500, 0.05, 0.0, 1.0);
    let lb_12 = chernoff_kl_lower_bound(0.6, 12, 0.05, 0.0, 1.0);
    let b_max_12 = max_selection_bits(12, 0.05, 1.0);
    println!("anchor_500={lb_500:.6} anchor_12={lb_12:.6} b_max_12={b_max_12:.6}");

    // 2. Compact seed-generated parity digest across 2,500 cases (matches Python)
    let mut rng = SplitMix64::new(261236344);
    let parity_cases = 2_500_usize;
    let mut sum_kl = 0.0_f64;
    let mut sum_bet = 0.0_f64;
    for _ in 0..parity_cases {
        let (diffs, delta, b_bits, bound) = generate_parity_case(&mut rng);
        sum_kl += chernoff_kl_paired_lower_bound(&diffs, delta, b_bits, 1.0, bound);
        sum_bet +=
            waudby_smith_ramdas_betting_lower_bound(&diffs, delta, b_bits, 1.0, bound, 0.9);
    }
    println!(
        "parity_cases={parity_cases} sum_kl={sum_kl:.10} sum_bet={sum_bet:.10}"
    );

    // 3. Independent-seed monotonicity & validity sweep (5,000 cases)
    let mut rng_indep = SplitMix64::new(987654321);
    let mut mono_viol = 0_usize;
    let mut valid_viol = 0_usize;
    for _ in 0..5_000_usize {
        let (diffs, delta, b_lo, bound) = generate_parity_case(&mut rng_indep);
        let b_hi = b_lo + 2.0;
        let mean_d: f64 = diffs.iter().sum::<f64>() / (diffs.len() as f64);
        let kl_lo = chernoff_kl_paired_lower_bound(&diffs, delta, b_lo, 1.0, bound);
        let kl_hi = chernoff_kl_paired_lower_bound(&diffs, delta, b_hi, 1.0, bound);
        let bet_lo =
            waudby_smith_ramdas_betting_lower_bound(&diffs, delta, b_lo, 1.0, bound, 0.9);
        let bet_hi =
            waudby_smith_ramdas_betting_lower_bound(&diffs, delta, b_hi, 1.0, bound, 0.9);
        if kl_hi > kl_lo + 1e-12 || bet_hi > bet_lo + 1e-12 {
            mono_viol += 1;
        }
        if kl_lo > mean_d + 1e-9 || kl_hi > mean_d + 1e-9 {
            valid_viol += 1;
        }
    }
    println!("indep_verify_5000 mono_viol={mono_viol} valid_viol={valid_viol}");
}
