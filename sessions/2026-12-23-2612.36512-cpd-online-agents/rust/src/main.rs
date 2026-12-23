use cpd_online_agents::{compute_parity_digest, cpd_online_detect, fit_baseline, SplitMix64, DEFAULT_EPS, MAD_CONSISTENCY_CONSTANT};

fn main() {
    // 1. Cross-language parity check against Python's 2,048-case FNV-1a 64-bit digest.
    let parity_seed: u64 = 0x000c_9d02_6123_6512;
    let (alarms, digest) = compute_parity_digest(parity_seed, 2048);
    println!(
        "parity cases=2048 seed=0x{parity_seed:016x} alarms={alarms} fnv1a64=0x{digest:016x}"
    );
    assert_eq!(alarms, 1470, "alarm count mismatch vs Python");
    assert_eq!(digest, 0x7dc5_5137_dcb3_adb4, "FNV-1a digest mismatch vs Python");

    // 2. Independent-seed verify run (2,000 streams: 1,000 benign / 1,000 shifted).
    let mut rng = SplitMix64::new(0x9988_7766_5544_3322);
    let sys_h: Vec<f64> = (0..128).map(|_| 2.2 + 0.5 * rng.next_normal()).collect();
    let base = fit_baseline(&sys_h, MAD_CONSISTENCY_CONSTANT, DEFAULT_EPS);
    let mut tp = 0usize;
    let mut fp = 0usize;
    for _ in 0..1000 {
        let ben: Vec<f64> = (0..80).map(|_| 2.2 + 0.5 * rng.next_normal()).collect();
        if cpd_online_detect(&ben, base, 0.0, 20.0).alarm_flag {
            fp += 1;
        }
        let adv: Vec<f64> = (0..80)
            .map(|i| 2.2 + if i >= 40 { 0.65 } else { 0.0 } + 0.5 * rng.next_normal())
            .collect();
        if cpd_online_detect(&adv, base, 0.0, 20.0).alarm_flag {
            tp += 1;
        }
    }
    println!(
        "verify independent_seed=0x9988776655443322 n_each=1000 tp={tp} fp={fp}"
    );
}
