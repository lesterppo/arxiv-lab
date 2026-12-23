//! Zero-dependency Rust port of CPD Online (Alshaalan & Rodrigues,
//! arXiv:2612.36512 and companion method paper arXiv:2605.19966v1).

use std::f64::consts::PI;

pub const MAD_CONSISTENCY_CONSTANT: f64 = 1.4826;
pub const DEFAULT_EPS: f64 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaselineStats {
    pub mu0: f64,
    pub sigma0: f64,
    pub sample_size: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CpdResult {
    pub score: f64,
    pub alarm_time: Option<usize>,
    pub onset_estimate: Option<usize>,
    pub alarm_flag: bool,
    pub trigger_positions: Vec<usize>,
    pub final_stat: f64,
}

pub fn token_entropy(probs: &[f64]) -> f64 {
    assert!(!probs.is_empty(), "probs must be non-empty");
    let mut total = 0.0_f64;
    for &p in probs {
        assert!(p >= 0.0, "probabilities must be non-negative");
        if p > 0.0 {
            total -= p * p.ln();
        }
    }
    total
}

pub fn median(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "median requires at least one value");
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    let mid = n / 2;
    if n % 2 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}

pub fn fit_baseline(system_entropies: &[f64], c: f64, eps: f64) -> BaselineStats {
    assert!(!system_entropies.is_empty(), "system_entropies must be non-empty");
    assert!(eps > 0.0, "eps must be positive");
    assert!(c > 0.0, "c must be positive");
    let mu0 = median(system_entropies);
    let abs_devs: Vec<f64> = system_entropies.iter().map(|&x| (x - mu0).abs()).collect();
    let raw_mad = median(&abs_devs);
    let sigma0 = eps.max(c * raw_mad);
    BaselineStats {
        mu0,
        sigma0,
        sample_size: system_entropies.len(),
    }
}

pub fn standardize_stream(user_entropies: &[f64], baseline: BaselineStats) -> Vec<f64> {
    user_entropies
        .iter()
        .map(|&h| (h - baseline.mu0) / baseline.sigma0)
        .collect()
}

pub fn run_page_cusum(standardized: &[f64], k: f64, h: f64) -> CpdResult {
    assert!(k >= 0.0, "slack k must be non-negative");
    assert!(h > 0.0, "threshold h must be positive");

    let mut w = 0.0_f64;
    let mut max_w = 0.0_f64;
    let mut last_reset: usize = 0;
    let mut alarm_time: Option<usize> = None;
    let mut onset_estimate: Option<usize> = None;
    let mut trigger_positions = Vec::new();

    for (i, &z) in standardized.iter().enumerate() {
        let idx = i + 1; // 1-based token index
        let w_next = w + z - k;
        if w_next <= 0.0 {
            w = 0.0;
            if alarm_time.is_none() {
                last_reset = idx;
            }
        } else {
            w = w_next;
        }
        if w > max_w {
            max_w = w;
        }
        if w >= h {
            trigger_positions.push(idx);
            if alarm_time.is_none() {
                alarm_time = Some(idx);
                onset_estimate = Some(1 + last_reset);
            }
        }
    }

    CpdResult {
        score: max_w,
        alarm_time,
        onset_estimate,
        alarm_flag: alarm_time.is_some(),
        trigger_positions,
        final_stat: w,
    }
}

pub fn cpd_online_detect(
    user_entropies: &[f64],
    baseline: BaselineStats,
    k: f64,
    h: f64,
) -> CpdResult {
    let z = standardize_stream(user_entropies, baseline);
    run_page_cusum(&z, k, h)
}

#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_uniform().max(1e-12);
        let u2 = self.next_uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

pub fn fnv1a_update_u64(mut h: u64, val: u64) -> u64 {
    const PRIME: u64 = 0x100_0000_01B3;
    for shift in (0..64).step_by(8) {
        h ^= (val >> shift) & 0xFF;
        h = h.wrapping_mul(PRIME);
    }
    h
}

pub fn compute_parity_digest(seed: u64, n_cases: usize) -> (usize, u64) {
    let mut rng = SplitMix64::new(seed);
    let mut digest: u64 = 0xCBF2_9CE4_8422_2325;
    let mut alarms: usize = 0;

    for _ in 0..n_cases {
        let m = 16 + (rng.next_u64() % 33) as usize;
        let t_len = 24 + (rng.next_u64() % 65) as usize;
        let sys_h: Vec<f64> = (0..m).map(|_| 2.0 + 0.5 * rng.next_normal()).collect();
        let base = fit_baseline(&sys_h, MAD_CONSISTENCY_CONSTANT, DEFAULT_EPS);

        let is_adv = (rng.next_u64() % 2) == 1;
        let onset = t_len / 2;
        let shift = if is_adv { 0.65 } else { 0.0 };
        let usr_h: Vec<f64> = (0..t_len)
            .map(|idx| 2.0 + if idx >= onset { shift } else { 0.0 } + 0.5 * rng.next_normal())
            .collect();
        let k = if (rng.next_u64() % 2) == 0 { 0.0 } else { 0.25 };
        let res = cpd_online_detect(&usr_h, base, k, 6.0);
        if res.alarm_flag {
            alarms += 1;
        }

        let score_q = (res.score * 1_000_000.0).round() as i64 as u64;
        let tau_q = res.alarm_time.unwrap_or(0) as u64;
        let nu_q = res.onset_estimate.unwrap_or(0) as u64;
        let flag_q = if res.alarm_flag { 1u64 } else { 0u64 };

        digest = fnv1a_update_u64(digest, score_q);
        digest = fnv1a_update_u64(digest, tau_q);
        digest = fnv1a_update_u64(digest, nu_q);
        digest = fnv1a_update_u64(digest, flag_q);
    }

    (alarms, digest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_entropy_and_median() {
        assert!((token_entropy(&[1.0, 0.0]) - 0.0).abs() < 1e-12);
        assert!((token_entropy(&[0.25, 0.25, 0.25, 0.25]) - 4.0_f64.ln()).abs() < 1e-12);
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
    }

    #[test]
    fn test_baseline_and_cusum_backtrack() {
        let base = fit_baseline(&[1.0, 2.0, 3.0, 4.0, 5.0], MAD_CONSISTENCY_CONSTANT, DEFAULT_EPS);
        assert_eq!(base.mu0, 3.0);
        assert!((base.sigma0 - MAD_CONSISTENCY_CONSTANT).abs() < 1e-12);

        let res = run_page_cusum(&[0.0, -1.0, -0.5, 2.0, 2.0, 2.0], 0.0, 5.0);
        assert!(res.alarm_flag);
        assert_eq!(res.alarm_time, Some(6));
        assert_eq!(res.onset_estimate, Some(4));
        assert!((res.score - 6.0).abs() < 1e-12);
    }

    #[test]
    fn test_python_parity_digest_2048() {
        let (alarms, digest) = compute_parity_digest(0x000c_9d02_6123_6512, 2048);
        assert_eq!(alarms, 1470);
        assert_eq!(digest, 0x7dc5_5137_dcb3_adb4);
    }
}
