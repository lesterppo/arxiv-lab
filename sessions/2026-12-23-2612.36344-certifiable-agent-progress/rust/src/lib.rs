//! Zero-dependency Rust port of `arxiv_lab.agent.certifiable_progress`
//! for arXiv:2612.36344 ("How Much of Agent-Benchmark Progress Is Certifiable?").

pub const LN_2: f64 = std::f64::consts::LN_2;
const BISECTION_ITERS: usize = 100;

/// Bernoulli KL divergence `kl(p || q)` in nats.
pub fn kl_bernoulli(p: f64, q: f64) -> f64 {
    assert!((0.0..=1.0).contains(&p), "p must be in [0, 1], got {p}");
    assert!((0.0..=1.0).contains(&q), "q must be in [0, 1], got {q}");
    if p == 0.0 {
        return if q == 0.0 {
            0.0
        } else if q < 1.0 {
            -(1.0 - q).ln()
        } else {
            f64::INFINITY
        };
    }
    if p == 1.0 {
        return if q == 1.0 {
            0.0
        } else if q > 0.0 {
            -q.ln()
        } else {
            f64::INFINITY
        };
    }
    if q == 0.0 || q == 1.0 {
        return f64::INFINITY;
    }
    p * (p / q).ln() + (1.0 - p) * ((1.0 - p) / (1.0 - q)).ln()
}

/// Effective KL penalty `c = (b * ln 2 + ln(1 / (delta * prior_weight))) / n`.
pub fn selection_penalty(n: usize, delta: f64, b_bits: f64, prior_weight: f64) -> f64 {
    assert!(n > 0, "n must be positive");
    assert!(delta > 0.0 && delta < 1.0, "delta must be in (0, 1)");
    assert!(b_bits >= 0.0 && b_bits.is_finite(), "b_bits must be finite >= 0");
    assert!(prior_weight > 0.0 && prior_weight <= 1.0, "prior_weight must be in (0, 1]");
    (b_bits * LN_2 + (1.0 / (delta * prior_weight)).ln()) / (n as f64)
}

/// One-sided Chernoff-kl lower bound on `[0, 1]`.
pub fn chernoff_kl_lower_bound(
    sample_mean: f64,
    n: usize,
    delta: f64,
    b_bits: f64,
    prior_weight: f64,
) -> f64 {
    assert!((0.0..=1.0).contains(&sample_mean), "sample_mean must be in [0, 1]");
    let c = selection_penalty(n, delta, b_bits, prior_weight);
    if sample_mean == 0.0 {
        return 0.0;
    }
    if sample_mean == 1.0 {
        return (-c).exp();
    }
    let (mut lo, mut hi) = (0.0_f64, sample_mean);
    for _ in 0..BISECTION_ITERS {
        let mid = 0.5 * (lo + hi);
        if kl_bernoulli(sample_mean, mid) > c {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Paired Chernoff-kl lower bound for differences `D_j in [-bound, bound]`.
pub fn chernoff_kl_paired_lower_bound(
    diffs: &[f64],
    delta: f64,
    b_bits: f64,
    prior_weight: f64,
    bound: f64,
) -> f64 {
    assert!(bound > 0.0 && bound.is_finite(), "bound must be finite > 0");
    assert!(!diffs.is_empty(), "diffs must be non-empty");
    let mut sum = 0.0;
    for &d in diffs {
        assert!(d >= -bound - 1e-12 && d <= bound + 1e-12, "diff out of bounds");
        sum += d;
    }
    let mean_d = sum / (diffs.len() as f64);
    let x_bar = ((mean_d + bound) / (2.0 * bound)).clamp(0.0, 1.0);
    let q_lo = chernoff_kl_lower_bound(x_bar, diffs.len(), delta, b_bits, prior_weight);
    (2.0 * q_lo - 1.0) * bound
}

/// Exact selection-bit capacity `n - log2(1 / (delta * prior_weight))`.
pub fn max_selection_bits(n: usize, delta: f64, prior_weight: f64) -> f64 {
    assert!(n > 0, "n must be positive");
    assert!(delta > 0.0 && delta < 1.0, "delta must be in (0, 1)");
    assert!(prior_weight > 0.0 && prior_weight <= 1.0, "prior_weight must be in (0, 1]");
    (n as f64) - (1.0 / (delta * prior_weight)).log2()
}

/// Minimum uniform gain `epsilon in [0, bound]` certifiable > 0, or `None`.
pub fn min_certifiable_uniform_gain(
    n: usize,
    delta: f64,
    b_bits: f64,
    prior_weight: f64,
    bound: f64,
) -> Option<f64> {
    assert!(bound > 0.0 && bound.is_finite(), "bound must be finite > 0");
    let c = selection_penalty(n, delta, b_bits, prior_weight);
    if c >= LN_2 {
        return None;
    }
    let (mut lo, mut hi) = (0.5_f64, 1.0_f64);
    for _ in 0..BISECTION_ITERS {
        let mid = 0.5 * (lo + hi);
        if kl_bernoulli(mid, 0.5) < c {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some((2.0 * hi - 1.0) * bound)
}

fn log_betting_wealth(x_seq: &[f64], mu: f64, max_lambda: f64) -> f64 {
    let n = x_seq.len();
    if n == 0 {
        return 0.0;
    }
    let mut log_w = 0.0_f64;
    let mut s_x = 0.0_f64;
    let mut s_var = 0.0_f64;
    let safe_cap = if mu > 0.0 {
        max_lambda / mu.max(1e-12)
    } else {
        max_lambda
    };
    let scale_num = (2.0 * LN_2 / (n as f64)).sqrt();
    for (i, &x_t) in x_seq.iter().enumerate() {
        let t = (i + 1) as f64;
        let mu_hat = (0.5 + s_x) / t;
        let var_hat = (0.25 + s_var) / t;
        let mut lam = scale_num / var_hat.max(1e-9).sqrt();
        lam = lam.min(max_lambda).min(safe_cap).max(0.0);
        let factor = 1.0 + lam * (x_t - mu);
        if factor <= 1e-15 {
            return f64::NEG_INFINITY;
        }
        log_w += factor.ln();
        s_x += x_t;
        let diff = x_t - mu_hat;
        s_var += diff * diff;
    }
    log_w
}

/// Waudby-Smith & Ramdas (2024) predictable betting lower bound on `[-bound, bound]`.
pub fn waudby_smith_ramdas_betting_lower_bound(
    diffs: &[f64],
    delta: f64,
    b_bits: f64,
    prior_weight: f64,
    bound: f64,
    max_lambda: f64,
) -> f64 {
    assert!(bound > 0.0 && bound.is_finite(), "bound must be finite > 0");
    assert!(max_lambda > 0.0 && max_lambda < 1.0, "max_lambda must be in (0, 1)");
    assert!(!diffs.is_empty(), "diffs must be non-empty");
    let _ = selection_penalty(diffs.len(), delta, b_bits, prior_weight);

    let x_seq: Vec<f64> = diffs
        .iter()
        .map(|&d| {
            assert!(d >= -bound - 1e-12 && d <= bound + 1e-12, "diff out of bounds");
            ((d + bound) / (2.0 * bound)).clamp(0.0, 1.0)
        })
        .collect();

    let threshold = b_bits * LN_2 + (1.0 / (delta * prior_weight)).ln();
    if log_betting_wealth(&x_seq, 0.0, max_lambda) <= threshold {
        return -bound;
    }
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..BISECTION_ITERS {
        let mid = 0.5 * (lo + hi);
        if log_betting_wealth(&x_seq, mid, max_lambda) > threshold {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (2.0 * lo - 1.0) * bound
}

/// Deterministic SplitMix64 PRNG matching the Python reference bit-for-bit.
#[derive(Clone, Debug)]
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

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    pub fn next_range_usize(&mut self, lo: usize, hi: usize) -> usize {
        let span = (hi - lo + 1) as u64;
        lo + ((self.next_u64() % span) as usize)
    }
}

pub fn generate_parity_case(rng: &mut SplitMix64) -> (Vec<f64>, f64, f64, f64) {
    let n = rng.next_range_usize(4, 48);
    let deltas = [0.01_f64, 0.025, 0.05, 0.10];
    let delta = deltas[rng.next_range_usize(0, deltas.len() - 1)];
    let b_bits = (rng.next_range_usize(0, 16) as f64) * 0.5;
    let bound = 1.0_f64;
    let bias = rng.next_f64() * 1.4 - 0.2;
    let mut diffs = Vec::with_capacity(n);
    for _ in 0..n {
        let u = rng.next_f64();
        diffs.push(((2.0 * u - 1.0) * 0.65 + bias * 0.5).clamp(-1.0, 1.0));
    }
    (diffs, delta, b_bits, bound)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paper_anchor_mean_0_6() {
        let lb_500 = chernoff_kl_lower_bound(0.6, 500, 0.05, 0.0, 1.0);
        let lb_12 = chernoff_kl_lower_bound(0.6, 12, 0.05, 0.0, 1.0);
        assert!((lb_500 - 0.546).abs() < 0.001, "lb_500={lb_500}");
        assert!((lb_12 - 0.263).abs() < 0.001, "lb_12={lb_12}");
    }

    #[test]
    fn paired_all_ones_closed_form() {
        for &n in &[12_usize, 41, 72, 240] {
            for &b in &[0.0_f64, 4.0, 7.51, 8.0, 15.0] {
                let diffs = vec![1.0_f64; n];
                let c = selection_penalty(n, 0.05, b, 1.0);
                let expected = 2.0 * (-c).exp() - 1.0;
                let actual = chernoff_kl_paired_lower_bound(&diffs, 0.05, b, 1.0, 1.0);
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn selection_bit_cliff_swe_verified() {
        let b_max = max_selection_bits(12, 0.05, 1.0);
        assert!(7.51 < b_max && 8.0 > b_max);
        assert!(min_certifiable_uniform_gain(12, 0.05, 7.51, 1.0, 1.0).is_some());
        assert!(min_certifiable_uniform_gain(12, 0.05, 8.0, 1.0, 1.0).is_none());
    }

    #[test]
    fn betting_monotonicity() {
        let diffs = vec![0.8_f64; 40];
        let lb0 = waudby_smith_ramdas_betting_lower_bound(&diffs, 0.05, 0.0, 1.0, 1.0, 0.9);
        let lb4 = waudby_smith_ramdas_betting_lower_bound(&diffs, 0.05, 4.0, 1.0, 1.0, 0.9);
        let lb15 = waudby_smith_ramdas_betting_lower_bound(&diffs, 0.05, 15.0, 1.0, 1.0, 0.9);
        assert!(lb0 > 0.0);
        assert!(lb0 >= lb4 && lb4 >= lb15);
    }
}
