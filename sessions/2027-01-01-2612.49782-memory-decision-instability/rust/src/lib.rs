//! Decision instability beyond retrieval metrics in consolidated agent memory.
//!
//! Zero-dependency Rust implementation of Equations (1)–(7) and exact
//! category-adjusted hypergeometric convolution from arXiv:2612.49782v1.

/// Equation (1): D_i^cross = (1 / R^2) * sum_r sum_s 1[Y_{i,A,r} != Y_{i,B,s}].
pub fn cross_condition_disagreement(a: &[i32], b: &[i32]) -> f64 {
    assert!(!a.is_empty() && !b.is_empty(), "decision lists must be non-empty");
    let mut diff: usize = 0;
    for &x in a {
        for &y in b {
            if x != y {
                diff += 1;
            }
        }
    }
    diff as f64 / (a.len() * b.len()) as f64
}

fn within_disagreement(a: &[i32]) -> f64 {
    let r = a.len();
    assert!(r >= 2, "at least 2 repeats required");
    let pairs = r * (r - 1) / 2;
    let mut diff: usize = 0;
    for i in 0..r {
        for j in (i + 1)..r {
            if a[i] != a[j] {
                diff += 1;
            }
        }
    }
    diff as f64 / pairs as f64
}

/// Equation (2): D_i^same = 0.5 * (within(A) + within(B)).
pub fn same_memory_disagreement(a: &[i32], b: &[i32]) -> f64 {
    0.5 * (within_disagreement(a) + within_disagreement(b))
}

/// Equation (3): d_i = D_i^cross - D_i^same.
pub fn target_contrast(a: &[i32], b: &[i32]) -> f64 {
    cross_condition_disagreement(a, b) - same_memory_disagreement(a, b)
}

/// McNemar chi-squared with Edwards continuity correction: (|b-c| - 1)^2 / (b+c).
pub fn mcnemar_chi2_cc(b: u64, c: u64) -> f64 {
    let denom = b + c;
    if denom == 0 {
        return 0.0;
    }
    let abs_diff = if b >= c { b - c } else { c - b } as f64;
    let num = abs_diff - 1.0;
    (num * num) / denom as f64
}

/// Log binomial coefficient ln(C(n, k)) via log-gamma Lanczos-free direct log sum.
pub fn log_comb(n: usize, k: usize) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    let kk = k.min(n - k);
    let mut acc = 0.0_f64;
    for i in 0..kk {
        acc += ((n - i) as f64).ln() - ((i + 1) as f64).ln();
    }
    acc
}

/// Exact PMF for X ~ Hypergeometric(N=n, K=k_a, draw=k_b), indexed by x.
pub fn hypergeometric_pmf(n: usize, k_a: usize, k_b: usize) -> Vec<f64> {
    let lo = (k_a + k_b).saturating_sub(n);
    let hi = k_a.min(k_b);
    let log_denom = log_comb(n, k_b);
    let mut pmf = vec![0.0_f64; hi + 1];
    for x in lo..=hi {
        let lp = log_comb(k_a, x) + log_comb(n - k_a, k_b - x) - log_denom;
        pmf[x] = lp.exp();
    }
    pmf
}

/// Exact one-sided p-value P(X >= obs) for Hypergeometric(n, k_a, k_b).
pub fn exact_hypergeometric_tail(n: usize, k_a: usize, k_b: usize, obs: usize) -> f64 {
    if obs == 0 {
        return 1.0;
    }
    let hi = k_a.min(k_b);
    if obs > hi {
        return 0.0;
    }
    let pmf = hypergeometric_pmf(n, k_a, k_b);
    pmf[obs..].iter().sum::<f64>().min(1.0)
}

/// Exact category-adjusted convolution over rows (n_c, k_a, k_b, shared).
/// Returns (obs_total, expected_total, enrichment, exact_one_sided_p).
pub fn exact_category_convolution(rows: &[(usize, usize, usize, usize)]) -> (usize, f64, f64, f64) {
    let mut obs: usize = 0;
    let mut exp: f64 = 0.0;
    let mut dist = vec![1.0_f64];

    for &(n_c, k_a, k_b, s_c) in rows {
        obs += s_c;
        if n_c > 0 {
            exp += (k_a * k_b) as f64 / n_c as f64;
        }
        if k_a == 0 || k_b == 0 {
            continue;
        }
        let pmf = hypergeometric_pmf(n_c, k_a, k_b);
        let mut next = vec![0.0_f64; dist.len() + pmf.len() - 1];
        for (i, &p) in dist.iter().enumerate() {
            if p == 0.0 {
                continue;
            }
            for (j, &q) in pmf.iter().enumerate() {
                if q != 0.0 {
                    next[i + j] += p * q;
                }
            }
        }
        dist = next;
    }

    let enrichment = if exp > 0.0 { obs as f64 / exp } else { f64::INFINITY };
    let p_val = if obs == 0 {
        1.0
    } else if obs >= dist.len() {
        0.0
    } else {
        dist[obs..].iter().sum::<f64>().min(1.0)
    };
    (obs, exp, enrichment, p_val)
}

/// Deterministic SplitMix64 PRNG (zero external crates).
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

/// FNV-1a 64-bit hash accumulator for compact cross-language parity digests.
pub struct Fnv1a64 {
    state: u64,
}

impl Fnv1a64 {
    pub fn new() -> Self {
        Self { state: 0xcbf29ce484222325 }
    }

    pub fn update_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= b as u64;
            self.state = self.state.wrapping_mul(0x100000001b3);
        }
    }

    pub fn finish(&self) -> u64 {
        self.state
    }
}

impl Default for Fnv1a64 {
    fn default() -> Self {
        Self::new()
    }
}

/// Generates the same deterministic 2,500 parity cases as the Python parity check.
pub fn compute_parity_digest(n_cases: usize, seed: u64) -> u64 {
    let mut rng = SplitMix64::new(seed);
    let mut hasher = Fnv1a64::new();
    for case in 0..n_cases {
        let r = 2 + (case % 5); // 2..=6
        let k_lbl = 2 + (case % 8); // 2..=9
        let mut a = Vec::with_capacity(r);
        let mut b = Vec::with_capacity(r);
        for _ in 0..r {
            a.push((rng.next_u64() % k_lbl as u64) as i32);
        }
        for _ in 0..r {
            b.push((rng.next_u64() % k_lbl as u64) as i32);
        }
        let dc = cross_condition_disagreement(&a, &b);
        let ds = same_memory_disagreement(&a, &b);
        let di = target_contrast(&a, &b);
        let line = format!("{:.10}|{:.10}|{:.10}\n", dc, ds, di);
        hasher.update_bytes(line.as_bytes());
    }
    hasher.finish()
}

pub const PAPER_TABLE4_TAU05: &[(usize, usize, usize, usize)] = &[
    (60, 12, 14, 9),
    (93, 4, 4, 2),
    (29, 1, 1, 1),
    (16, 0, 1, 0),
    (23, 0, 0, 0),
    (8, 1, 0, 0),
    (6, 1, 2, 1),
    (149, 1, 1, 0),
    (10, 0, 0, 0),
];

pub const PAPER_TABLE_C3_RETRIEVER: &[(usize, usize, usize, usize)] = &[
    (60, 14, 6, 3),
    (93, 4, 3, 2),
    (23, 1, 1, 1),
    (16, 1, 1, 1),
    (149, 1, 2, 1),
    (10, 0, 0, 0),
    (29, 2, 1, 1),
    (8, 1, 1, 1),
    (6, 1, 1, 1),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_identities() {
        let a = [2, 2, 2, 2, 2];
        assert_eq!(cross_condition_disagreement(&a, &a), 0.0);
        assert_eq!(same_memory_disagreement(&a, &a), 0.0);
        assert_eq!(target_contrast(&a, &a), 0.0);

        let c = [0, 0, 0, 0, 0];
        let d = [1, 1, 1, 1, 1];
        assert_eq!(cross_condition_disagreement(&c, &d), 1.0);
        assert_eq!(same_memory_disagreement(&c, &d), 0.0);
        assert_eq!(target_contrast(&c, &d), 1.0);
    }

    #[test]
    fn test_paper_table4() {
        let (obs, exp, enr, p) = exact_category_convolution(PAPER_TABLE4_TAU05);
        assert_eq!(obs, 13);
        assert!((exp - 3.347).abs() <= 0.002);
        assert!((enr - 3.88).abs() <= 0.02);
        assert!((p - 9.35e-9).abs() / 9.35e-9 <= 0.05);
    }

    #[test]
    fn test_paper_table_c3() {
        let (obs, exp, enr, p) = exact_category_convolution(PAPER_TABLE_C3_RETRIEVER);
        assert_eq!(obs, 11);
        assert!((exp - 2.009).abs() <= 0.002);
        assert!((enr - 5.48).abs() <= 0.02);
        assert!((p - 1.01e-8).abs() / 1.01e-8 <= 0.05);
    }

    #[test]
    fn test_mcnemar_and_within_cb() {
        assert!((mcnemar_chi2_cc(27, 27) - (1.0 / 54.0)).abs() < 1e-12);
        let p_cb = exact_hypergeometric_tail(60, 12, 14, 9);
        assert!((p_cb - 2.25e-5).abs() / 2.25e-5 <= 0.05);
    }

    #[test]
    fn test_independent_soak_25000() {
        let mut rng = SplitMix64::new(0x2027_0101_CAFE_BABE);
        for case in 0..25_000usize {
            let r = 2 + (case % 6); // 2..=7 repeats
            let k_lbl = 2 + (case % 9); // 2..=10 labels
            let a: Vec<i32> = (0..r).map(|_| (rng.next_u64() % k_lbl as u64) as i32).collect();
            let b: Vec<i32> = (0..r).map(|_| (rng.next_u64() % k_lbl as u64) as i32).collect();
            let dc = cross_condition_disagreement(&a, &b);
            let ds = same_memory_disagreement(&a, &b);
            let di = target_contrast(&a, &b);
            assert!((0.0..=1.0).contains(&dc));
            assert!((0.0..=1.0).contains(&ds));
            assert!((-1.0..=1.0).contains(&di));
            assert!((di - (dc - ds)).abs() < 1e-12);
            assert!((dc - cross_condition_disagreement(&b, &a)).abs() < 1e-12);
            assert!((ds - same_memory_disagreement(&b, &a)).abs() < 1e-12);
            if case % 500 == 0 {
                let n = 10 + (rng.next_u64() % 30) as usize;
                let ka = (rng.next_u64() % (n + 1) as u64) as usize;
                let kb = (rng.next_u64() % (n + 1) as u64) as usize;
                let pmf = hypergeometric_pmf(n, ka, kb);
                let s: f64 = pmf.iter().sum();
                assert!((s - 1.0).abs() < 1e-9);
            }
        }
    }
}
