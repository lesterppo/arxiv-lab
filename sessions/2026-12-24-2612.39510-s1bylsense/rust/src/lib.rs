//! Zero-dependency Rust port of S1bylSense (arXiv:2612.39510):
//! compute-investment regret bounds, Brier calibration-resolution decomposition,
//! Proposition 3.1 stopping thresholds, and Algorithm 1 Investment Gate.

/// Single-round expected improvement g(p) = a - (a + b) * p (Eq. 1).
#[inline]
pub fn expected_improvement(p: f64, a: f64, b: f64) -> f64 {
    a - (a + b) * p
}

/// Investment cutoff c_lambda = (a - lambda) / (a + b) (Eqs. 3-4).
#[inline]
pub fn compute_cutoff(a: f64, b: f64, lam: f64) -> f64 {
    assert!(a + b > 0.0, "a + b must be strictly positive");
    (a - lam) / (a + b)
}

/// Oracle compute-investment policy pi*_lambda(H) = 1[g(p) > lambda] (Eq. 3).
#[inline]
pub fn oracle_invest(p: f64, a: f64, b: f64, lam: f64) -> i32 {
    if expected_improvement(p, a, b) > lam {
        1
    } else {
        0
    }
}

/// Estimated compute-investment policy pi^_lambda(H) = 1[g(p_hat) > lambda] (Eq. 4).
#[inline]
pub fn estimated_invest(p_hat: f64, a: f64, b: f64, lam: f64) -> i32 {
    if expected_improvement(p_hat, a, b) > lam {
        1
    } else {
        0
    }
}

/// Pointwise investment regret rho_lambda(H) = (pi* - pi^) * (g(p) - lambda) (App. A.1).
#[inline]
pub fn pointwise_regret(p: f64, p_hat: f64, a: f64, b: f64, lam: f64) -> f64 {
    let pi_star = oracle_invest(p, a, b, lam);
    let pi_hat = estimated_invest(p_hat, a, b, lam);
    ((pi_star - pi_hat) as f64) * (expected_improvement(p, a, b) - lam)
}

/// Interpretable stopping thresholds (theta+, theta-) (Proposition 3.1, Eq. 9).
#[inline]
pub fn stopping_thresholds(
    a: f64,
    b: f64,
    alpha_plus: f64,
    alpha_minus: f64,
    lam: f64,
) -> (f64, f64) {
    assert!(alpha_plus > 0.0 && alpha_minus > 0.0, "penalties must be positive");
    let d_plus = a * alpha_plus + b * alpha_minus;
    let d_minus = a * alpha_minus + b * alpha_plus;
    assert!(d_plus > 0.0 && d_minus > 0.0, "denominators must be positive");
    let theta_plus = (a * alpha_plus - lam) / d_plus;
    let theta_minus = (b * alpha_plus + lam) / d_minus;
    (theta_plus, theta_minus)
}

/// Expected loss reduction from one additional exploration round (App. A.3).
#[inline]
pub fn expected_loss_reduction(
    v_t: i32,
    s: f64,
    a: f64,
    b: f64,
    alpha_plus: f64,
    alpha_minus: f64,
) -> f64 {
    match v_t {
        1 => a * alpha_plus * (1.0 - s) - b * alpha_minus * s,
        -1 => a * alpha_minus * s - b * alpha_plus * (1.0 - s),
        _ => panic!("v_t must be +1 or -1"),
    }
}

/// Investment Gate finalize predicate (Proposition 3.1, Eq. 8).
#[inline]
pub fn should_finalize(v_t: i32, s_hat: f64, theta_plus: f64, theta_minus: f64) -> bool {
    match v_t {
        1 => s_hat >= theta_plus,
        -1 => s_hat <= theta_minus,
        _ => panic!("v_t must be +1 or -1"),
    }
}

/// Single checkpoint decision of Algorithm 1 (lines 11-23).
#[inline]
pub fn gate_step(
    t: u32,
    ok_0: bool,
    v_t: i32,
    s_hat: f64,
    theta_plus: f64,
    theta_minus: f64,
    cap: u32,
) -> &'static str {
    if t >= cap {
        return if v_t == 1 {
            "finalize_accept"
        } else {
            "finalize_reject"
        };
    }
    if t == 0 && !ok_0 {
        return "invest_s2";
    }
    if t == 0 && s_hat <= theta_minus {
        return "early_reject";
    }
    if should_finalize(v_t, s_hat, theta_plus, theta_minus) {
        return if v_t == 1 {
            "finalize_accept"
        } else {
            "finalize_reject"
        };
    }
    "invest_s2"
}

/// SplitMix64 PRNG matching Python `canonical_parity_lines` bit-for-bit.
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Update 64-bit FNV-1a digest.
#[inline]
pub fn fnv1a_64_update(mut h: u64, data: &[u8]) -> u64 {
    for &byte in data {
        h ^= byte as u64;
        h = h.wrapping_mul(0x1000_0000_1B3);
    }
    h
}

/// Compute exact Python-vs-Rust parity digest over `count` SplitMix64-generated cases.
pub fn parity_fnv1a_hex(seed: u64, count: usize) -> String {
    let mut rng = SplitMix64::new(seed);
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let cap = 4u32;

    for i in 0..count {
        let p = rng.next_unit();
        let p_hat = rng.next_unit();
        let a = 0.05 + 0.95 * rng.next_unit();
        let b = rng.next_unit();
        let lam = 1.4 * a * rng.next_unit();
        let alpha_p = 0.2 + 4.8 * rng.next_unit();
        let alpha_m = 0.2 + 4.8 * rng.next_unit();
        let v_t = if (rng.next_u64() & 1) != 0 { 1 } else { -1 };
        let ok_0 = (rng.next_u64() & 2) != 0;
        let t = (rng.next_u64() % 5) as u32;

        let g = expected_improvement(p, a, b);
        let reg = pointwise_regret(p, p_hat, a, b, lam);
        let (tp, tm) = stopping_thresholds(a, b, alpha_p, alpha_m, lam);
        let act = gate_step(t, ok_0, v_t, p_hat, tp, tm, cap);
        let pi_s = oracle_invest(p, a, b, lam);
        let pi_h = estimated_invest(p_hat, a, b, lam);

        let line = format!(
            "{}|{}|{}|{}|{:.8}|{:.8}|{:.8}|{:.8}\n",
            i, pi_s, pi_h, act, g, reg, tp, tm
        );
        h = fnv1a_64_update(h, line.as_bytes());
    }
    format!("{:016x}", h)
}

#[derive(Debug, Clone)]
pub struct SoakReport {
    pub cases: usize,
    pub prop21_violations: usize,
    pub high_lam_violations: usize,
    pub prop31_branch_mismatches: usize,
    pub lam_mono_violations: usize,
    pub alpha_plus_mono_violations: usize,
    pub alpha_minus_mono_violations: usize,
    pub theta_plus_oob: usize,
    pub theta_minus_oob: usize,
    pub crossed_thresholds: usize,
    pub pretest_bypasses: usize,
}

/// Independent-seed randomized invariant soak across `cases` samples.
pub fn run_verify_soak(seed: u64, cases: usize) -> SoakReport {
    let mut rng = SplitMix64::new(seed);
    let mut r = SoakReport {
        cases,
        prop21_violations: 0,
        high_lam_violations: 0,
        prop31_branch_mismatches: 0,
        lam_mono_violations: 0,
        alpha_plus_mono_violations: 0,
        alpha_minus_mono_violations: 0,
        theta_plus_oob: 0,
        theta_minus_oob: 0,
        crossed_thresholds: 0,
        pretest_bypasses: 0,
    };

    for _ in 0..cases {
        let p = rng.next_unit();
        let p_hat = rng.next_unit();
        let a = 0.01 + 0.99 * rng.next_unit();
        let b = rng.next_unit();
        let lam_hi = 1.5 * a * rng.next_unit();
        let reg = pointwise_regret(p, p_hat, a, b, lam_hi);
        let bound = (a + b) * (p - p_hat).abs();
        if reg < -1e-12 || reg > bound + 1e-12 {
            r.prop21_violations += 1;
        }
        if lam_hi > a && reg != 0.0 {
            r.high_lam_violations += 1;
        }

        let ap = 0.2 + 4.8 * rng.next_unit();
        let am = 0.2 + 4.8 * rng.next_unit();
        let lam = 0.8 * a * rng.next_unit();
        let (tp, tm) = stopping_thresholds(a, b, ap, am, lam);
        if tm > tp {
            r.crossed_thresholds += 1;
        }
        if tp < 0.0 || tp > 1.0 {
            r.theta_plus_oob += 1;
        }
        if tm < 0.0 || tm > 1.0 {
            r.theta_minus_oob += 1;
        }

        for &vt in &[1i32, -1i32] {
            let elr = expected_loss_reduction(vt, p, a, b, ap, am);
            if (elr - lam).abs() > 1e-10 && (elr <= lam) != should_finalize(vt, p, tp, tm) {
                r.prop31_branch_mismatches += 1;
            }
        }

        let (tp_l, tm_l) = stopping_thresholds(a, b, ap, am, lam + 0.05);
        if tp_l > tp + 1e-12 || tm_l < tm - 1e-12 {
            r.lam_mono_violations += 1;
        }
        let (tp_ap, tm_ap) = stopping_thresholds(a, b, ap + 0.5, am, lam);
        if tp_ap < tp - 1e-12 || tm_ap < tm - 1e-12 {
            r.alpha_plus_mono_violations += 1;
        }
        let (tp_am, tm_am) = stopping_thresholds(a, b, ap, am + 0.5, lam);
        if tp_am > tp + 1e-12 || tm_am > tm - 1e-12 {
            r.alpha_minus_mono_violations += 1;
        }

        if gate_step(0, false, 1, p_hat, tp, tm, 4) != "invest_s2" {
            r.pretest_bypasses += 1;
        }
    }
    r
}
