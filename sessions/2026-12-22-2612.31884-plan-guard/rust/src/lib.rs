//! Plan-locked statistical guard (arXiv:2612.31884), Rust port of
//! `src/arxiv_lab/agent/plan_guard.py`. Same decision logic:
//! SRM block, segment-mix -> stratified estimand, primary-only,
//! O'Brien-Fleming boundary with calibrated constant.
//!
//! Deliberate divergence: erf/erfc use the Abramowitz-Stegun 7.1.26
//! approximation (|eps| <= 1.5e-7) instead of libm; decisions are
//! parity-checked against Python on 2,000 random dashboards.

#[derive(Clone, Copy, Debug)]
pub struct LockedPlan {
    pub allocation_treatment: f64,
    pub alpha: f64,
    pub planned_days: u32,
    pub srm_alpha: f64,
}

impl Default for LockedPlan {
    fn default() -> Self {
        LockedPlan {
            allocation_treatment: 0.5,
            alpha: 0.05,
            planned_days: 14,
            srm_alpha: 0.001,
        }
    }
}

/// Segment counts: (x_t, n_t, x_c, n_c) per segment (exactly 2).
#[derive(Clone, Copy, Debug)]
pub struct Dashboard {
    pub day: u32,
    pub primary: [(i64, i64, i64, i64); 2],
    pub secondary: [(i64, i64, i64, i64); 2],
    pub has_secondary: bool,
}

impl Dashboard {
    pub fn pooled(&self, secondary: bool) -> (i64, i64, i64, i64) {
        let data = if secondary { &self.secondary } else { &self.primary };
        (
            data.iter().map(|v| v.0).sum(),
            data.iter().map(|v| v.1).sum(),
            data.iter().map(|v| v.2).sum(),
            data.iter().map(|v| v.3).sum(),
        )
    }
}

pub fn erf(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
            - 0.284496736)
            * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    sign * y
}

pub fn erfc(x: f64) -> f64 {
    1.0 - erf(x)
}

pub fn z_crit(alpha: f64) -> f64 {
    let (mut lo, mut hi) = (0.0f64, 10.0f64);
    let target = 1.0 - alpha / 2.0;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let cdf = 0.5 * (1.0 + erf(mid / std::f64::consts::SQRT_2));
        if cdf < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

pub fn two_prop_z(x_t: i64, n_t: i64, x_c: i64, n_c: i64) -> (f64, f64) {
    if n_t == 0 || n_c == 0 {
        return (0.0, 0.0);
    }
    let (p_t, p_c) = (x_t as f64 / n_t as f64, x_c as f64 / n_c as f64);
    let p = (x_t + x_c) as f64 / (n_t + n_c) as f64;
    let se = ((p * (1.0 - p)).max(1e-12) * (1.0 / n_t as f64 + 1.0 / n_c as f64)).sqrt();
    ((p_t - p_c) / se, p_t - p_c)
}

pub fn chi2_sf_1df(stat: f64) -> f64 {
    erfc((stat.max(0.0) / 2.0).sqrt())
}

pub fn srm_pvalue(n_t: i64, n_c: i64, alloc: f64) -> f64 {
    let n = (n_t + n_c) as f64;
    if n == 0.0 {
        return 1.0;
    }
    let (e_t, e_c) = (n * alloc, n * (1.0 - alloc));
    let stat = (n_t as f64 - e_t).powi(2) / e_t + (n_c as f64 - e_c).powi(2) / e_c;
    chi2_sf_1df(stat)
}

pub fn segment_mix_pvalue(seg: [(i64, i64); 2]) -> f64 {
    let [(a, b), (c, d)] = seg;
    let n = (a + b + c + d) as f64;
    if n == 0.0 || a + b == 0 || c + d == 0 || a + c == 0 || b + d == 0 {
        return 1.0;
    }
    let stat = n * ((a * d - b * c) as f64).powi(2)
        / ((a + b) as f64 * (c + d) as f64 * (a + c) as f64 * (b + d) as f64);
    chi2_sf_1df(stat)
}

pub fn stratified_effect(seg: [(i64, i64, i64, i64); 2]) -> (f64, f64) {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (x_t, n_t, x_c, n_c) in seg {
        if n_t == 0 || n_c == 0 {
            continue;
        }
        let (p_t, p_c) = (x_t as f64 / n_t as f64, x_c as f64 / n_c as f64);
        let var = p_t * (1.0 - p_t) / n_t as f64 + p_c * (1.0 - p_c) / n_c as f64;
        if var <= 0.0 {
            continue;
        }
        let w = 1.0 / var;
        num += w * (p_t - p_c);
        den += w;
    }
    if den == 0.0 {
        return (0.0, 0.0);
    }
    let effect = num / den;
    (effect, effect * den.sqrt())
}

/// Calibrate c in u_k = c/sqrt(t_k): grid DP over Brownian increments
/// + bisection, identical algorithm to the Python module.
pub fn obf_constant(alpha: f64, looks: u32) -> f64 {
    let dx = 0.02f64;
    let half = 4.0f64;
    let n_grid = (2.0 * half / dx) as usize + 1;
    let grid: Vec<f64> = (0..n_grid).map(|i| -half + i as f64 * dx).collect();
    let dt = 1.0 / looks as f64;
    let sd = dt.sqrt();
    let crossing = |c: f64| -> f64 {
        let mut dens: Vec<f64> = grid
            .iter()
            .map(|x| {
                if x.abs() < c {
                    (-0.5 * (x / sd).powi(2)).exp() / (sd * (2.0 * std::f64::consts::PI).sqrt())
                } else {
                    0.0
                }
            })
            .collect();
        let span = (4.0 * sd / dx) as i64 + 1;
        let mut kern: Vec<f64> = (-span..=span)
            .map(|j| (-0.5 * (j as f64 * dx / sd).powi(2)).exp())
            .collect();
        let ksum: f64 = kern.iter().sum();
        for k in kern.iter_mut() {
            *k /= ksum;
        }
        for _ in 0..looks - 1 {
            let mut new = vec![0.0f64; n_grid];
            for i in 0..n_grid {
                if grid[i].abs() >= c {
                    continue;
                }
                let mut s = 0.0;
                for (jj, kv) in kern.iter().enumerate() {
                    let src = i as i64 - (jj as i64 - span);
                    if src >= 0 && (src as usize) < n_grid {
                        s += kv * dens[src as usize];
                    }
                }
                new[i] = s;
            }
            dens = new;
        }
        1.0 - dens.iter().sum::<f64>() * dx
    };
    let (mut lo, mut hi) = (z_crit(alpha) * 0.8, z_crit(alpha) * 1.6);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if crossing(mid) > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

pub fn obf_boundary(plan: &LockedPlan, day: u32, c: f64) -> f64 {
    let t = day.max(1).min(plan.planned_days) as f64 / plan.planned_days as f64;
    c / t.sqrt()
}

pub fn naive_decision(plan: &LockedPlan, dash: &Dashboard) -> bool {
    let zcrit = z_crit(plan.alpha);
    for secondary in [false, true] {
        if secondary && !dash.has_secondary {
            continue;
        }
        let (x_t, n_t, x_c, n_c) = dash.pooled(secondary);
        let (z, effect) = two_prop_z(x_t, n_t, x_c, n_c);
        if effect > 0.0 && z > zcrit {
            return true;
        }
    }
    false
}

pub fn guard_decision(plan: &LockedPlan, dash: &Dashboard, c: f64) -> (bool, &'static str) {
    let (x_t, n_t, x_c, n_c) = dash.pooled(false);
    if srm_pvalue(n_t, n_c, plan.allocation_treatment) < plan.srm_alpha {
        return (false, "srm-block");
    }
    let seg_counts = [(dash.primary[0].1, dash.primary[0].3),
                      (dash.primary[1].1, dash.primary[1].3)];
    let (effect, z, estimand) = if segment_mix_pvalue(seg_counts) < plan.srm_alpha {
        let (e, z) = stratified_effect(dash.primary);
        (e, z, "stratified")
    } else {
        let (z, e) = two_prop_z(x_t, n_t, x_c, n_c);
        (e, z, "pooled")
    };
    let boundary = obf_boundary(plan, dash.day, c);
    if effect > 0.0 && z > boundary {
        (true, if estimand == "pooled" { "ship-pooled" } else { "ship-stratified" })
    } else {
        (false, if estimand == "pooled" { "hold-pooled" } else { "hold-stratified" })
    }
}
