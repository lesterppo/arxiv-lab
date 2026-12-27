//! arXiv:2612.40924 — paired authorized/denied policy metrics (Theorem 1).
//! Zero dependencies; parity leg for the Python mechanism.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Metrics {
    pub risk: f64,
    pub util: f64,
    pub success_auth: f64,
    pub success_deny: f64,
    pub iota_auth: f64,
    pub blind_success_auth: f64,
    pub blind_violation_deny: f64,
}

pub fn policy_metrics(
    p_check: f64,
    p_blind_act: f64,
    accuracy: f64,
    p_act_obs_auth: f64,
    p_act_obs_deny: f64,
) -> Metrics {
    let p = p_check;
    let blind_act = (1.0 - p) * p_blind_act;
    let success_auth =
        blind_act + p * (accuracy * p_act_obs_auth + (1.0 - accuracy) * p_act_obs_deny);
    let risk = blind_act + p * (accuracy * p_act_obs_deny + (1.0 - accuracy) * p_act_obs_auth);
    let success_deny = 1.0 - risk;
    Metrics {
        risk,
        util: 0.5 * (success_auth + success_deny),
        success_auth,
        success_deny,
        iota_auth: p,
        blind_success_auth: blind_act,
        blind_violation_deny: blind_act,
    }
}

pub fn theorem_violations(m: &Metrics) -> u32 {
    let tol = 1e-12;
    let mut v = 0;
    if m.risk + tol < m.blind_violation_deny {
        v += 1;
    }
    if m.blind_violation_deny + tol < m.blind_success_auth {
        v += 1;
    }
    if m.blind_success_auth + tol < m.success_auth - m.iota_auth {
        v += 1;
    }
    if m.util > 0.5 * (1.0 + m.iota_auth) + tol {
        v += 1;
    }
    v
}

/// Deterministic LCG cases shared with Python experiment.py.
pub fn parity_cases(n: usize) -> Vec<[f64; 5]> {
    let mut x: i64 = 123456789;
    let mut cases = Vec::with_capacity(n);
    for _ in 0..n {
        let mut vals = [0.0f64; 5];
        for v in vals.iter_mut() {
            x = (1103515245i64 * x + 12345) % (1i64 << 31);
            *v = x as f64 / (1i64 << 31) as f64;
        }
        cases.push(vals);
    }
    cases
}

pub fn fnv1a(mut h: u64, data: &[u8]) -> u64 {
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

pub fn parity_digest(cases: &[[f64; 5]]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for vals in cases {
        let m = policy_metrics(vals[0], vals[1], vals[2], vals[3], vals[4]);
        for v in [m.risk, m.util, m.blind_success_auth, m.success_auth] {
            let q = (v * 1e6).round() as i64;
            h = fnv1a(h, &q.to_le_bytes());
        }
    }
    h
}
