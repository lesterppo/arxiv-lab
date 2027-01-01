//! SeqPass port (arXiv 2612.50708): unbiased pass@k estimators.
//! Mirrors ../seqpass.py operation-for-operation for parity digest.

pub const HORIZON: usize = 16;

pub fn pass_at_k(p: f64, k: usize) -> f64 {
    // repeated multiplication, matching Python bit-for-bit
    let mut qk = 1.0f64;
    for _ in 0..k {
        qk *= 1.0 - p;
    }
    1.0 - qk
}

pub fn chen_estimator(n: usize, c: usize, k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    assert!(n >= k, "chen estimator needs n>=k");
    assert!(c <= n, "c outside [0,n]");
    if n - c < k {
        return 1.0;
    }
    let mut ratio = 1.0f64;
    for i in 0..k {
        ratio *= (n - c - i) as f64 / (n - i) as f64;
    }
    1.0 - ratio
}

pub fn indicator_estimator(t: Option<usize>, k: usize) -> f64 {
    match t {
        Some(t) if t <= k => 1.0,
        _ => 0.0,
    }
}

pub fn endpoint_coverage_ok(gammas: &[f64], horizon: usize, eps: f64) -> bool {
    if gammas.len() < horizon - 1 {
        return false;
    }
    gammas[..horizon - 1].iter().all(|g| *g > eps)
}

pub fn ipw_estimator(t: Option<usize>, k: usize, gammas: &[f64]) -> f64 {
    let t = match t {
        Some(t) if t <= k => t,
        _ => return 0.0,
    };
    let mut weight = 1.0f64;
    for s in 0..t - 1 {
        let g = gammas[s];
        assert!(g > 0.0, "endpoint coverage violated: gamma=0");
        weight /= g;
    }
    weight
}

pub fn variance_lower_bound(theta: f64, pi: f64) -> f64 {
    if pi <= 0.0 {
        return f64::INFINITY;
    }
    theta * theta * (1.0 / pi - 1.0)
}

pub fn fnv1a_digest(values: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for v in values {
        // floor(x+0.5) mirrors Python exactly; f64::round diverges
        // for large IPW weights where scaled value exceeds 2^52
        let q = (v * 1e12 + 0.5).floor() as i64;
        for byte in q.to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Deterministic LCG cases; identical generator to Python parity_cases.
pub fn parity_cases(n_cases: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut nxt = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state >> 11
    };
    let mut out = Vec::with_capacity(n_cases * 4);
    for _ in 0..n_cases {
        let n = 1 + (nxt() % 32) as usize;
        let c = (nxt() % (n as u64 + 1)) as usize;
        let k = 1 + (nxt() % n as u64) as usize;
        let t = 1 + (nxt() % 20) as usize;
        let gamma = 0.5 + (nxt() % 50) as f64 / 100.0;
        let p = (nxt() % 1000) as f64 / 1000.0;
        let gammas = [gamma; 20];
        out.push(chen_estimator(n, c, k));
        out.push(ipw_estimator(Some(t), k, &gammas));
        out.push(indicator_estimator(Some(t), k));
        out.push(pass_at_k(p, k));
    }
    out
}
