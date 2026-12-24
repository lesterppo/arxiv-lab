//! DESA delivered-energy spectral allocation (arXiv:2612.39741), Rust leg.
//!
//! Allocation core only: alpha_i = e_i / sum e (Eq. 2),
//! u_i = e_i^{1-beta} (Eq. 3), t* = CLAMPRENORM(u, phi_i alpha_i)
//! (Eqs. 5-6, Algorithm 2), block rescaling rho_i = sqrt(t_i / e_i)
//! (Eq. 7) and global renormalisation. Shares computed in shifted
//! log domain, matching the Python implementation.

#[derive(Debug, Clone, PartialEq)]
pub struct Allocation {
    pub alpha: Vec<f64>,
    pub shares: Vec<f64>,
    pub t: Vec<f64>,
    pub mass: f64,
    pub iterations: usize,
    pub clamped: Vec<usize>,
}

fn validate(e: &[f64], beta: f64, phi: &[f64]) -> Result<(), String> {
    if e.is_empty() {
        return Err("e must be non-empty".into());
    }
    if e.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err("every e_i must be finite and > 0".into());
    }
    if !beta.is_finite() || beta < 0.0 {
        return Err("beta must be finite and >= 0".into());
    }
    if phi.len() != e.len() {
        return Err("phi length must match e".into());
    }
    if phi.iter().any(|p| !p.is_finite() || *p < 0.0 || *p >= 1.0) {
        return Err("every phi_i must be in [0, 1)".into());
    }
    Ok(())
}

/// Algorithm 2 (CLAMPRENORM). Returns (t, iterations, clamped).
pub fn clamp_renorm(u: &[f64], floorfrac: &[f64]) -> Result<(Vec<f64>, usize, Vec<usize>), String> {
    if u.is_empty() || u.len() != floorfrac.len() {
        return Err("length mismatch or empty".into());
    }
    if u.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err("every u_i must be finite and > 0".into());
    }
    if floorfrac.iter().any(|f| !f.is_finite() || *f < 0.0 || *f >= 1.0) {
        return Err("floorfrac_i must be in [0, 1)".into());
    }
    if floorfrac.iter().sum::<f64>() >= 1.0 {
        return Err("sum floorfrac must be < 1".into());
    }
    let n = u.len();
    let mass: f64 = u.iter().sum();
    let floors: Vec<f64> = floorfrac.iter().map(|f| f * mass).collect();
    let mut t = u.to_vec();
    let mut active = vec![true; n];
    let mut clamped = Vec::new();
    let mut iterations = 0usize;
    loop {
        iterations += 1;
        let viol: Vec<usize> = (0..n).filter(|&i| active[i] && t[i] < floors[i]).collect();
        if viol.is_empty() {
            break;
        }
        for &i in &viol {
            t[i] = floors[i];
            active[i] = false;
            clamped.push(i);
        }
        if !active.iter().any(|a| *a) {
            break;
        }
        let remaining = mass - (0..n).filter(|&i| !active[i]).map(|i| t[i]).sum::<f64>();
        let z: f64 = (0..n).filter(|&i| active[i]).map(|i| u[i]).sum();
        for i in 0..n {
            if active[i] {
                t[i] = remaining * u[i] / z;
            }
        }
        if iterations > n + 1 {
            return Err("failed to terminate".into());
        }
    }
    clamped.sort_unstable();
    Ok((t, iterations, clamped))
}

/// DESA expert-level allocation (Eqs. 2, 3, 5, 6).
pub fn allocate(e: &[f64], beta: f64, phi: &[f64]) -> Result<Allocation, String> {
    validate(e, beta, phi)?;
    let total: f64 = e.iter().sum();
    let alpha: Vec<f64> = e.iter().map(|x| x / total).collect();
    let floorfrac: Vec<f64> = phi.iter().zip(&alpha).map(|(p, a)| p * a).collect();
    if floorfrac.iter().sum::<f64>() >= 1.0 {
        return Err("sum phi_i alpha_i must be < 1".into());
    }
    let logu: Vec<f64> = e.iter().map(|x| (1.0 - beta) * x.ln()).collect();
    let shift = logu.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let u_scaled: Vec<f64> = logu.iter().map(|x| (x - shift).exp()).collect();
    let (t_scaled, iterations, clamped) = clamp_renorm(&u_scaled, &floorfrac)?;
    let mass_scaled: f64 = u_scaled.iter().sum();
    let shares: Vec<f64> = t_scaled.iter().map(|x| x / mass_scaled).collect();
    let (mass, t) = if shift < 700.0 {
        let mass = shift.exp() * mass_scaled;
        (mass, shares.iter().map(|s| s * mass).collect())
    } else {
        (f64::INFINITY, t_scaled)
    };
    Ok(Allocation { alpha, shares, t, mass, iterations, clamped })
}

/// Eq. 7 block rescaling + renormalisation. Returns (s_alloc, gamma, rho).
pub fn rescale_blocks(
    s: &[f64],
    blocks: &[usize],
    t: &[f64],
    e: &[f64],
) -> Result<(Vec<f64>, f64, Vec<f64>), String> {
    if s.is_empty() || s.len() != blocks.len() || t.len() != e.len() || e.is_empty() {
        return Err("length mismatch or empty".into());
    }
    if s.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err("singular values must be >= 0".into());
    }
    if e.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err("every e_i must be > 0".into());
    }
    if t.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err("every t_i must be >= 0".into());
    }
    if blocks.iter().any(|b| *b >= e.len()) {
        return Err("block index out of range".into());
    }
    let rho: Vec<f64> = t.iter().zip(e).map(|(ti, ei)| (ti / ei).sqrt()).collect();
    let pre: Vec<f64> = s.iter().zip(blocks).map(|(x, b)| rho[*b] * x).collect();
    let norm_s = s.iter().map(|x| x * x).sum::<f64>().sqrt();
    let norm_pre = pre.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm_pre == 0.0 {
        return Err("zero allocated norm".into());
    }
    let gamma = norm_s / norm_pre;
    Ok((pre.iter().map(|x| gamma * x).collect(), gamma, rho))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0f64).max(b.abs())
    }

    #[test]
    fn beta0_recovers_tsv() {
        let e = [7.02, 1.0, 2.0, 0.5, 3.0];
        let a = allocate(&e, 0.0, &[0.0; 5]).unwrap();
        for i in 0..5 {
            assert!(close(a.t[i], e[i], 1e-12));
            assert!(close(a.shares[i], a.alpha[i], 1e-12));
        }
    }

    #[test]
    fn beta1_uniform() {
        let a = allocate(&[100.0, 1.0, 0.01], 1.0, &[0.0; 3]).unwrap();
        assert!(a.shares.iter().all(|s| close(*s, 1.0 / 3.0, 1e-12)));
    }

    #[test]
    fn beta_above1_reverses_order() {
        let a = allocate(&[100.0, 10.0, 1.0], 1.5, &[0.0; 3]).unwrap();
        assert!(a.shares[0] < a.shares[1] && a.shares[1] < a.shares[2]);
    }

    #[test]
    fn floor_binds_and_holds() {
        // paper-style: beta=1.5, floor 0.886 on the largest expert
        let e = [39.62, 20.0, 15.0, 20.87, 4.51];
        let mut phi = [0.0; 5];
        phi[0] = 0.886;
        let a = allocate(&e, 1.5, &phi).unwrap();
        assert!(a.shares[0] >= 0.886 * a.alpha[0] - 1e-15);
        assert!(close(a.shares.iter().sum(), 1.0, 1e-12));
        assert!(a.iterations <= 5);
    }

    #[test]
    fn clamp_renorm_kkt_form() {
        let u = [0.01, 1.0, 2.0, 0.5];
        let ff = [0.4, 0.0, 0.1, 0.0];
        let (t, iters, clamped) = clamp_renorm(&u, &ff).unwrap();
        let mass: f64 = u.iter().sum();
        assert!(close(t.iter().sum(), mass, 1e-12));
        for i in 0..4 {
            assert!(t[i] >= ff[i] * mass - 1e-12);
        }
        let ratios: Vec<f64> = (0..4)
            .filter(|i| !clamped.contains(i))
            .map(|i| t[i] / u[i])
            .collect();
        assert!(ratios.iter().all(|r| close(*r, ratios[0], 1e-12)));
        assert!(iters <= 4);
    }

    #[test]
    fn rescale_restores_norm_and_shares() {
        let s = [3.0, 1.0, 2.0, 0.5];
        let blocks = [0usize, 0, 1, 1];
        let e = [10.0, 4.25];
        let t = [2.0, 6.0];
        let (alloc, gamma, _rho) = rescale_blocks(&s, &blocks, &t, &e).unwrap();
        let norm = alloc.iter().map(|x| x * x).sum::<f64>().sqrt();
        let norm_s = s.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(close(norm, norm_s, 1e-12));
        let block0 = alloc[0] * alloc[0] + alloc[1] * alloc[1];
        assert!(close(block0 / (norm * norm), 0.25, 1e-12)); // t0/(t0+t1)
        assert!(gamma > 0.0);
        // within-block ratio preserved
        assert!(close(alloc[0] / alloc[1], 3.0, 1e-12));
    }

    #[test]
    fn scale_invariance_of_shares() {
        let e = [5.0, 1.0, 9.0];
        let phi = [0.9, 0.0, 0.5];
        let a = allocate(&e, 2.5, &phi).unwrap();
        let scaled: Vec<f64> = e.iter().map(|x| x * 1e8).collect();
        let b = allocate(&scaled, 2.5, &phi).unwrap();
        for i in 0..3 {
            assert!(close(a.shares[i], b.shares[i], 1e-12));
        }
    }

    #[test]
    fn extreme_dynamic_range() {
        let e = [1e12, 1.0, 1e-12];
        let a = allocate(&e, 4.0, &[0.999, 0.0, 0.0]).unwrap();
        assert!(close(a.shares.iter().sum(), 1.0, 1e-12));
        assert!(a.shares[0] >= 0.999 * a.alpha[0] - 1e-15);
    }

    #[test]
    fn invalid_inputs_rejected() {
        assert!(allocate(&[], 1.0, &[]).is_err());
        assert!(allocate(&[1.0, 0.0], 1.0, &[0.0, 0.0]).is_err());
        assert!(allocate(&[1.0, -1.0], 1.0, &[0.0, 0.0]).is_err());
        assert!(allocate(&[1.0], -0.5, &[0.0]).is_err());
        assert!(allocate(&[1.0], 1.0, &[1.0]).is_err());
        assert!(allocate(&[1.0, 2.0], 1.0, &[0.0]).is_err());
        assert!(allocate(&[f64::NAN], 1.0, &[0.0]).is_err());
        assert!(clamp_renorm(&[1.0, 1.0], &[0.6, 0.6]).is_err());
        assert!(rescale_blocks(&[1.0], &[3], &[1.0], &[1.0]).is_err());
    }

    #[test]
    fn large_n_allocation() {
        let n = 100_000usize;
        let e: Vec<f64> = (0..n).map(|i| ((i % 977) as f64 + 1.0).ln().exp()).collect();
        let phi: Vec<f64> = (0..n).map(|i| if i % 10 == 0 { 0.9 } else { 0.0 }).collect();
        let a = allocate(&e, 1.5, &phi).unwrap();
        assert!(close(a.shares.iter().sum(), 1.0, 1e-9));
        for i in 0..n {
            assert!(a.shares[i] >= phi[i] * a.alpha[i] - 1e-15);
        }
        assert!(a.iterations <= n);
    }
}
