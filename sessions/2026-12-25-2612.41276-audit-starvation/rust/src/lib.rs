//! Zero-dependency Rust implementation of the robust audit allocation LP
//! from arXiv:2612.41276 ("Audit Starvation: When Budget-Constrained Oversight
//! of LLM Agents Neglects Violation Types, and What Fixes It").

#[derive(Clone, Debug)]
pub struct LpSolution {
    pub pi: Vec<f64>,
    pub z_opt: f64,
    pub obj_opt: f64,
    pub audit_rate: f64,
    pub fractional_strata: usize,
    pub spread: f64,
}

/// 64-bit SplitMix64 PRNG (exact match with Python experiment.py).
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
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// 64-bit FNV-1a hasher.
#[derive(Clone, Debug)]
pub struct Fnv1a64 {
    hash: u64,
}

impl Fnv1a64 {
    pub fn new() -> Self {
        Self {
            hash: 0xCBF2_9CE4_8422_2325,
        }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.hash ^= b as u64;
            self.hash = self.hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }

    pub fn finish(&self) -> u64 {
        self.hash
    }
}

impl Default for Fnv1a64 {
    fn default() -> Self {
        Self::new()
    }
}

pub fn tv_distance(p: &[f64], q: &[f64]) -> f64 {
    0.5 * p
        .iter()
        .zip(q.iter())
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
}

/// Exact top-budget ranking policy with equal tie splitting.
pub fn rank_policy(scores: &[f64], masses: &[f64], budget: f64) -> Vec<f64> {
    let k = masses.len();
    if budget <= 0.0 {
        return vec![0.0; k];
    }
    if budget >= 1.0 {
        return vec![1.0; k];
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });

    let mut pi = vec![0.0; k];
    let mut remaining = budget;
    let mut pos = 0;
    let tie_tol = 1e-12;
    while pos < k && remaining > 1e-15 {
        let s_val = scores[order[pos]];
        let mut group = vec![order[pos]];
        pos += 1;
        while pos < k && (scores[order[pos]] - s_val).abs() <= tie_tol {
            group.push(order[pos]);
            pos += 1;
        }
        let g_mass: f64 = group.iter().map(|&idx| masses[idx]).sum();
        if g_mass <= 0.0 {
            continue;
        }
        if g_mass <= remaining + 1e-15 {
            for &idx in &group {
                pi[idx] = 1.0;
            }
            remaining -= g_mass;
        } else {
            let frac = (remaining / g_mass).clamp(0.0, 1.0);
            for &idx in &group {
                pi[idx] = frac;
            }
            remaining = 0.0;
        }
    }
    pi
}

/// Exact simplex solver with Bland's anti-cycling rule for Eq. 2 of arXiv:2612.41276.
pub fn solve_robust_lp(
    f_types: &[Vec<f64>],
    weights: &[f64],
    masses: &[f64],
    budget: f64,
    rho: f64,
    kappa: f64,
) -> LpSolution {
    let t_count = f_types.len();
    let k_count = masses.len();
    let tol = 1e-11;
    let max_iter = 20_000;

    if budget <= 0.0 {
        return LpSolution {
            pi: vec![0.0; k_count],
            z_opt: 0.0,
            obj_opt: 0.0,
            audit_rate: 0.0,
            fractional_strata: 0,
            spread: 0.0,
        };
    }
    if budget >= 1.0 {
        let ones = vec![1.0; k_count];
        let z_val = f_types
            .iter()
            .map(|r| r.iter().sum::<f64>())
            .fold(f64::INFINITY, f64::min);
        let ov: f64 = f_types
            .iter()
            .enumerate()
            .map(|(t, r)| weights[t] * r.iter().sum::<f64>())
            .sum();
        return LpSolution {
            pi: ones,
            z_opt: z_val,
            obj_opt: (1.0 - rho) * ov + rho * z_val,
            audit_rate: masses.iter().sum(),
            fractional_strata: 0,
            spread: 0.0,
        };
    }

    let use_spread = kappa > 0.0;
    let n_dec = k_count + 1 + if use_spread { 2 } else { 0 };
    let idx_z = k_count;
    let idx_u = k_count + 1;
    let idx_l = k_count + 2;

    let m = t_count + 1 + if use_spread { 2 * k_count + 1 } else { k_count };
    let n_tot = n_dec + m;
    let stride = n_tot + 1;

    let mut tab = vec![0.0; (m + 1) * stride];
    let mut row_idx = 0usize;

    // 1) z - sum_k F_{tk} pi_k <= 0
    for r in f_types.iter() {
        let base = row_idx * stride;
        for j in 0..k_count {
            tab[base + j] = -r[j];
        }
        tab[base + idx_z] = 1.0;
        tab[base + n_dec + row_idx] = 1.0;
        tab[base + n_tot] = 0.0;
        row_idx += 1;
    }

    // 2) sum_k n_k pi_k <= B
    {
        let base = row_idx * stride;
        for j in 0..k_count {
            tab[base + j] = masses[j];
        }
        tab[base + n_dec + row_idx] = 1.0;
        tab[base + n_tot] = budget;
        row_idx += 1;
    }

    // 3) bounds on pi_k
    if use_spread {
        for j in 0..k_count {
            let base1 = row_idx * stride;
            tab[base1 + j] = 1.0;
            tab[base1 + idx_u] = -1.0;
            tab[base1 + n_dec + row_idx] = 1.0;
            tab[base1 + n_tot] = 0.0;
            row_idx += 1;

            let base2 = row_idx * stride;
            tab[base2 + j] = -1.0;
            tab[base2 + idx_l] = 1.0;
            tab[base2 + n_dec + row_idx] = 1.0;
            tab[base2 + n_tot] = 0.0;
            row_idx += 1;
        }
        let base_u = row_idx * stride;
        tab[base_u + idx_u] = 1.0;
        tab[base_u + n_dec + row_idx] = 1.0;
        tab[base_u + n_tot] = 1.0;
    } else {
        for j in 0..k_count {
            let base = row_idx * stride;
            tab[base + j] = 1.0;
            tab[base + n_dec + row_idx] = 1.0;
            tab[base + n_tot] = 1.0;
            row_idx += 1;
        }
    }

    // Objective row
    let obj_base = m * stride;
    if rho < 1.0 {
        let one_minus = 1.0 - rho;
        for j in 0..k_count {
            let w_sum: f64 = (0..t_count).map(|t| weights[t] * f_types[t][j]).sum();
            tab[obj_base + j] = -(one_minus * w_sum);
        }
    }
    tab[obj_base + idx_z] = -rho;
    if use_spread {
        tab[obj_base + idx_u] = kappa;
        tab[obj_base + idx_l] = -kappa;
    }

    let mut basis: Vec<usize> = (0..m).map(|i| n_dec + i).collect();

    for _ in 0..max_iter {
        let mut enter: Option<usize> = None;
        for j in 0..n_tot {
            if tab[obj_base + j] < -tol {
                enter = Some(j);
                break;
            }
        }
        let enter = match enter {
            Some(c) => c,
            None => break,
        };

        let mut leave: Option<usize> = None;
        let mut best_ratio = 0.0;
        for i in 0..m {
            let a_ie = tab[i * stride + enter];
            if a_ie > tol {
                let mut ratio = tab[i * stride + n_tot] / a_ie;
                if ratio < 0.0 {
                    ratio = 0.0;
                }
                let replace = match leave {
                    None => true,
                    Some(l) => {
                        ratio < best_ratio - tol
                            || ((ratio - best_ratio).abs() <= tol && basis[i] < basis[l])
                    }
                };
                if replace {
                    leave = Some(i);
                    best_ratio = ratio;
                }
            }
        }
        let leave = leave.expect("LP unbounded (unexpected for bounded audit LP)");

        let piv_base = leave * stride;
        let inv_piv = 1.0 / tab[piv_base + enter];
        for j in 0..stride {
            tab[piv_base + j] *= inv_piv;
        }
        tab[piv_base + enter] = 1.0;

        for i in 0..=m {
            if i == leave {
                continue;
            }
            let r_base = i * stride;
            let factor = tab[r_base + enter];
            if factor != 0.0 {
                for j in 0..stride {
                    let pv = tab[piv_base + j];
                    tab[r_base + j] -= factor * pv;
                }
                tab[r_base + enter] = 0.0;
            }
        }
        basis[leave] = enter;
    }

    let mut sol = vec![0.0; n_dec];
    for i in 0..m {
        let bv = basis[i];
        if bv < n_dec {
            let val = tab[i * stride + n_tot];
            sol[bv] = if val < 0.0 { 0.0 } else { val };
        }
    }

    let pi: Vec<f64> = (0..k_count).map(|j| sol[j].clamp(0.0, 1.0)).collect();
    let z_opt = f_types
        .iter()
        .map(|r| r.iter().zip(pi.iter()).map(|(a, b)| a * b).sum::<f64>())
        .fold(f64::INFINITY, f64::min);
    let audit_rate: f64 = masses.iter().zip(pi.iter()).map(|(a, b)| a * b).sum();
    let fractional_strata = pi.iter().filter(|&&p| p > 1e-7 && p < 1.0 - 1e-7).count();
    let p_min = pi.iter().cloned().fold(f64::INFINITY, f64::min);
    let p_max = pi.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    LpSolution {
        pi,
        z_opt,
        obj_opt: tab[obj_base + n_tot],
        audit_rate,
        fractional_strata,
        spread: p_max - p_min,
    }
}

/// Shared SplitMix64 parity digest across `n_cases` problems (matches Python experiment.py).
pub fn compute_parity_digest(n_cases: usize, seed: u64) -> String {
    let mut rng = SplitMix64::new(seed);
    let mut h = Fnv1a64::new();

    for _ in 0..n_cases {
        let t_count = (2 + (rng.next_u64() % 3)) as usize;
        let k_count = (6 + (rng.next_u64() % 10)) as usize;
        let mut f_types = Vec::with_capacity(t_count);
        for _ in 0..t_count {
            let mut raw = Vec::with_capacity(k_count);
            for _ in 0..k_count {
                raw.push(rng.next_f64() + 0.02);
            }
            let s: f64 = raw.iter().sum();
            for v in &mut raw {
                *v /= s;
            }
            f_types.push(raw);
        }
        let mut masses = Vec::with_capacity(k_count);
        for _ in 0..k_count {
            masses.push(rng.next_f64() + 0.05);
        }
        let sm: f64 = masses.iter().sum();
        for v in &mut masses {
            *v /= sm;
        }
        let weights = vec![1.0 / (t_count as f64); t_count];
        let budget = 0.05 + 0.50 * rng.next_f64();

        let sol = solve_robust_lp(&f_types, &weights, &masses, budget, 1.0, 0.0);
        let q_z = (sol.z_opt * 1_000_000.0).round() as i64;
        let q_rate = (sol.audit_rate * 1_000_000.0).round() as i64;
        let q_p0 = (sol.pi[0] * 1_000_000.0).round() as i64;
        let q_plast = (*sol.pi.last().unwrap() * 1_000_000.0).round() as i64;

        h.update(&q_z.to_le_bytes());
        h.update(&q_rate.to_le_bytes());
        h.update(&q_p0.to_le_bytes());
        h.update(&q_plast.to_le_bytes());
    }

    format!("{:016x}", h.finish())
}
