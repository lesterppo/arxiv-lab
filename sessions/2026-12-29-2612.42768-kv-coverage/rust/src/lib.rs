//! Zero-dependency Rust port of arXiv:2612.42768 ("Coverage, Not Ranking").
//! Matches `src/arxiv_lab/agent/kv_coverage.py` bit-for-bit on SplitMix64 and FNV-1a parity digest.

use std::f64::consts::PI;

pub const POLICIES: [&str; 7] = [
    "rotate",
    "oracle_dynamic",
    "random",
    "d_i_rotate",
    "entropy",
    "d_i",
    "oracle_static",
];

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

    pub fn next_normal(&mut self) -> f64 {
        let mut u1 = self.next_f64();
        if u1 < 1e-12 {
            u1 = 1e-12;
        }
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "bound must be positive");
        (self.next_u64() % (bound as u64)) as usize
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PolicyMetrics {
    pub policy: String,
    pub agreement: f64,
    pub mean_gap: f64,
    pub worst_gap: f64,
    pub gini: f64,
    pub budget_exact: bool,
}

pub fn gini_coefficient(values: &[f64]) -> f64 {
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    let total: f64 = values.iter().sum();
    if total <= 1e-15 {
        return 0.0;
    }
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut weighted = 0.0;
    let nf = n as f64;
    for (i, v) in s.iter().enumerate() {
        weighted += (2.0 * ((i + 1) as f64) - nf - 1.0) * v;
    }
    weighted / (nf * total)
}

pub fn simulate_cache_policy(
    policy: &str,
    n_entries: usize,
    horizon: usize,
    budget_k: usize,
    seed: u64,
    noise_scale: f64,
    alpha_staleness: f64,
    decay_rate: f64,
    adversarial: bool,
) -> PolicyMetrics {
    assert!(n_entries > 0 && horizon > 0);
    assert!(budget_k <= n_entries);

    let mut rng = SplitMix64::new(seed);
    let mut sensitivity = Vec::with_capacity(n_entries);
    for i in 0..n_entries {
        let u = rng.next_f64();
        if adversarial {
            sensitivity.push(if i % 5 == 0 { 2.2 } else { 0.75 });
        } else {
            sensitivity.push(0.6 + 0.8 * u);
        }
    }

    let mut dwell_proxy = Vec::with_capacity(n_entries);
    for _ in 0..n_entries {
        dwell_proxy.push(1.0 + 31.0 * rng.next_f64());
    }

    let mut true_final_drift = Vec::with_capacity(n_entries);
    let mut entropy_score = Vec::with_capacity(n_entries);
    let mut d_i_score = Vec::with_capacity(n_entries);
    for i in 0..n_entries {
        true_final_drift.push(0.6 * dwell_proxy[i] / 16.0 + 0.5 * sensitivity[i]);
    }
    for i in 0..n_entries {
        entropy_score.push(0.8 * dwell_proxy[i] / 16.0 + noise_scale * rng.next_normal());
    }
    for i in 0..n_entries {
        d_i_score.push(0.35 * (4.0 - rng.next_normal().abs()) + 0.4 * sensitivity[i]);
    }

    let mut static_order: Vec<usize> = (0..n_entries).collect();
    match policy {
        "entropy" => static_order.sort_by(|&a, &b| {
            entropy_score[b]
                .partial_cmp(&entropy_score[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        }),
        "d_i" => static_order.sort_by(|&a, &b| {
            d_i_score[b]
                .partial_cmp(&d_i_score[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        }),
        "oracle_static" => static_order.sort_by(|&a, &b| {
            true_final_drift[b]
                .partial_cmp(&true_final_drift[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        }),
        _ => {}
    }

    let mut ages: Vec<usize> = vec![0; n_entries];
    let mut max_gap_entry: Vec<usize> = vec![0; n_entries];
    let mut rotate_cursor: usize = 0;
    let mut agreement_sum = 0.0;
    let mut agreement_weight = 0.0;
    let mut budget_exact = true;

    for _t in 0..horizon {
        for a in ages.iter_mut() {
            *a += 1;
        }

        let selected: Vec<usize> = if budget_k == 0 {
            Vec::new()
        } else if budget_k == n_entries {
            (0..n_entries).collect()
        } else {
            match policy {
                "entropy" | "d_i" | "oracle_static" => static_order[..budget_k].to_vec(),
                "rotate" => {
                    let s: Vec<usize> = (0..budget_k)
                        .map(|j| (rotate_cursor + j) % n_entries)
                        .collect();
                    rotate_cursor = (rotate_cursor + budget_k) % n_entries;
                    s
                }
                "random" => {
                    let mut pool: Vec<usize> = (0..n_entries).collect();
                    for j in 0..budget_k {
                        let r = j + rng.next_usize(n_entries - j);
                        pool.swap(j, r);
                    }
                    pool[..budget_k].to_vec()
                }
                "d_i_rotate" => {
                    let mut scored: Vec<(f64, usize)> = (0..n_entries)
                        .map(|i| {
                            let s = (ages[i] as f64)
                                + alpha_staleness * ((n_entries as f64) * 0.65) * (d_i_score[i] / 2.5);
                            (s, i)
                        })
                        .collect();
                    scored.sort_by(|a, b| {
                        b.0.partial_cmp(&a.0)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.1.cmp(&b.1))
                    });
                    scored.into_iter().take(budget_k).map(|x| x.1).collect()
                }
                "oracle_dynamic" => {
                    let mut scored: Vec<(f64, usize)> = (0..n_entries)
                        .map(|i| {
                            let s = sensitivity[i] * (1.0 - (-decay_rate * (ages[i] as f64)).exp());
                            (s, i)
                        })
                        .collect();
                    scored.sort_by(|a, b| {
                        b.0.partial_cmp(&a.0)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.1.cmp(&b.1))
                    });
                    scored.into_iter().take(budget_k).map(|x| x.1).collect()
                }
                _ => panic!("Unknown policy: {}", policy),
            }
        };

        if selected.len() != budget_k {
            budget_exact = false;
        }
        for idx in selected {
            if ages[idx] > max_gap_entry[idx] {
                max_gap_entry[idx] = ages[idx];
            }
            ages[idx] = 0;
        }

        for i in 0..n_entries {
            let w = sensitivity[i];
            agreement_sum += w * (-decay_rate * (ages[i] as f64)).exp();
            agreement_weight += w;
        }
    }

    for i in 0..n_entries {
        if ages[i] > max_gap_entry[i] {
            max_gap_entry[i] = ages[i];
        }
    }

    let gap_f: Vec<f64> = max_gap_entry.iter().map(|&g| g as f64).collect();
    let mean_gap = gap_f.iter().sum::<f64>() / (n_entries as f64);
    let worst_gap = gap_f.iter().cloned().fold(0.0_f64, f64::max);
    let gini = gini_coefficient(&gap_f);
    let agreement = if agreement_weight > 0.0 {
        agreement_sum / agreement_weight
    } else {
        0.0
    };

    PolicyMetrics {
        policy: policy.to_string(),
        agreement,
        mean_gap,
        worst_gap,
        gini,
        budget_exact,
    }
}

pub fn fnv1a_64_update(mut h: u64, data: &[u8]) -> u64 {
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01B3);
    }
    h
}

pub fn parity_digest(n_cases: usize, base_seed: u64) -> String {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for idx in 0..n_cases {
        let mut rng = SplitMix64::new(base_seed.wrapping_add((idx as u64) * 1009));
        let n_entries = 8 + rng.next_usize(25);
        let horizon = 16 + rng.next_usize(49);
        let budget_k = 1 + rng.next_usize(n_entries - 1);
        let pol = POLICIES[idx % POLICIES.len()];
        let m = simulate_cache_policy(
            pol,
            n_entries,
            horizon,
            budget_k,
            base_seed.wrapping_add((idx as u64) * 31),
            0.4,
            0.65,
            0.35,
            false,
        );
        let a_q = (m.agreement * 1_000_000.0).round_ties_even() as i64;
        let mg_q = (m.mean_gap * 1_000.0).round_ties_even() as i64;
        let wg_q = (m.worst_gap * 1_000.0).round_ties_even() as i64;
        let g_q = (m.gini * 1_000_000.0).round_ties_even() as i64;
        let be = if m.budget_exact { 1 } else { 0 };
        let line = format!("{idx}:{pol}:{a_q}:{mg_q}:{wg_q}:{g_q}:{be}\n");
        h = fnv1a_64_update(h, line.as_bytes());
    }
    format!("{h:016x}")
}

pub struct SoakReport {
    pub n_cases: usize,
    pub budget_failures: usize,
    pub static_starve_failures: usize,
    pub rotate_bound_failures: usize,
    pub gini_order_failures: usize,
}

pub fn run_soak(n_cases: usize, seed: u64) -> SoakReport {
    let mut rng = SplitMix64::new(seed);
    let mut budget_failures = 0usize;
    let mut static_starve_failures = 0usize;
    let mut rotate_bound_failures = 0usize;
    let mut gini_order_failures = 0usize;

    for i in 0..n_cases {
        let n_entries = 4 + rng.next_usize(29);
        let horizon = 8 + rng.next_usize(57);
        let budget_k = 1 + rng.next_usize(n_entries - 1);
        let cseed = seed.wrapping_add((i as u64) * 17);

        let m_rot = simulate_cache_policy("rotate", n_entries, horizon, budget_k, cseed, 0.4, 0.65, 0.35, false);
        let m_sta = simulate_cache_policy("oracle_static", n_entries, horizon, budget_k, cseed, 0.4, 0.65, 0.35, false);

        if !(m_rot.budget_exact && m_sta.budget_exact) {
            budget_failures += 1;
        }
        if (m_sta.worst_gap - (horizon as f64)).abs() > 1e-9 {
            static_starve_failures += 1;
        }
        let rot_bound = ((n_entries + budget_k - 1) / budget_k) as f64;
        if m_rot.worst_gap > rot_bound + 1e-9 {
            rotate_bound_failures += 1;
        }
        if m_rot.gini > m_sta.gini + 1e-9 {
            gini_order_failures += 1;
        }
    }

    SoakReport {
        n_cases,
        budget_failures,
        static_starve_failures,
        rotate_bound_failures,
        gini_order_failures,
    }
}
