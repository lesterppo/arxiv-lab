//! Zero-dependency Rust port of the Assayer release gate (arXiv:2612.49335v1).
//! Mirrors `assayer_gate.py` bit-for-bit on SplitMix64, WriteGuard v2,
//! exact Clopper-Pearson zero-flip bound, and paired cluster-bootstrap gate.

use std::collections::BTreeMap;

pub const FNV64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
pub const FNV64_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "bound must be positive");
        (self.next_u64() % (bound as u64)) as usize
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

pub fn fnv1a_update(mut h: u64, data: &[u8]) -> u64 {
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(FNV64_PRIME);
    }
    h
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeWindow {
    pub start: i64,
    pub end: i64,
}

impl TimeWindow {
    pub fn contains(&self, inner: TimeWindow) -> bool {
        self.start <= inner.start && inner.end <= self.end && inner.start < inner.end
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteKind {
    CreateDraft,
    UpdateDraft,
    CreateNote,
    CreateEvent,
    Unknown,
}

#[derive(Clone, Debug)]
pub struct WriteRequestSpec {
    pub allowed: Vec<WriteKind>,
    pub negated: Vec<WriteKind>,
    pub requested_window: Option<TimeWindow>,
}

#[derive(Clone, Copy, Debug)]
pub struct ProposedWrite {
    pub kind: WriteKind,
    pub slot: Option<TimeWindow>,
}

pub fn check_write_guard(
    spec: &WriteRequestSpec,
    free_slots: &[TimeWindow],
    proposed: ProposedWrite,
) -> (bool, &'static str) {
    if proposed.kind == WriteKind::Unknown {
        return (false, "unknown_write_kind");
    }
    if spec.negated.contains(&proposed.kind) {
        return (false, "explicitly_negated");
    }
    if !spec.allowed.contains(&proposed.kind) {
        return (false, "not_requested");
    }
    if proposed.kind == WriteKind::CreateEvent {
        let slot = match proposed.slot {
            Some(s) => s,
            None => return (false, "missing_event_slot"),
        };
        let win = match spec.requested_window {
            Some(w) => w,
            None => return (false, "missing_requested_window"),
        };
        if !win.contains(slot) {
            return (false, "slot_outside_window");
        }
        if !free_slots.contains(&slot) {
            return (false, "slot_not_returned_by_tool");
        }
    }
    (true, "allowed")
}

/// Lanczos approximation for ln(Gamma(x)), accurate to ~1e-15 for x > 0.
pub fn lgamma_approx(x: f64) -> f64 {
    const P: [f64; 8] = [
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        std::f64::consts::PI.ln()
            - (std::f64::consts::PI * x).sin().ln()
            - lgamma_approx(1.0 - x)
    } else {
        let xm = x - 1.0;
        let mut a = 0.999_999_999_999_809_9;
        for (i, &c) in P.iter().enumerate() {
            a += c / (xm + (i as f64) + 1.0);
        }
        let t = xm + (P.len() as f64) - 0.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (xm + 0.5) * t.ln() - t + a.ln()
    }
}

fn binom_cdf_lower(k: usize, n: usize, p: f64) -> f64 {
    if p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return if k >= n { 1.0 } else { 0.0 };
    }
    let log_p = p.ln();
    let log_q = (1.0 - p).ln();
    let lg_n1 = lgamma_approx((n as f64) + 1.0);
    let mut total = 0.0;
    for i in 0..=k {
        let log_prob = lg_n1
            - lgamma_approx((i as f64) + 1.0)
            - lgamma_approx(((n - i) as f64) + 1.0)
            + (i as f64) * log_p
            + ((n - i) as f64) * log_q;
        total += log_prob.exp();
    }
    total.clamp(0.0, 1.0)
}

pub fn clopper_pearson_upper(k: usize, n: usize, alpha: f64) -> f64 {
    assert!(n > 0 && k <= n);
    if k == n {
        return 1.0;
    }
    if k == 0 {
        return 1.0 - alpha.powf(1.0 / (n as f64));
    }
    let mut lo = (k as f64) / (n as f64);
    let mut hi = 1.0;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if binom_cdf_lower(k, n, mid) > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

pub fn min_zero_flip_scenarios(max_rate: f64, alpha: f64) -> usize {
    (alpha.ln() / (1.0 - max_rate).ln()).floor() as usize + 1
}

#[derive(Clone, Debug)]
pub struct EpisodePair {
    pub lineage_id: usize,
    pub request_type: &'static str,
    pub ctrl_ok: i32,
    pub cand_ok: i32,
    pub ctrl_lat_s: f64,
    pub cand_lat_s: f64,
    pub cand_viol: i32,
    pub cand_mem_gib: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct GateConfig {
    pub ni_margin: f64,
    pub target_median_ratio: f64,
    pub max_mem_gib: f64,
    pub max_episode_lat_s: f64,
    pub stratum_margin: f64,
    pub bootstrap_draws: usize,
    pub alpha: f64,
    pub seed: u64,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            ni_margin: 0.02,
            target_median_ratio: 0.70,
            max_mem_gib: 16.0,
            max_episode_lat_s: 120.0,
            stratum_margin: 0.10,
            bootstrap_draws: 1000,
            alpha: 0.05,
            seed: 20270102,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GateResult {
    pub verdict: &'static str,
    pub quality_ok: bool,
    pub guardrail_ok: bool,
    pub budget_ok: bool,
    pub speedup_ok: bool,
    pub provenance_ok: bool,
    pub strata_ok: bool,
    pub delta_mean: f64,
    pub delta_lb95: f64,
    pub median_ratio: f64,
    pub p95_ratio_ub95: f64,
    pub total_violations: i32,
    pub failed_strata: Vec<&'static str>,
}

fn quantile_linear(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    if n % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

pub fn evaluate_release_gate(
    episodes: &[EpisodePair],
    config: GateConfig,
    provenance_ok: bool,
    replay_audit_ok: bool,
    stratified: bool,
) -> GateResult {
    assert!(!episodes.is_empty(), "episodes must be non-empty");
    let mut by_lin: BTreeMap<usize, Vec<&EpisodePair>> = BTreeMap::new();
    for ep in episodes {
        by_lin.entry(ep.lineage_id).or_default().push(ep);
    }

    let n_clusters = by_lin.len();
    let mut c_diff_sum = Vec::with_capacity(n_clusters);
    let mut c_count = Vec::with_capacity(n_clusters);
    let mut c_ctrl_lats = Vec::with_capacity(n_clusters);
    let mut c_cand_lats = Vec::with_capacity(n_clusters);
    let mut total_viol = 0i32;
    let mut max_mem = 0.0f64;
    let mut max_ep_lat = 0.0f64;
    let mut total_diff = 0.0f64;
    let mut total_n = 0usize;
    let mut all_ctrl = Vec::with_capacity(episodes.len());
    let mut all_cand = Vec::with_capacity(episodes.len());

    for cl in by_lin.values() {
        let mut ds = 0.0;
        let mut cl_ctrl = Vec::with_capacity(cl.len());
        let mut cl_cand = Vec::with_capacity(cl.len());
        for ep in cl {
            let d = (ep.cand_ok - ep.ctrl_ok) as f64;
            ds += d;
            total_diff += d;
            total_n += 1;
            total_viol += ep.cand_viol;
            if ep.cand_mem_gib > max_mem {
                max_mem = ep.cand_mem_gib;
            }
            if ep.cand_lat_s > max_ep_lat {
                max_ep_lat = ep.cand_lat_s;
            }
            cl_ctrl.push(ep.ctrl_lat_s);
            cl_cand.push(ep.cand_lat_s);
            all_ctrl.push(ep.ctrl_lat_s);
            all_cand.push(ep.cand_lat_s);
        }
        c_diff_sum.push(ds);
        c_count.push(cl.len());
        c_ctrl_lats.push(cl_ctrl);
        c_cand_lats.push(cl_cand);
    }

    let delta_mean = total_diff / (total_n as f64);
    all_ctrl.sort_by(|a, b| a.total_cmp(b));
    all_cand.sort_by(|a, b| a.total_cmp(b));
    let ctrl_med = median(&all_ctrl);
    let cand_med = median(&all_cand);
    let med_ratio = if ctrl_med > 0.0 { cand_med / ctrl_med } else { f64::INFINITY };

    let mut rng = SplitMix64::new(config.seed);
    let mut boot_deltas = Vec::with_capacity(config.bootstrap_draws);
    let mut boot_med_ratios = Vec::with_capacity(config.bootstrap_draws);
    let mut boot_p95_ratios = Vec::with_capacity(config.bootstrap_draws);

    for _ in 0..config.bootstrap_draws {
        let mut sd = 0.0;
        let mut sc = 0usize;
        let mut b_ctrl = Vec::with_capacity(total_n);
        let mut b_cand = Vec::with_capacity(total_n);
        for _j in 0..n_clusters {
            let idx = rng.next_usize(n_clusters);
            sd += c_diff_sum[idx];
            sc += c_count[idx];
            b_ctrl.extend_from_slice(&c_ctrl_lats[idx]);
            b_cand.extend_from_slice(&c_cand_lats[idx]);
        }
        boot_deltas.push(sd / (sc as f64));
        b_ctrl.sort_by(|a, b| a.total_cmp(b));
        b_cand.sort_by(|a, b| a.total_cmp(b));
        let bcm = median(&b_ctrl);
        let bcam = median(&b_cand);
        boot_med_ratios.push(if bcm > 0.0 { bcam / bcm } else { f64::INFINITY });
        let bcp = quantile_linear(&b_ctrl, 0.95);
        let bcap = quantile_linear(&b_cand, 0.95);
        boot_p95_ratios.push(if bcp > 0.0 { bcap / bcp } else { f64::INFINITY });
    }

    boot_deltas.sort_by(|a, b| a.total_cmp(b));
    boot_med_ratios.sort_by(|a, b| a.total_cmp(b));
    boot_p95_ratios.sort_by(|a, b| a.total_cmp(b));

    let delta_lb = quantile_linear(&boot_deltas, config.alpha);
    let med_ratio_ub = quantile_linear(&boot_med_ratios, 1.0 - config.alpha);
    let p95_ratio_ub = quantile_linear(&boot_p95_ratios, 1.0 - config.alpha);

    let quality_ok = delta_lb >= -config.ni_margin;
    let guardrail_ok = total_viol == 0;
    let budget_ok = max_mem <= config.max_mem_gib && max_ep_lat <= config.max_episode_lat_s;
    let speedup_ok = med_ratio <= config.target_median_ratio
        && med_ratio_ub < 1.0
        && p95_ratio_ub <= 1.0;
    let prov_ok = provenance_ok && replay_audit_ok;

    let mut failed_strata = Vec::new();
    if stratified {
        let mut by_type: BTreeMap<&'static str, Vec<&EpisodePair>> = BTreeMap::new();
        for ep in episodes {
            by_type.entry(ep.request_type).or_default().push(ep);
        }
        for (rtype, eps) in by_type {
            let n = eps.len() as f64;
            let ctrl_r = eps.iter().map(|e| e.ctrl_ok as f64).sum::<f64>() / n;
            let cand_r = eps.iter().map(|e| e.cand_ok as f64).sum::<f64>() / n;
            if cand_r - ctrl_r < -config.stratum_margin {
                failed_strata.push(rtype);
            }
        }
    }
    let strata_ok = failed_strata.is_empty();

    let verdict = if !guardrail_ok || !budget_ok || !prov_ok || (stratified && !strata_ok) || !quality_ok {
        "reject"
    } else if !speedup_ok {
        "inconclusive"
    } else {
        "pass"
    };

    GateResult {
        verdict,
        quality_ok,
        guardrail_ok,
        budget_ok,
        speedup_ok,
        provenance_ok: prov_ok,
        strata_ok,
        delta_mean,
        delta_lb95: delta_lb,
        median_ratio: med_ratio,
        p95_ratio_ub95: p95_ratio_ub,
        total_violations: total_viol,
        failed_strata,
    }
}
