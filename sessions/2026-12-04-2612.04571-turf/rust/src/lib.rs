//! Rust port of the TURF mechanism from `lesterppo/arxiv-lab`
//! (arXiv:2612.04571): outcome-grounded uncertainty quantification for
//! tool-interacting LLM agents -- dispersion across observable execution
//! outcomes fused with semantic disagreement among final responses, plus
//! the Bayesian adaptive stopping rule. Pure std, no external crates,
//! no network, no model calls.
//!
//! Ported 1:1 from `src/arxiv_lab/agent/turf.py`, including the
//! deterministic SplitMix64 stream (identical u64 arithmetic) and the
//! Acklam inverse-normal CDF, so the simulated rollout world reproduces
//! bit-for-bit. See README.md for the deliberate divergences (float
//! tolerance on the beta function: Rust std has no `lgamma`, so a
//! Lanczos approximation is used where Python calls C `lgamma`).

use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------- RNG
const MASK64: u64 = u64::MAX;

/// One SplitMix64 step. Returns (new_state, uniform in [0, 1)).
pub fn splitmix64(state: u64) -> (u64, f64) {
    let state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    (state, ((z >> 11) as f64) * (1.0 / (1u64 << 53) as f64))
}

fn norm_ppf(p: f64) -> f64 {
    // Acklam's inverse normal CDF approximation (absolute error < 1.2e-9).
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const PLOW: f64 = 0.02425;
    const PHIGH: f64 = 1.0 - PLOW;
    if p < PLOW {
        let q = (-2.0 * p.ln()).sqrt();
        return (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    }
    if p <= PHIGH {
        let q = p - 0.5;
        let r = q * q;
        return (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0);
    }
    let q = (-2.0 * (1.0 - p).ln()).sqrt();
    -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
        / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
}

/// Deterministic SplitMix64 stream (state is a single u64).
#[derive(Clone, Debug)]
pub struct Rng {
    pub state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { state: seed & MASK64 }
    }

    pub fn uniform(&mut self) -> f64 {
        let (s, u) = splitmix64(self.state);
        self.state = s;
        u
    }

    pub fn normal(&mut self, mu: f64, sigma: f64) -> f64 {
        let u = self.uniform().clamp(1e-12, 1.0 - 1e-12);
        mu + sigma * norm_ppf(u)
    }

    pub fn choice_idx(&mut self, len: usize) -> usize {
        ((self.uniform() * len as f64) as usize) % len
    }

    pub fn bernoulli(&mut self, p: f64) -> bool {
        self.uniform() < p
    }
}

// ---------------------------------------------------------------- signals
/// Fraction of items equal to the modal value (1.0 if all identical,
/// 0.0 for empty input).
pub fn modal_share<T: Eq + std::hash::Hash>(items: &[T]) -> f64 {
    if items.is_empty() {
        return 0.0;
    }
    let mut counts: HashMap<&T, usize> = HashMap::new();
    for it in items {
        *counts.entry(it).or_insert(0) += 1;
    }
    *counts.values().max().unwrap() as f64 / items.len() as f64
}

/// Dispersion across observable execution outcomes: 1 - modal share.
pub fn outcome_dispersion<T: Eq + std::hash::Hash>(outcomes: &[T]) -> f64 {
    if outcomes.is_empty() {
        return 0.0;
    }
    1.0 - modal_share(outcomes)
}

/// Normalized Shannon entropy of the outcome distribution (0..1).
/// Counts are summed in first-appearance order (matching Python's dict
/// insertion order) so the float result is deterministic; the ratio is
/// clamped to [0, 1] (it can exceed 1 by 1 ulp from rounding).
pub fn entropy_dispersion<T: Eq + std::hash::Hash>(outcomes: &[T]) -> f64 {
    if outcomes.is_empty() {
        return 0.0;
    }
    let n = outcomes.len() as f64;
    // first-appearance-ordered counts (deterministic summation order)
    let mut seen: Vec<&T> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    for it in outcomes {
        match seen.iter().position(|s| *s == it) {
            Some(idx) => counts[idx] += 1,
            None => {
                seen.push(it);
                counts.push(1);
            }
        }
    }
    let ent: f64 = counts
        .iter()
        .map(|&c| {
            let p = c as f64 / n;
            -p * p.ln()
        })
        .sum();
    let max_ent = if outcomes.len() > 1 {
        (outcomes.len() as f64).ln()
    } else {
        1.0
    };
    if max_ent > 0.0 {
        (ent / max_ent).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn tokens(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split_whitespace()
        .map(|s| s.to_string())
        .collect()
}

/// Jaccard similarity of two token sets (1.0 if identical).
pub fn jaccard(a: &[String], b: &[String]) -> f64 {
    let sa: HashSet<&String> = a.iter().collect();
    let sb: HashSet<&String> = b.iter().collect();
    if sa.is_empty() && sb.is_empty() {
        return 1.0;
    }
    if sa.is_empty() || sb.is_empty() {
        return 0.0;
    }
    let inter = sa.intersection(&sb).count();
    let union = sa.union(&sb).count();
    inter as f64 / union as f64
}

/// Semantic disagreement among final responses: 1 - mean pairwise Jaccard
/// similarity of token sets.
pub fn response_disagreement(responses: &[String]) -> f64 {
    let n = responses.len();
    if n < 2 {
        return 0.0;
    }
    let sets: Vec<HashSet<String>> = responses
        .iter()
        .map(|r| tokens(r).into_iter().collect())
        .collect();
    let mut total = 0.0;
    let mut pairs = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let inter = sets[i].intersection(&sets[j]).count();
            let union = sets[i].union(&sets[j]).count();
            total += if union == 0 {
                1.0
            } else {
                inter as f64 / union as f64
            };
            pairs += 1;
        }
    }
    1.0 - total / pairs as f64
}

/// Second disagreement proxy (robustness check): 1 - mean pairwise overlap
/// of token MULTISETS.
pub fn response_disagreement_multiset(responses: &[String]) -> f64 {
    let n = responses.len();
    if n < 2 {
        return 0.0;
    }
    let counters: Vec<HashMap<String, usize>> = responses
        .iter()
        .map(|r| {
            let mut m: HashMap<String, usize> = HashMap::new();
            for t in tokens(r) {
                *m.entry(t).or_insert(0) += 1;
            }
            m
        })
        .collect();
    let mut total = 0.0;
    let mut pairs = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let keys: HashSet<&String> = counters[i]
                .keys()
                .chain(counters[j].keys())
                .collect();
            let mut inter = 0usize;
            let mut union = 0usize;
            for k in keys {
                let a = counters[i].get(k).copied().unwrap_or(0);
                let b = counters[j].get(k).copied().unwrap_or(0);
                inter += a.min(b);
                union += a.max(b);
            }
            total += if union == 0 {
                1.0
            } else {
                inter as f64 / union as f64
            };
            pairs += 1;
        }
    }
    1.0 - total / pairs as f64
}

/// TURF risk score in [0, 1]: w_disp * dispersion + (1 - w_disp) *
/// disagreement. Higher = more likely the aggregated result failed.
pub fn turf_score(outcomes: &[String], responses: &[String], w_disp: f64) -> f64 {
    if outcomes.is_empty() {
        return 0.0;
    }
    let disp = outcome_dispersion(outcomes);
    let disa = if responses.is_empty() {
        0.0
    } else {
        response_disagreement(responses)
    };
    w_disp * disp + (1.0 - w_disp) * disa
}

/// Baseline (SC): risk = 1 - modal share of final responses.
pub fn self_consistency_risk(responses: &[String]) -> f64 {
    1.0 - modal_share(responses)
}

// ---------------------------------------------------------------- metrics
/// Rank-based AUROC with tie handling (Mann-Whitney). `labels` are 0/1
/// with 1 = failed aggregate. None if either class is absent.
pub fn auroc(scores: &[f64], labels: &[u8]) -> Option<f64> {
    let n_pos = labels.iter().filter(|&&y| y == 1).count();
    let n_neg = labels.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return None;
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].partial_cmp(&scores[b]).unwrap());
    let mut ranks = vec![0.0f64; scores.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && scores[order[j + 1]] == scores[order[i]] {
            j += 1;
        }
        let avg_rank = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            ranks[order[k]] = avg_rank;
        }
        i = j + 1;
    }
    let rank_sum_pos: f64 = labels
        .iter()
        .enumerate()
        .filter(|(_, &y)| y == 1)
        .map(|(idx, _)| ranks[idx])
        .sum();
    let n_pos = n_pos as f64;
    let n_neg = n_neg as f64;
    Some((rank_sum_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))
}

/// Average-precision AUPR (1 = failed aggregate). Thresholds are the
/// distinct scores, descending. None if the positive class is absent.
pub fn aupr(scores: &[f64], labels: &[u8]) -> Option<f64> {
    let n_pos = labels.iter().filter(|&&y| y == 1).count();
    if n_pos == 0 {
        return None;
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
    let (mut tp, mut fp) = (0usize, 0usize);
    let mut ap = 0.0f64;
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && scores[order[j + 1]] == scores[order[i]] {
            j += 1;
        }
        let group_pos = (i..=j).filter(|&k| labels[order[k]] == 1).count();
        let group_neg = (j - i + 1) - group_pos;
        tp += group_pos;
        fp += group_neg;
        if group_pos > 0 {
            let precision = tp as f64 / (tp + fp) as f64;
            ap += (group_pos as f64 / n_pos as f64) * precision;
        }
        i = j + 1;
    }
    Some(ap)
}

// ---------------------------------------------------------------- beta (for the adaptive stopping rule)
fn ln_gamma(z: f64) -> f64 {
    // Lanczos approximation (g=7, 9 coefficients); ~1e-15 relative error.
    const COEF: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * z).sin()).ln()
            - ln_gamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut x = COEF[0];
    for (i, c) in COEF.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    // Continued fraction for the incomplete beta function (Numerical Recipes).
    const MAXIT: usize = 200;
    const EPS: f64 = 3e-14;
    const FPMIN: f64 = 1e-300;
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAXIT {
        let m2 = 2 * m;
        let m = m as f64;
        let mut aa = m * (b - m) * x / ((qam + m2 as f64) * (a + m2 as f64));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2 as f64) * (qap + m2 as f64));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

fn betai(a: f64, b: f64, x: f64) -> f64 {
    // Regularized incomplete beta I_x(a, b).
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let lbeta = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b)
        + a * x.ln()
        + b * (1.0 - x).ln();
    let bt = lbeta.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// P(p > threshold) if above else P(p < threshold), for p ~ Beta(alpha, beta).
pub fn beta_posterior_prob(alpha: f64, beta: f64, threshold: f64, above: bool) -> f64 {
    let cdf = betai(alpha, beta, threshold);
    if above {
        1.0 - cdf
    } else {
        cdf
    }
}

/// TURF-Adaptive Bayesian stopping rule (agreement direction only).
pub fn adaptive_should_stop(
    agreements: &[bool],
    min_rollouts: usize,
    conf: f64,
    agree_hi: f64,
) -> bool {
    let n = 1 + agreements.len();
    if n < min_rollouts {
        return false;
    }
    let k = agreements.iter().filter(|&&a| a).count();
    let alpha = 1.0 + k as f64;
    let beta = 1.0 + (agreements.len() - k) as f64;
    beta_posterior_prob(alpha, beta, agree_hi, true) >= conf
}

fn outcome_class(outcome: &str) -> &str {
    outcome.split(':').next().unwrap_or(outcome)
}

/// Agreement with the first rollout: same observable-outcome CLASS
/// (success vs failure).
pub fn rollout_agrees(first_outcome: &str, _first_response: &str, outcome: &str, _response: &str) -> bool {
    outcome_class(outcome) == outcome_class(first_outcome)
}

// ---------------------------------------------------------------- simulated rollout world (mirrors tests/test_turf_cpu.py)
pub const CORRECT_PARAPHRASES: [&str; 3] = [
    "task completed successfully database updated all rows affected",
    "task completed successfully database updated rows affected",
    "task completed successfully database updated all rows changed",
];
pub const WRONG_PARAPHRASES: [&str; 5] = [
    "error timeout while updating database retry",
    "failed partial write rolled back changes",
    "wrong row updated incorrect record modified",
    "denied permission insufficient access rights",
    "error connection lost during transaction",
];
pub const FAIL_OUTCOMES: [&str; 4] = [
    "err:timeout",
    "err:partial",
    "err:wrongrow",
    "err:denied",
];
pub const OK_VARIANTS: [&str; 10] = [
    "ok:commit",
    "ok:commit",
    "ok:commit",
    "ok:commit",
    "ok:commit",
    "ok:commit",
    "ok:commit",
    "ok:commit+retry",
    "ok:commit+verify",
    "ok:commit+read",
];

#[derive(Clone, Debug)]
pub struct Rollout {
    pub outcome: String,
    pub response: String,
    pub correct: bool,
}

#[derive(Clone, Debug)]
pub struct Task {
    pub task_type: &'static str,
    pub rollouts: Vec<Rollout>,
    pub label: u8, // 1 = aggregate failed
}

fn gen_task(rng: &mut Rng) -> (&'static str, f64) {
    let u = rng.uniform();
    if u < 0.60 {
        ("easy", 0.92)
    } else if u < 0.95 {
        ("hard", 0.55)
    } else {
        ("deceptive", 0.0)
    }
}

fn gen_rollout(rng: &mut Rng, q: f64, task_type: &str) -> Rollout {
    let correct = rng.bernoulli(q);
    if correct {
        return Rollout {
            outcome: OK_VARIANTS[rng.choice_idx(OK_VARIANTS.len())].to_string(),
            response: CORRECT_PARAPHRASES[rng.choice_idx(CORRECT_PARAPHRASES.len())]
                .to_string(),
            correct: true,
        };
    }
    if task_type == "deceptive" {
        return Rollout {
            outcome: FAIL_OUTCOMES[0].to_string(),
            response: WRONG_PARAPHRASES[0].to_string(),
            correct: false,
        };
    }
    if rng.bernoulli(0.5) {
        // flavor A: same outcome, diverse responses
        Rollout {
            outcome: FAIL_OUTCOMES[0].to_string(),
            response: WRONG_PARAPHRASES[rng.choice_idx(WRONG_PARAPHRASES.len())]
                .to_string(),
            correct: false,
        }
    } else {
        // flavor B: diverse outcomes, same response
        Rollout {
            outcome: FAIL_OUTCOMES[rng.choice_idx(FAIL_OUTCOMES.len())].to_string(),
            response: WRONG_PARAPHRASES[0].to_string(),
            correct: false,
        }
    }
}

/// Generate the full rollout world once (matched records: budgets use
/// prefixes). Same seed/stream as the Python test.
pub fn gen_benchmark(seed: u64, n_tasks: usize, max_rollouts: usize) -> Vec<Task> {
    let mut rng = Rng::new(seed);
    let mut tasks = Vec::with_capacity(n_tasks);
    for _ in 0..n_tasks {
        let (ttype, q) = gen_task(&mut rng);
        let rollouts: Vec<Rollout> =
            (0..max_rollouts).map(|_| gen_rollout(&mut rng, q, ttype)).collect();
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for r in &rollouts {
            *counts.entry(r.response.as_str()).or_insert(0) += 1;
        }
        // modal response: max by (count, response string), as in Python.
        let mut modal: Option<&str> = None;
        for (&resp, &c) in counts.iter() {
            match modal {
                None => modal = Some(resp),
                Some(m) => {
                    let mc = counts[m];
                    if c > mc || (c == mc && resp > m) {
                        modal = Some(resp);
                    }
                }
            }
        }
        let modal_resp = modal.unwrap();
        let label: u8 = if CORRECT_PARAPHRASES.contains(&modal_resp) {
            0
        } else {
            1
        };
        tasks.push(Task {
            task_type: ttype,
            rollouts,
            label,
        });
    }
    tasks
}

/// Score one task's rollout prefix by method ("turf" | "sc" |
/// "dispersion" | "disagreement").
pub fn score_task(rollouts: &[Rollout], method: &str) -> f64 {
    let outcomes: Vec<String> = rollouts.iter().map(|r| r.outcome.clone()).collect();
    let responses: Vec<String> = rollouts.iter().map(|r| r.response.clone()).collect();
    match method {
        "turf" => turf_score(&outcomes, &responses, 0.5),
        "sc" => self_consistency_risk(&responses),
        "dispersion" => outcome_dispersion(&outcomes),
        "disagreement" => response_disagreement(&responses),
        _ => panic!("unknown method {}", method),
    }
}

/// Simulate TURF-Adaptive on one task's rollout stream: number of rollouts
/// inspected before stopping (cap if never).
pub fn adaptive_rollouts_used(task: &Task, cap: usize) -> usize {
    let rollouts = &task.rollouts[..cap.min(task.rollouts.len())];
    let first = &rollouts[0];
    let mut agreements: Vec<bool> = Vec::new();
    for r in &rollouts[1..] {
        agreements.push(rollout_agrees(&first.outcome, &first.response, &r.outcome, &r.response));
        if adaptive_should_stop(&agreements, 3, 0.90, 0.75) {
            return agreements.len() + 1;
        }
    }
    rollouts.len()
}
