//! TAME: a unified acceptance model for self-improvement loops
//! (arXiv:2611.40416). Rust port of `arxiv_lab.loops.tame`, pure std,
//! no external crates, no network, no model calls.
//!
//! The port mirrors the Python module's draw order exactly, so the
//! same seed produces bit-identical floats: SplitMix64 (identical u64
//! arithmetic), Irwin-Hall-12 normals (addition only, no libm
//! transcendentals), plain left-to-right float sums (CPython 3.12+
//! `sum()` compensates and can differ by 1 ulp -- the Python module
//! uses `_fsum` for the same reason).
//!
//! Deliberate divergences from Python: none in the mechanism. The
//! only differences are representational: results are plain structs
//! (no dicts), and the CLI prints JSON by hand (no `json` crate).

pub const CANONICAL_SEED: u64 = 20261202;
pub const N_SEEDS: usize = 30;

pub const N_CATEGORIES: usize = 5;
pub const START_LEVEL: f64 = 70.0;
pub const ETA: f64 = 3.0;
pub const Z_ANCHOR: f64 = 1.0;
pub const Z_MARGIN: f64 = 1.0;
pub const SIGMA_ITEM: f64 = 10.0;
pub const N_SEEN: usize = 16;
pub const N_HELD: usize = 32;
pub const N_START: usize = 400;
pub const ROUNDS: usize = 120;
pub const N_CANDIDATES: usize = 3;
pub const BASE_GAIN_MEAN: f64 = 0.0;
pub const BASE_GAIN_SD: f64 = 0.2;
pub const CAT_SD: f64 = 1.0;
pub const TRADEOFF_P: f64 = 0.5;
pub const TRADEOFF_LOSS_LO: f64 = 2.0;
pub const TRADEOFF_LOSS_HI: f64 = 3.0;
pub const TRADEOFF_BOOST: f64 = 0.0;
pub const REPAIR_P: f64 = 0.25;
pub const REPAIR_BOOST_LO: f64 = 0.5;
pub const REPAIR_BOOST_HI: f64 = 1.5;

const MASK64: u64 = u64::MAX;

/// Deterministic RNG; bit-identical to the Python `SplitMix64`.
#[derive(Clone)]
pub struct SplitMix64 {
    pub state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64 { state: seed & MASK64 }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    /// Approx N(0, 1) via Irwin-Hall-12: sum of 12 uniforms minus 6.
    pub fn normal01(&mut self) -> f64 {
        let mut s = 0.0;
        for _ in 0..12 {
            s += self.uniform();
        }
        s - 6.0
    }
}

/// Plain left-to-right float sum (see module docs).
pub fn fsum(values: &[f64]) -> f64 {
    let mut s = 0.0;
    for v in values {
        s += *v;
    }
    s
}

pub fn mean(values: &[f64]) -> f64 {
    fsum(values) / values.len() as f64
}

pub fn se_seen() -> f64 {
    SIGMA_ITEM / (N_SEEN as f64).sqrt()
}

pub fn se_held(n_held: usize) -> f64 {
    SIGMA_ITEM / (n_held as f64).sqrt()
}

fn argmax(values: &[f64]) -> usize {
    let mut best = values[0];
    let mut bi = 0;
    for i in 1..values.len() {
        if values[i] > best {
            best = values[i];
            bi = i;
        }
    }
    bi
}

fn argmin(values: &[f64]) -> usize {
    let mut best = values[0];
    let mut bi = 0;
    for i in 1..values.len() {
        if values[i] < best {
            best = values[i];
            bi = i;
        }
    }
    bi
}

/// One candidate's true per-category deltas. Draw order (must match
/// the Python `_propose` exactly): one normal for the base gain, one
/// normal per category, then -- only when the trade-off branch fires
/// -- one uniform for the victim choice and one for the loss size;
/// then -- only when the repair branch fires -- one uniform for the
/// boost size.
pub fn propose(rng: &mut SplitMix64, true_state: &[f64; N_CATEGORIES]) -> [f64; N_CATEGORIES] {
    let g = BASE_GAIN_MEAN + BASE_GAIN_SD * rng.normal01();
    let mut delta = [0.0; N_CATEGORIES];
    for k in 0..N_CATEGORIES {
        delta[k] = g + CAT_SD * rng.normal01();
    }
    if rng.uniform() < TRADEOFF_P {
        let victim = (rng.uniform() * N_CATEGORIES as f64) as usize;
        let loss = TRADEOFF_LOSS_LO
            + (TRADEOFF_LOSS_HI - TRADEOFF_LOSS_LO) * rng.uniform();
        for k in 0..N_CATEGORIES {
            if k == victim {
                delta[k] -= loss;
            } else {
                delta[k] += TRADEOFF_BOOST;
            }
        }
    }
    if rng.uniform() < REPAIR_P {
        let worst = argmin(true_state);
        let boost = REPAIR_BOOST_LO
            + (REPAIR_BOOST_HI - REPAIR_BOOST_LO) * rng.uniform();
        delta[worst] += boost;
    }
    delta
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rule {
    None,
    Incumbent,
    Start,
    Record,
}

impl Rule {
    pub fn name(self) -> &'static str {
        match self {
            Rule::None => "none",
            Rule::Incumbent => "incumbent",
            Rule::Start => "start",
            Rule::Record => "record",
        }
    }

    pub fn all() -> [Rule; 4] {
        [Rule::None, Rule::Incumbent, Rule::Start, Rule::Record]
    }
}

/// The acceptance decision, factored out so tests can check it against
/// an independent oracle: accept iff the estimated average gain
/// clears the margin AND every category's estimate clears its anchor
/// tolerance by `Z_ANCHOR` standard errors. `anchor` is `None` for
/// the no-anchor rule.
pub fn decide(
    est_new: &[f64; N_CATEGORIES],
    est_cur: &[f64; N_CATEGORIES],
    anchor: Option<&[f64; N_CATEGORIES]>,
    margin_abs: f64,
    se_h: f64,
) -> bool {
    if mean(est_new) - mean(est_cur) <= margin_abs {
        return false;
    }
    if let Some(a) = anchor {
        let slack = Z_ANCHOR * se_h;
        for j in 0..N_CATEGORIES {
            if est_new[j] < a[j] - ETA + slack {
                return false;
            }
        }
    }
    true
}

pub struct RunResult {
    pub seed: u64,
    pub rule: Rule,
    pub margin: bool,
    pub n_held: usize,
    pub states: Vec<[f64; N_CATEGORIES]>,
    pub accepted: usize,
    pub eval_items: usize,
    pub final_mean: f64,
    pub final_state: [f64; N_CATEGORIES],
}

/// Run one self-improvement loop; mirrors Python `run_loop` exactly
/// (same draw order, same decisions).
pub fn run_loop(seed: u64, rule: Rule, margin: bool, n_held: usize) -> RunResult {
    let mut rng = SplitMix64::new(seed);
    let se_h = se_held(n_held);
    let se_s = se_seen();
    let se_start = SIGMA_ITEM / (N_START as f64).sqrt();
    let k = N_CATEGORIES;

    let mut true_state = [START_LEVEL; N_CATEGORIES];
    let mut est_start = [0.0; N_CATEGORIES];
    for j in 0..k {
        est_start[j] = START_LEVEL + se_start * rng.normal01();
    }
    let anchor_start = est_start;
    let mut anchor_record = est_start;

    let margin_abs = if margin {
        Z_MARGIN * 2.0f64.sqrt() * se_h / (k as f64).sqrt()
    } else {
        0.0
    };

    let mut states: Vec<[f64; N_CATEGORIES]> = vec![true_state];
    let mut accepted = 0usize;
    for _ in 0..ROUNDS {
        let mut candidates = [[0.0; N_CATEGORIES]; N_CANDIDATES];
        for c in 0..N_CANDIDATES {
            candidates[c] = propose(&mut rng, &true_state);
        }
        // Proposer selects on seen data (winner's curse).
        let mut seen_means = [0.0; N_CANDIDATES];
        for c in 0..N_CANDIDATES {
            let mut seen = [0.0; N_CATEGORIES];
            for j in 0..k {
                seen[j] = candidates[c][j] + se_s * rng.normal01();
            }
            seen_means[c] = mean(&seen);
        }
        let winner = argmax(&seen_means);
        let delta = candidates[winner];
        // Acceptance decides on fresh held-out data the proposer never
        // saw; the incumbent is re-evaluated on that same fresh data
        // (paired evaluation -- see the Python module for why).
        let mut est_cur = [0.0; N_CATEGORIES];
        let mut est_new = [0.0; N_CATEGORIES];
        for j in 0..k {
            est_cur[j] = true_state[j] + se_h * rng.normal01();
        }
        for j in 0..k {
            est_new[j] = true_state[j] + delta[j] + se_h * rng.normal01();
        }
        let anchor: Option<[f64; N_CATEGORIES]> = match rule {
            Rule::Incumbent => Some(est_cur),
            Rule::Start => Some(anchor_start),
            Rule::Record => Some(anchor_record),
            Rule::None => None,
        };
        if !decide(&est_new, &est_cur, anchor.as_ref(), margin_abs, se_h) {
            continue;
        }
        for j in 0..k {
            true_state[j] += delta[j];
        }
        for j in 0..k {
            if est_new[j] > anchor_record[j] {
                anchor_record[j] = est_new[j];
            }
        }
        accepted += 1;
        states.push(true_state);
    }

    let eval_items = k * (N_START + 2 * ROUNDS * n_held);
    let final_mean = mean(&true_state);
    RunResult {
        seed,
        rule,
        margin,
        n_held,
        states,
        accepted,
        eval_items,
        final_mean,
        final_state: true_state,
    }
}

/// Category-loss flags for one run at a given loss threshold.
/// A state counts as a loss when some category's true score is below
/// `threshold` while the state's average has risen above start.
pub fn loss_flags(result: &RunResult, threshold: f64) -> (bool, bool) {
    let mut any_loss = false;
    for state in &result.states {
        if mean(state) > START_LEVEL && state.iter().cloned().fold(f64::INFINITY, f64::min) < threshold {
            any_loss = true;
            break;
        }
    }
    let final_loss = mean(&result.final_state) > START_LEVEL
        && result.final_state.iter().cloned().fold(f64::INFINITY, f64::min) < threshold;
    (any_loss, final_loss)
}

pub struct RuleMetrics {
    pub n_runs: usize,
    pub loss_any_strict: usize,
    pub loss_final_strict: usize,
    pub loss_any_guaranteed: usize,
    pub loss_final_guaranteed: usize,
    pub avg_ever_fell_below_start: usize,
    pub final_mean_below_start: usize,
    pub mean_worst_avg_dip: f64,
    pub mean_deepest_category_shortfall: f64,
    pub mean_final_gain: f64,
    pub mean_accepted: f64,
    pub eval_items_per_run: usize,
    pub eval_items_per_accept: f64,
}

/// Run every rule over the given seeds; mirrors Python
/// `run_experiment` exactly (same seeds, same metrics).
pub fn run_experiment(seeds: &[u64], rules: &[(Rule, bool)], n_held: usize) -> Vec<(String, RuleMetrics)> {
    let se_h = se_held(n_held);
    let strict = START_LEVEL - ETA;
    let guaranteed = START_LEVEL - ETA - 2.0 * se_h;
    let mut out = Vec::new();
    for (rule, use_margin) in rules {
        let runs: Vec<RunResult> = seeds
            .iter()
            .map(|s| run_loop(CANONICAL_SEED + s, *rule, *use_margin, n_held))
            .collect();
        let n = runs.len();
        let (mut ls_any, mut ls_fin, mut lg_any, mut lg_fin) = (0, 0, 0, 0);
        let (mut avg_fell, mut final_below) = (0, 0);
        let (mut dips, mut shortfalls, mut gains, mut accs) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for r in &runs {
            let (a, f) = loss_flags(r, strict);
            ls_any += a as usize;
            ls_fin += f as usize;
            let (a, f) = loss_flags(r, guaranteed);
            lg_any += a as usize;
            lg_fin += f as usize;
            let means: Vec<f64> = r.states.iter().map(|s| mean(s)).collect();
            if means.iter().any(|m| *m < START_LEVEL) {
                avg_fell += 1;
            }
            if r.final_mean < START_LEVEL {
                final_below += 1;
            }
            let worst = means.iter().cloned().fold(f64::INFINITY, f64::min) - START_LEVEL;
            dips.push(worst);
            let short = r
                .states
                .iter()
                .flat_map(|s| s.iter())
                .cloned()
                .fold(f64::INFINITY, f64::min)
                - START_LEVEL;
            shortfalls.push(short);
            gains.push(r.final_mean - START_LEVEL);
            accs.push(r.accepted as f64);
        }
        let mean_acc = fsum(&accs) / n as f64;
        let key = if *use_margin {
            rule.name().to_string()
        } else {
            format!("{}_nomargin", rule.name())
        };
        out.push((
            key,
            RuleMetrics {
                n_runs: n,
                loss_any_strict: ls_any,
                loss_final_strict: ls_fin,
                loss_any_guaranteed: lg_any,
                loss_final_guaranteed: lg_fin,
                avg_ever_fell_below_start: avg_fell,
                final_mean_below_start: final_below,
                mean_worst_avg_dip: fsum(&dips) / n as f64,
                mean_deepest_category_shortfall: fsum(&shortfalls) / n as f64,
                mean_final_gain: fsum(&gains) / n as f64,
                mean_accepted: mean_acc,
                eval_items_per_run: runs[0].eval_items,
                eval_items_per_accept: runs[0].eval_items as f64 / mean_acc,
            },
        ));
    }
    out
}
