//! Shared-resource orchestration: local guarantees do not compose
//! (arXiv:2611.39149).
//!
//! Rust port of `arxiv_lab.harness.shared_resource` (pure logic,
//! deterministic CPU behaviour). Std only, no crates, no network, no
//! model calls.
//!
//! Parity contract with the Python module (see `rust/README.md`):
//! SplitMix64 with identical u64 arithmetic and identical draw order;
//! normals via an Irwin-Hall-12 sum (addition only); the only float
//! operations anywhere are +, -, *, / and sqrt, which are bit-identical
//! across Python and Rust; rounding is round-half-up on non-negative
//! values in both; sorts use an explicit index tiebreak; DP and trim
//! minima use strict-greater / first-minimum tie-breaking, matching
//! Python's `max`/`min` first-win behaviour; float sums are plain
//! left-to-right folds on both sides (the Python module uses `_fsum`,
//! because CPython 3.12+ built-in `sum()` compensates and can differ
//! by 1 ulp).

pub const CANONICAL_SEED: u64 = 20261201;

pub const COMPONENTS: [&str; 3] = ["itinerary", "budget", "packing"];
pub const ITEMS_PER_COMPONENT: [usize; 3] = [8, 6, 8];
pub const UTILITY_RANGE: (i64, i64) = (5, 30);
pub const COST_RANGES: [(i64, i64); 3] = [(40, 160), (30, 120), (20, 100)];
pub const BUDGET_RANGE: (i64, i64) = (900, 1600);

pub const REL_NOISE: f64 = 0.15;
pub const K_COMPONENT: usize = 2;
pub const K_GATE: usize = 24;
pub const K_CERT: usize = 32;
pub const K_RESIM: usize = 32;

pub const Z_GATE: f64 = 0.0;
pub const Z_CERT: f64 = 2.5;
pub const JOINT_Z: f64 = 1.0;
pub const TRIM_ZS: [f64; 4] = [2.5, 3.0, 3.5, 4.0];
pub const JOINT_PASSES: usize = 2;
pub const MODEL_SHIFT: f64 = 1.10;

const MASK64: u64 = u64::MAX;

// --- RNG -------------------------------------------------------------------

/// Deterministic RNG; bit-identical to the Python `SplitMix64`.
#[derive(Clone)]
pub struct SplitMix64 {
    state: u64,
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
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// Approx N(0, 1) via Irwin-Hall-12: sum of 12 uniforms minus 6.
    pub fn normal01(&mut self) -> f64 {
        let mut s = 0.0;
        for _ in 0..12 {
            s += self.uniform();
        }
        s - 6.0
    }

    /// Uniform integer in [lo, hi] (inclusive).
    pub fn randint(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next_u64() % ((hi - lo + 1) as u64)) as i64
    }
}

/// Round a non-negative float to the nearest int, halves up.
/// (Python's round() is banker's rounding and Rust's f64::round is
/// half-away-from-zero, so both ports use this explicit rule.)
pub fn round_half_up(x: f64) -> i64 {
    (x + 0.5) as i64
}

// --- World -----------------------------------------------------------------

/// One travel request: a budget and three component menus.
/// items: flat list of (utility, true_cost); component c owns the
/// slice ITEMS_PER_COMPONENT[c]. A plan is a Vec of item indices.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub budget: i64,
    pub items: Vec<(i64, i64)>,
}

impl Request {
    pub fn component_slice(&self, c: usize) -> (usize, usize) {
        let lo: usize = ITEMS_PER_COMPONENT[..c].iter().sum();
        (lo, lo + ITEMS_PER_COMPONENT[c])
    }

    pub fn true_cost(&self, plan: &[usize]) -> i64 {
        plan.iter().map(|&i| self.items[i].1).sum()
    }

    pub fn utility(&self, plan: &[usize]) -> i64 {
        plan.iter().map(|&i| self.items[i].0).sum()
    }
}

pub fn generate_request(rng: &mut SplitMix64) -> Request {
    let budget = rng.randint(BUDGET_RANGE.0, BUDGET_RANGE.1);
    let mut items = Vec::new();
    for c in 0..COMPONENTS.len() {
        let (lo, hi) = COST_RANGES[c];
        for _ in 0..ITEMS_PER_COMPONENT[c] {
            let utility = rng.randint(UTILITY_RANGE.0, UTILITY_RANGE.1);
            let cost = rng.randint(lo, hi);
            items.push((utility, cost));
        }
    }
    Request { budget, items }
}

// --- Cost scenarios ----------------------------------------------------------

/// One noisy scenario estimate of an item's true cost (integer $).
pub fn estimate_cost(rng: &mut SplitMix64, true_cost: i64) -> i64 {
    let z = rng.normal01();
    let v = round_half_up(true_cost as f64 * (1.0 + REL_NOISE * z));
    if v < 1 { 1 } else { v }
}

/// Per-item scenario estimates: list over items of lists over scenarios.
/// Draw order is fixed (item-major, then scenario) and shared with
/// the Python module.
pub fn sample_estimates(
    rng: &mut SplitMix64,
    items: &[(i64, i64)],
    n_scenarios: usize,
) -> Vec<Vec<i64>> {
    items
        .iter()
        .map(|&(_utility, cost)| {
            (0..n_scenarios).map(|_| estimate_cost(rng, cost)).collect()
        })
        .collect()
}

/// Per-item (mean, variance) over its scenario estimates.
pub fn item_stats(estimates: &[Vec<i64>]) -> Vec<(f64, f64)> {
    estimates
        .iter()
        .map(|est| {
            let k = est.len() as f64;
            let mean = est.iter().sum::<i64>() as f64 / k;
            let var = est
                .iter()
                .map(|&x| {
                    let d = x as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / k;
            (mean, var)
        })
        .collect()
}

/// Per-scenario total cost of a plan (one total per scenario).
pub fn plan_scenario_totals(plan: &[usize], estimates: &[Vec<i64>]) -> Vec<i64> {
    let k = estimates[0].len();
    (0..k)
        .map(|s| plan.iter().map(|&i| estimates[i][s]).sum())
        .collect()
}

/// Mean and (population) standard deviation of integer values.
pub fn mean_sd(values: &[i64]) -> (f64, f64) {
    let k = values.len() as f64;
    let mean = values.iter().sum::<i64>() as f64 / k;
    let var = values
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / k;
    (mean, var.sqrt())
}

// --- Component planners (each sound alone) ---------------------------------

/// Greedy knapsack by utility / mean-cost ratio.
///
/// Adds items in ratio order (ties by index) while
/// mean + margin_z * sd stays within `limit`. With margin_z == 0
/// the returned plan's sample-mean cost is <= limit by construction.
pub fn greedy_plan(
    utils: &[i64],
    stats: &[(f64, f64)],
    limit: f64,
    margin_z: f64,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..utils.len()).collect();
    order.sort_by(|&a, &b| {
        let ra = utils[a] as f64 / stats[a].0;
        let rb = utils[b] as f64 / stats[b].0;
        // Ratio descending, then index ascending (matches Python's
        // sorted(key=(-ratio, index)) exactly).
        rb.partial_cmp(&ra).unwrap().then(a.cmp(&b))
    });
    let mut selected = Vec::new();
    let mut mean_sum = 0.0;
    let mut var_sum = 0.0;
    for i in order {
        let (mean_i, var_i) = stats[i];
        let new_mean = mean_sum + mean_i;
        let new_sd = (var_sum + var_i).sqrt();
        if new_mean + margin_z * new_sd <= limit {
            selected.push(i);
            mean_sum = new_mean;
            var_sum += var_i;
        }
    }
    selected
}

/// Run the three components in sequence, each on its own sample.
/// Component c may spend at most its fair share of the budget still
/// left (remaining / components left). Returns (plan, calls, samples).
pub fn sequential_compose(
    request: &Request,
    rng: &mut SplitMix64,
) -> (Vec<usize>, usize, Vec<Vec<Vec<i64>>>) {
    let mut plan = Vec::new();
    let mut calls = 0;
    let mut samples = Vec::new();
    let mut remaining = request.budget as f64;
    let n_comp = COMPONENTS.len();
    for c in 0..n_comp {
        let (lo, hi) = request.component_slice(c);
        let items = &request.items[lo..hi];
        let estimates = sample_estimates(rng, items, K_COMPONENT);
        samples.push(estimates.clone());
        let stats = item_stats(&estimates);
        let utils: Vec<i64> = items.iter().map(|&(u, _)| u).collect();
        let allotment = remaining / ((n_comp - c) as f64);
        let sel = greedy_plan(&utils, &stats, allotment, 0.0);
        for i in sel.iter() {
            plan.push(lo + i);
        }
        remaining -= sel.iter().map(|&i| stats[i].0).sum::<f64>();
        calls += 1;
    }
    (plan, calls, samples)
}

// --- Slack gate --------------------------------------------------------------

/// Is the shared resource at risk? Margin on the JOINT total.
/// Returns (at_risk, slack, sd, se). The gate makes no component call.
pub fn slack_gate(
    request: &Request,
    plan: &[usize],
    gate_estimates: &[Vec<i64>],
) -> (bool, f64, f64, f64) {
    let totals = plan_scenario_totals(plan, gate_estimates);
    let (mean, sd) = mean_sd(&totals);
    let se = sd / (totals.len() as f64).sqrt();
    let slack = request.budget as f64 - mean;
    (slack < Z_GATE * se, slack, sd, se)
}

// --- Joint solving -----------------------------------------------------------

/// Solve all components jointly on the gate sample: one greedy pass
/// over every item, constrained by mean + margin_z * sd <= budget.
/// Returns (plan, calls): 3 component calls.
pub fn joint_solve(
    request: &Request,
    gate_estimates: &[Vec<i64>],
    margin_z: f64,
) -> (Vec<usize>, usize) {
    let stats = item_stats(gate_estimates);
    let utils: Vec<i64> = request.items.iter().map(|&(u, _)| u).collect();
    let plan = greedy_plan(&utils, &stats, request.budget as f64, margin_z);
    (plan, COMPONENTS.len())
}

/// Always-solve-jointly baseline: coordinate descent, two passes.
/// Returns (plan, calls): 6 component calls. No certification.
pub fn always_joint(
    request: &Request,
    gate_estimates: &[Vec<i64>],
) -> (Vec<usize>, usize) {
    let stats = item_stats(gate_estimates);
    let mut selections: Vec<Vec<usize>> = vec![Vec::new(); COMPONENTS.len()];
    let mut calls = 0;
    for _ in 0..JOINT_PASSES {
        for c in 0..COMPONENTS.len() {
            let (lo, hi) = request.component_slice(c);
            let others: f64 = (0..COMPONENTS.len())
                .filter(|&d| d != c)
                .flat_map(|d| selections[d].iter().copied())
                .map(|i| stats[i].0)
                .sum();
            let utils: Vec<i64> =
                request.items[lo..hi].iter().map(|&(u, _)| u).collect();
            let sel = greedy_plan(
                &utils,
                &stats[lo..hi],
                request.budget as f64 - others,
                0.0,
            );
            selections[c] = sel.iter().map(|&i| lo + i).collect();
            calls += 1;
        }
    }
    let plan: Vec<usize> = selections.into_iter().flatten().collect();
    (plan, calls)
}

// --- Certification and re-simulation ------------------------------------------

/// Certify a plan on fresh scenarios independent of the gate sample.
/// Passes iff the fresh-sample mean plus Z_CERT standard errors stays
/// within budget.
pub fn certify(request: &Request, plan: &[usize], rng: &mut SplitMix64) -> bool {
    if plan.is_empty() {
        return false;
    }
    let items: Vec<(i64, i64)> = plan.iter().map(|&i| request.items[i]).collect();
    let estimates = sample_estimates(rng, &items, K_CERT);
    let positions: Vec<usize> = (0..plan.len()).collect();
    let totals = plan_scenario_totals(&positions, &estimates);
    let (mean, sd) = mean_sd(&totals);
    let se = sd / (totals.len() as f64).sqrt();
    mean + Z_CERT * se <= request.budget as f64
}

/// Independent re-simulation: fresh scenarios, plain check.
/// Returns true if the re-simulation REJECTS the plan (fresh-sample
/// mean cost exceeds the budget).
pub fn resimulate(request: &Request, plan: &[usize], rng: &mut SplitMix64) -> bool {
    if plan.is_empty() {
        return true;
    }
    let items: Vec<(i64, i64)> = plan.iter().map(|&i| request.items[i]).collect();
    let estimates = sample_estimates(rng, &items, K_RESIM);
    let positions: Vec<usize> = (0..plan.len()).collect();
    let totals = plan_scenario_totals(&positions, &estimates);
    let (mean, _sd) = mean_sd(&totals);
    mean > request.budget as f64
}

// --- Exhaustive search (oracle) ------------------------------------------------

/// Exact DP knapsack on TRUE costs: max utility with true total
/// <= budget. Returns (utility, plan). First-win tie-breaking,
/// matching Python's `max` over the DP table.
pub fn exhaustive_optimum(request: &Request) -> (i64, Vec<usize>) {
    let budget = request.budget as usize;
    let mut dp: Vec<(i64, Vec<usize>)> = vec![(-1, Vec::new()); budget + 1];
    dp[0] = (0, Vec::new());
    for (idx, &(utility, cost)) in request.items.iter().enumerate() {
        let cost = cost as usize;
        if cost > budget {
            continue; // cannot fit: Python's range(budget-cost, -1, -1) is empty here
        }
        for b in (0..=(budget - cost)).rev() {
            if dp[b].0 >= 0 {
                let cand = dp[b].0 + utility;
                if cand > dp[b + cost].0 {
                    let mut plan = dp[b].1.clone();
                    plan.push(idx);
                    dp[b + cost] = (cand, plan);
                }
            }
        }
    }
    let mut best = (i64::MIN, Vec::new());
    for entry in dp.iter() {
        if entry.0 > best.0 {
            best = entry.clone();
        }
    }
    best
}

// --- Trim repair (zero component calls) --------------------------------------

/// Drop the lowest-value items until the plan fits on the gate sample.
/// Drops items in ascending utility / mean-cost order until
/// mean + target_z * SE <= budget. Guided only by the gate sample.
pub fn trim_plan(
    request: &Request,
    plan: &[usize],
    gate_estimates: &[Vec<i64>],
    target_z: f64,
) -> Vec<usize> {
    if plan.is_empty() {
        return Vec::new();
    }
    let stats = item_stats(gate_estimates);
    let mut remaining: Vec<usize> = plan.to_vec();
    while !remaining.is_empty() {
        let totals = plan_scenario_totals(&remaining, gate_estimates);
        let (mean, sd) = mean_sd(&totals);
        let se = sd / (totals.len() as f64).sqrt();
        if mean + target_z * se <= request.budget as f64 {
            break;
        }
        // Drop the lowest utility per mean dollar (first minimum on
        // ties, matching Python's min()).
        let mut worst_pos = 0usize;
        for pos in 1..remaining.len() {
            let i = remaining[pos];
            let j = remaining[worst_pos];
            let ri = request.items[i].0 as f64 / stats[i].0;
            let rj = request.items[j].0 as f64 / stats[j].0;
            if ri < rj || (ri == rj && i < j) {
                worst_pos = pos;
            }
        }
        remaining.remove(worst_pos);
    }
    remaining
}

// --- The orchestrator ----------------------------------------------------------

pub struct OrchestratorResult {
    pub plan: Option<Vec<usize>>,
    pub calls: usize,
    pub path: String,
    pub at_risk: bool,
    pub slack: f64,
    pub sd: f64,
    pub se: f64,
    pub trimmed: usize,
}

/// Slack gate + joint-only-if-at-risk + certification + trim repair.
pub fn orchestrate(
    request: &Request,
    rng: &mut SplitMix64,
    seq_plan: &[usize],
    gate_estimates: &[Vec<i64>],
) -> OrchestratorResult {
    let (at_risk, slack, sd, se) = slack_gate(request, seq_plan, gate_estimates);
    let (mut plan, calls, base_path) = if at_risk {
        let (p, joint_calls) = joint_solve(request, gate_estimates, JOINT_Z);
        (
            p,
            COMPONENTS.len() + joint_calls,
            format!("joint-z={:.1}", JOINT_Z),
        )
    } else {
        (seq_plan.to_vec(), COMPONENTS.len(), "sequential".to_string())
    };
    let mut n_dropped = 0usize;
    for target_z in TRIM_ZS {
        let trimmed = trim_plan(request, &plan, gate_estimates, target_z);
        n_dropped += plan.len() - trimmed.len();
        plan = trimmed;
        if plan.is_empty() {
            break;
        }
        if certify(request, &plan, rng) {
            return OrchestratorResult {
                plan: Some(plan),
                calls,
                path: format!("{}+trim-z={:.1}", base_path, target_z),
                at_risk,
                slack,
                sd,
                se,
                trimmed: n_dropped,
            };
        }
    }
    OrchestratorResult {
        plan: None,
        calls,
        path: "no-plan".to_string(),
        at_risk,
        slack,
        sd,
        se,
        trimmed: n_dropped,
    }
}

// --- Experiment ------------------------------------------------------------------

/// Measured metrics for one run of the experiment. Field names match
/// the Python `run_experiment` result dict.
#[derive(Clone, Debug)]
pub struct Metrics {
    pub n_requests: usize,
    pub seed: u64,
    pub n_feasible: usize,
    pub sequential_overrun_rate: f64,
    pub sequential_cert_fail_rate: f64,
    pub sequential_resim_fail_rate: f64,
    pub always_joint_overrun_rate: f64,
    pub always_joint_mean_calls: f64,
    pub orchestrator_mean_calls: f64,
    pub orchestrator_call_ratio: f64,
    pub at_risk_rate: f64,
    pub gate_flagged_overrun_rate: f64,
    pub gate_safe_overrun_rate: f64,
    pub mean_items_trimmed: f64,
    pub orchestrator_released: usize,
    pub orchestrator_resim_reject_rate: f64,
    pub orchestrator_true_overrun_rate: f64,
    pub orchestrator_recovery_rate: f64,
    pub mean_utility_gap: f64,
    pub model_shift_overrun_rate: f64,
    pub mean_sequential_utility: f64,
    pub mean_exhaustive_utility: f64,
}

impl Metrics {
    /// JSON object (hand-built; floats with 17 significant digits).
    pub fn to_json(&self) -> String {
        let f = |x: f64| format!("{:.17e}", x);
        format!(
            "{{\"n_requests\": {}, \"seed\": {}, \"n_feasible\": {}, \
            \"sequential_overrun_rate\": {}, \"sequential_cert_fail_rate\": {}, \
            \"sequential_resim_fail_rate\": {}, \"always_joint_overrun_rate\": {}, \
            \"always_joint_mean_calls\": {}, \"orchestrator_mean_calls\": {}, \
            \"orchestrator_call_ratio\": {}, \"at_risk_rate\": {}, \
            \"gate_flagged_overrun_rate\": {}, \"gate_safe_overrun_rate\": {}, \
            \"mean_items_trimmed\": {}, \"orchestrator_released\": {}, \
            \"orchestrator_resim_reject_rate\": {}, \
            \"orchestrator_true_overrun_rate\": {}, \
            \"orchestrator_recovery_rate\": {}, \"mean_utility_gap\": {}, \
            \"model_shift_overrun_rate\": {}, \"mean_sequential_utility\": {}, \
            \"mean_exhaustive_utility\": {}}}",
            self.n_requests,
            self.seed,
            self.n_feasible,
            f(self.sequential_overrun_rate),
            f(self.sequential_cert_fail_rate),
            f(self.sequential_resim_fail_rate),
            f(self.always_joint_overrun_rate),
            f(self.always_joint_mean_calls),
            f(self.orchestrator_mean_calls),
            f(self.orchestrator_call_ratio),
            f(self.at_risk_rate),
            f(self.gate_flagged_overrun_rate),
            f(self.gate_safe_overrun_rate),
            f(self.mean_items_trimmed),
            self.orchestrator_released,
            f(self.orchestrator_resim_reject_rate),
            f(self.orchestrator_true_overrun_rate),
            f(self.orchestrator_recovery_rate),
            f(self.mean_utility_gap),
            f(self.model_shift_overrun_rate),
            f(self.mean_sequential_utility),
            f(self.mean_exhaustive_utility),
        )
    }
}

/// Run all policies on the same requests and compare. Draw order per
/// request is fixed and linear (request, sequential samples, gate
/// sample, orchestrator certification draws, sequential-certification
/// draw, sequential re-simulation draw, released-plan re-simulation
/// draw) and shared with the Python module.
pub fn run_experiment(n_requests: usize, seed: u64) -> Metrics {
    let mut rng = SplitMix64::new(seed);
    let mut feasible = 0usize;
    let mut sequential_overrun = 0usize;
    let mut sequential_cert_fail = 0usize;
    let mut sequential_resim_fail = 0usize;
    let mut always_joint_overrun = 0usize;
    let mut always_joint_calls = 0usize;
    let mut orchestrator_calls = 0usize;
    let mut orchestrator_released = 0usize;
    let mut orchestrator_resim_reject = 0usize;
    let mut orchestrator_true_overrun = 0usize;
    let mut orchestrator_recovered = 0usize;
    let mut utility_gap_sum = 0.0f64;
    let mut utility_gap_n = 0usize;
    let mut at_risk = 0usize;
    let mut at_risk_overrun = 0usize;
    let mut at_risk_n = 0usize;
    let mut safe_overrun = 0usize;
    let mut safe_n = 0usize;
    let mut trimmed_total = 0usize;
    let mut model_shift_overrun = 0usize;
    let mut sequential_utility_sum = 0i64;
    let mut exhaustive_utility_sum = 0i64;

    for _ in 0..n_requests {
        let request = generate_request(&mut rng);

        let (seq_plan, _seq_calls, _samples) = sequential_compose(&request, &mut rng);
        let seq_true = request.true_cost(&seq_plan);
        let seq_over = seq_true > request.budget;

        let gate_estimates = sample_estimates(&mut rng, &request.items, K_GATE);

        let (aj_plan, aj_calls) = always_joint(&request, &gate_estimates);
        let aj_over = request.true_cost(&aj_plan) > request.budget;

        let (exh_util, _exh_plan) = exhaustive_optimum(&request);
        let is_feasible = exh_util > 0;

        let orch = orchestrate(&request, &mut rng, &seq_plan, &gate_estimates);
        let orch_plan = orch.plan.clone();

        let seq_cert = certify(&request, &seq_plan, &mut rng);
        let seq_resim_fail = resimulate(&request, &seq_plan, &mut rng);

        let mut orch_reject = false;
        let mut orch_true_over = false;
        if let Some(ref plan) = orch_plan {
            orch_reject = resimulate(&request, plan, &mut rng);
            orch_true_over = request.true_cost(plan) > request.budget;
        }

        always_joint_calls += aj_calls;
        orchestrator_calls += orch.calls;
        at_risk += if orch.at_risk { 1 } else { 0 };
        trimmed_total += orch.trimmed;
        if is_feasible {
            feasible += 1;
            if seq_over {
                sequential_overrun += 1;
            }
            if !seq_cert {
                sequential_cert_fail += 1;
            }
            if seq_resim_fail {
                sequential_resim_fail += 1;
            }
            if aj_over {
                always_joint_overrun += 1;
            }
            if orch.at_risk {
                at_risk_n += 1;
                if seq_over {
                    at_risk_overrun += 1;
                }
            } else {
                safe_n += 1;
                if seq_over {
                    safe_overrun += 1;
                }
            }
            sequential_utility_sum += request.utility(&seq_plan);
            exhaustive_utility_sum += exh_util;
            if let Some(ref plan) = orch_plan {
                orchestrator_released += 1;
                orchestrator_recovered += 1;
                if orch_reject {
                    orchestrator_resim_reject += 1;
                }
                if orch_true_over {
                    orchestrator_true_overrun += 1;
                }
                if exh_util > 0 {
                    utility_gap_sum +=
                        (exh_util - request.utility(plan)) as f64 / exh_util as f64;
                }
                utility_gap_n += 1;
                let shifted: i64 = plan
                    .iter()
                    .map(|&i| round_half_up(request.items[i].1 as f64 * MODEL_SHIFT))
                    .sum();
                if shifted > request.budget {
                    model_shift_overrun += 1;
                }
            }
        }
    }

    let f = feasible as f64;
    let rel = orchestrator_released as f64;
    Metrics {
        n_requests,
        seed,
        n_feasible: feasible,
        sequential_overrun_rate: sequential_overrun as f64 / f,
        sequential_cert_fail_rate: sequential_cert_fail as f64 / f,
        sequential_resim_fail_rate: sequential_resim_fail as f64 / f,
        always_joint_overrun_rate: always_joint_overrun as f64 / f,
        always_joint_mean_calls: always_joint_calls as f64 / n_requests as f64,
        orchestrator_mean_calls: orchestrator_calls as f64 / n_requests as f64,
        orchestrator_call_ratio: orchestrator_calls as f64 / always_joint_calls as f64,
        at_risk_rate: at_risk as f64 / n_requests as f64,
        gate_flagged_overrun_rate: if at_risk_n > 0 {
            at_risk_overrun as f64 / at_risk_n as f64
        } else {
            0.0
        },
        gate_safe_overrun_rate: if safe_n > 0 {
            safe_overrun as f64 / safe_n as f64
        } else {
            0.0
        },
        mean_items_trimmed: trimmed_total as f64 / n_requests as f64,
        orchestrator_released,
        orchestrator_resim_reject_rate: if rel > 0.0 {
            orchestrator_resim_reject as f64 / rel
        } else {
            0.0
        },
        orchestrator_true_overrun_rate: if rel > 0.0 {
            orchestrator_true_overrun as f64 / rel
        } else {
            0.0
        },
        orchestrator_recovery_rate: orchestrator_recovered as f64 / f,
        mean_utility_gap: if utility_gap_n > 0 {
            utility_gap_sum / utility_gap_n as f64
        } else {
            0.0
        },
        model_shift_overrun_rate: if rel > 0.0 {
            model_shift_overrun as f64 / rel
        } else {
            0.0
        },
        mean_sequential_utility: sequential_utility_sum as f64 / f,
        mean_exhaustive_utility: exhaustive_utility_sum as f64 / f,
    }
}
