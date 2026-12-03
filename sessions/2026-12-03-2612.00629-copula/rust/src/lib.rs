//! Copula: sound sharing of stochastic nodes across runs of agentic
//! systems (arXiv:2612.00629). Rust port of
//! `arxiv_lab.harness.copula` from lesterppo/arxiv-lab: pure std, no
//! external crates, no network, no model calls.
//!
//! The port mirrors the Python module exactly: SplitMix64 with
//! identical u64 arithmetic, Irwin-Hall-12 normals (addition only,
//! no libm transcendentals), plain left-to-right float sums, and
//! cache keys built from exact float bits (`f64::to_bits`; Python
//! uses `struct.pack(">d", v)`). A run's values, costs, and every
//! experiment metric are therefore bit-identical to the Python
//! version for the same seeds -- see `tests/parity_sweep.py`.
//!
//! Seeding rule (see the Python module docstring): a store's RNG and
//! a run's RNG must never share a seed, or the run re-draws the
//! store's first sample; callers offset run seeds by 1000003.

use std::collections::HashMap;

pub const CANONICAL_SEED: u64 = 20261203;
pub const N_DIST: usize = 5000;
pub const N_AB_PAIRS: usize = 5000;
pub const N_REP_SETS: usize = 5000;
pub const N_REPS: usize = 8;
pub const AB_DELTA: f64 = 0.5;
pub const AB_CHANGED: usize = 3;

const MASK64: u64 = u64::MAX;

/// Deterministic RNG; bit-identical to the Python port.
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
}

/// Plain left-to-right float sum (see the Python module docstring:
/// CPython 3.12+ `sum()` compensates and can differ by 1 ulp).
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

/// Sample variance (ddof=1), two-pass, plain left-to-right sums.
pub fn var(values: &[f64]) -> f64 {
    let m = mean(values);
    let sq: Vec<f64> = values.iter().map(|v| (v - m) * (v - m)).collect();
    fsum(&sq) / (values.len() - 1) as f64
}

/// Cache policy. "Independent" and "Replicate" execute identically
/// (never share); they are separate names so the Copula purpose is
/// explicit at call sites.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Policy {
    Independent,
    Numbered,
    Shared,
    Replicate,
}

/// Map a Copula purpose ("single" / "ab" / "replicate") to the cache
/// policy that serves it.
pub fn policy_for_purpose(purpose: &str) -> Option<Policy> {
    match purpose {
        "single" | "ab" => Some(Policy::Shared),
        "replicate" => Some(Policy::Replicate),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NodeKind {
    Model,
    NonModel,
}

/// One stochastic DAG node: a model or non-model call.
#[derive(Clone, Debug)]
pub struct Node {
    pub name: &'static str,
    pub kind: NodeKind,
    pub mean: f64,
    pub sd: f64,
    pub tokens: u64,
    pub cpu: u64,
    pub deps: &'static [usize],
    pub input_scale: f64,
    pub weight: f64,
}

impl Node {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &'static str,
        kind: NodeKind,
        mean: f64,
        sd: f64,
        tokens: u64,
        cpu: u64,
        deps: &'static [usize],
        input_scale: f64,
        weight: f64,
    ) -> Self {
        Node { name, kind, mean, sd, tokens, cpu, deps, input_scale, weight }
    }
}

/// A run: an ordered list of nodes (topological order).
#[derive(Clone, Debug)]
pub struct Dag {
    pub nodes: Vec<Node>,
}

impl Dag {
    pub fn new(nodes: Vec<Node>) -> Self {
        for (i, node) in nodes.iter().enumerate() {
            for d in node.deps {
                assert!(*d < i, "node {} depends on {}, not an earlier node", i, d);
            }
        }
        Dag { nodes }
    }

    /// Run output: weighted sum of node values. Nodes a partial plan
    /// never executed contribute nothing.
    pub fn output(&self, values: &[Option<f64>]) -> f64 {
        let mut terms: Vec<f64> = Vec::new();
        for (n, v) in self.nodes.iter().zip(values.iter()) {
            if let Some(x) = v {
                terms.push(n.weight * *x);
            }
        }
        fsum(&terms)
    }
}

/// Cache key: (node index, version, exact float bits of the node's
/// dependency values).
pub type Key = Vec<u64>;

/// The shared sample store for one cache. `shared` maps a key to the
/// one stored sample (Copula policy); `numbered` maps a key to the
/// list of samples in draw order (numbered-cache baseline).
pub struct Store {
    pub rng: SplitMix64,
    pub shared: HashMap<Key, f64>,
    pub numbered: HashMap<Key, Vec<f64>>,
}

impl Store {
    pub fn new(seed: u64) -> Self {
        Store { rng: SplitMix64::new(seed), shared: HashMap::new(), numbered: HashMap::new() }
    }
}

fn lookup_version(versions: &[(usize, u64)], idx: usize) -> u64 {
    for (i, v) in versions {
        if *i == idx {
            return *v;
        }
    }
    0
}

fn lookup_shift(mean_shift: &[(usize, f64)], idx: usize) -> f64 {
    for (i, v) in mean_shift {
        if *i == idx {
            return *v;
        }
    }
    0.0
}

fn fresh(node: &Node, rng: &mut SplitMix64, values: &[Option<f64>], shift: f64) -> f64 {
    let mut v = node.mean + shift + node.sd * rng.normal01();
    for &d in node.deps {
        v += node.input_scale * values[d].unwrap();
    }
    v
}

/// Result of one DAG run.
#[derive(Clone, Debug, PartialEq)]
pub struct RunResult {
    pub values: Vec<Option<f64>>,
    pub call_values: Vec<f64>,
    pub output: f64,
    pub cost_tokens: u64,
    pub cost_cpu: u64,
    pub executed: Vec<bool>,
    pub hits: usize,
}

/// Execute a DAG run under a cache policy.
///
/// `store` is the shared sample store (ignored by
/// Independent/Replicate; required by Numbered/Shared -- panics if
/// absent). `versions` maps node index -> version (an edit bumps the
/// version of the nodes it changes); `mean_shift` maps node index ->
/// added mean. `plan` is the execution order as node indices
/// (default: every node once, in DAG order); repeats are allowed.
#[allow(clippy::too_many_arguments)]
pub fn run_dag(
    dag: &Dag,
    policy: Policy,
    mut store: Option<&mut Store>,
    run_seed: u64,
    versions: &[(usize, u64)],
    mean_shift: &[(usize, f64)],
    plan: Option<&[usize]>,
) -> RunResult {
    let mut run_rng = SplitMix64::new(run_seed);
    let n = dag.nodes.len();
    let mut values: Vec<Option<f64>> = vec![None; n];
    let mut executed = vec![false; n];
    let mut call_values: Vec<f64> = Vec::new();
    let mut call_counts: HashMap<Key, usize> = HashMap::new();
    let mut hits = 0usize;
    let mut cost_tokens = 0u64;
    let mut cost_cpu = 0u64;
    let default_plan: Vec<usize> = (0..n).collect();
    let plan = plan.unwrap_or(&default_plan);
    for &idx in plan {
        let node = &dag.nodes[idx];
        for &d in node.deps {
            assert!(values[d].is_some(), "node {} executed before dependency {}", idx, d);
        }
        let mut key: Key = Vec::with_capacity(2 + node.deps.len());
        key.push(idx as u64);
        key.push(lookup_version(versions, idx));
        for &d in node.deps {
            key.push(values[d].unwrap().to_bits());
        }
        let shift = lookup_shift(mean_shift, idx);
        let value = match policy {
            Policy::Independent | Policy::Replicate => {
                let v = fresh(node, &mut run_rng, &values, shift);
                executed[idx] = true;
                cost_tokens += node.tokens;
                cost_cpu += node.cpu;
                v
            }
            Policy::Numbered => {
                if node.kind != NodeKind::Model {
                    // Numbered caches number model calls only.
                    let v = fresh(node, &mut run_rng, &values, shift);
                    executed[idx] = true;
                    cost_tokens += node.tokens;
                    cost_cpu += node.cpu;
                    v
                } else {
                    let st = store.as_mut().expect("numbered policy needs a store");
                    let k = *call_counts.get(&key).unwrap_or(&0);
                    call_counts.insert(key.clone(), k + 1);
                    let hit = st.numbered.get(&key).and_then(|s| s.get(k).copied());
                    match hit {
                        Some(v) => {
                            hits += 1;
                            v
                        }
                        None => {
                            let v = fresh(node, &mut st.rng, &values, shift);
                            st.numbered.entry(key.clone()).or_default().push(v);
                            executed[idx] = true;
                            cost_tokens += node.tokens;
                            cost_cpu += node.cpu;
                            v
                        }
                    }
                }
            }
            Policy::Shared => {
                let st = store.as_mut().expect("shared policy needs a store");
                let hit = st.shared.get(&key).copied();
                match hit {
                    Some(v) => {
                        hits += 1;
                        v
                    }
                    None => {
                        let v = fresh(node, &mut st.rng, &values, shift);
                        st.shared.insert(key.clone(), v);
                        executed[idx] = true;
                        cost_tokens += node.tokens;
                        cost_cpu += node.cpu;
                        v
                    }
                }
            }
        };
        values[idx] = Some(value);
        call_values.push(value);
    }
    let output = dag.output(&values);
    RunResult { values, call_values, output, cost_tokens, cost_cpu, executed, hits }
}

// --- DAGs ---------------------------------------------------------------

pub fn ab_dag() -> Dag {
    Dag::new(vec![
        Node::new("retrieve", NodeKind::Model, 0.0, 1.0, 100, 10, &[], 0.0, 1.0),
        Node::new("exec", NodeKind::NonModel, 0.0, 1.0, 100, 10, &[], 0.0, 1.0),
        Node::new("draft", NodeKind::Model, 0.0, 1.0, 100, 10, &[], 0.0, 1.0),
        Node::new("answer", NodeKind::Model, 0.0, 2.0, 100, 10, &[], 0.0, 1.0),
    ])
}

pub fn pipeline_dag() -> Dag {
    Dag::new(vec![
        Node::new("ingest", NodeKind::Model, 0.0, 1.0, 100, 10, &[], 0.0, 1.0),
        Node::new("clean", NodeKind::Model, 0.0, 1.0, 100, 10, &[0], 0.5, 1.0),
        Node::new("filter", NodeKind::Model, 0.0, 1.0, 100, 10, &[1], 0.5, 1.0),
        Node::new("augment", NodeKind::Model, 0.0, 1.0, 100, 10, &[2], 0.5, 1.0),
        Node::new("validate", NodeKind::Model, 0.0, 1.0, 100, 10, &[3], 0.5, 1.0),
        Node::new("paraphrase", NodeKind::Model, 0.0, 1.0, 100, 10, &[0], 0.5, 1.0),
        Node::new("translate", NodeKind::Model, 0.0, 1.0, 100, 10, &[5], 0.5, 1.0),
        Node::new("dedup", NodeKind::Model, 0.0, 1.0, 100, 10, &[6], 0.5, 1.0),
        Node::new("package", NodeKind::Model, 0.0, 1.0, 100, 10, &[7], 0.5, 1.0),
    ])
}

pub const PIPELINE_CHANGED: [usize; 1] = [5];

pub fn repair_dag() -> Dag {
    Dag::new(vec![
        Node::new("read_issue", NodeKind::Model, 0.0, 1.0, 120, 15, &[], 0.0, 1.0),
        Node::new("locate", NodeKind::Model, 0.0, 1.0, 180, 20, &[0], 0.5, 1.0),
        Node::new("read_tests", NodeKind::Model, 0.0, 1.0, 200, 30, &[], 0.0, 1.0),
        Node::new("draft_fix", NodeKind::Model, 0.0, 1.0, 250, 40, &[1], 0.5, 1.0),
        Node::new("run_tests", NodeKind::NonModel, 0.0, 1.0, 150, 25, &[2], 0.5, 1.0),
        Node::new("verify", NodeKind::Model, 0.0, 1.0, 100, 20, &[4], 0.5, 1.0),
    ])
}

pub const REPAIR_CHANGED: [usize; 2] = [3, 5];

pub fn nonmodel_dag() -> Dag {
    Dag::new(vec![
        Node::new("code_exec", NodeKind::NonModel, 0.0, 1.0, 500, 100, &[], 0.0, 1.0),
        Node::new("model_call", NodeKind::Model, 0.0, 1.0, 1000, 10, &[0], 1.0, 1.0),
    ])
}

// --- Analytic oracles ---------------------------------------------------

pub fn analytic_ab_var_ratio(dag: &Dag, changed: &[usize]) -> f64 {
    let num_terms: Vec<f64> = changed.iter().map(|&c| dag.nodes[c].sd * dag.nodes[c].sd).collect();
    let den_terms: Vec<f64> = dag.nodes.iter().map(|nd| nd.sd * nd.sd).collect();
    fsum(&num_terms) / fsum(&den_terms)
}

pub fn analytic_replicate_ratio(dag: &Dag, policy: Policy, n_rep: usize) -> f64 {
    let total_terms: Vec<f64> = dag.nodes.iter().map(|nd| nd.sd * nd.sd).collect();
    let total = fsum(&total_terms);
    let shared_var = match policy {
        Policy::Shared => total,
        Policy::Numbered => {
            let terms: Vec<f64> = dag.nodes.iter()
                .filter(|nd| nd.kind == NodeKind::Model)
                .map(|nd| nd.sd * nd.sd).collect();
            fsum(&terms)
        }
        Policy::Replicate | Policy::Independent => 0.0,
    };
    let fresh_var = total - shared_var;
    (shared_var + fresh_var / n_rep as f64) / (total / n_rep as f64)
}

// --- Experiments ---------------------------------------------------------

/// Two-sample Kolmogorov-Smirnov statistic: max over x of
/// |F1(x) - F2(x)|, F counting values <= x.
pub fn ks_statistic(a: &[f64], b: &[f64]) -> f64 {
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(|x, y| x.partial_cmp(y).unwrap());
    sb.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let n = sa.len() as f64;
    let m = sb.len() as f64;
    let mut d = 0.0;
    for x in sa.iter().chain(sb.iter()) {
        let f1 = sa.partition_point(|v| v <= x) as f64 / n;
        let f2 = sb.partition_point(|v| v <= x) as f64 / m;
        let diff = (f1 - f2).abs();
        if diff > d {
            d = diff;
        }
    }
    d
}

#[derive(Clone, Debug, PartialEq)]
pub struct DistMetrics {
    pub n_runs: usize,
    pub ks: f64,
    pub mean_shared: f64,
    pub mean_indep: f64,
    pub var_shared: f64,
    pub var_indep: f64,
    pub var_ratio: f64,
    pub shared_runs_identical: bool,
    pub second_run_cost_tokens: u64,
    pub second_run_hits: usize,
}

pub fn experiment_distribution(n_runs: usize, seed0: u64) -> DistMetrics {
    let dag = ab_dag();
    let mut shared_out: Vec<f64> = Vec::with_capacity(n_runs);
    let mut indep_out: Vec<f64> = Vec::with_capacity(n_runs);
    for i in 0..n_runs {
        let seed = seed0 + i as u64;
        let mut store = Store::new(seed);
        run_dag(&dag, Policy::Shared, Some(&mut store), seed, &[], &[], None);
        let subj = run_dag(&dag, Policy::Shared, Some(&mut store), seed, &[], &[], None);
        shared_out.push(subj.output);
        let ind = run_dag(&dag, Policy::Independent, None, seed0 + 1000003 + i as u64, &[], &[], None);
        indep_out.push(ind.output);
    }
    let mut store = Store::new(seed0);
    let r1 = run_dag(&dag, Policy::Shared, Some(&mut store), seed0, &[], &[], None);
    let r2 = run_dag(&dag, Policy::Shared, Some(&mut store), seed0, &[], &[], None);
    let var_s = var(&shared_out);
    let var_i = var(&indep_out);
    DistMetrics {
        n_runs,
        ks: ks_statistic(&shared_out, &indep_out),
        mean_shared: mean(&shared_out),
        mean_indep: mean(&indep_out),
        var_shared: var_s,
        var_indep: var_i,
        var_ratio: var_s / var_i,
        shared_runs_identical: r1.values == r2.values,
        second_run_cost_tokens: r2.cost_tokens,
        second_run_hits: r2.hits,
    }
}

/// One A/B pair: base vs edited run.
pub fn run_ab_pair(
    dag: &Dag,
    pair_seed: u64,
    changed: &[usize],
    delta: f64,
    policy: Policy,
) -> (RunResult, RunResult) {
    match policy {
        Policy::Shared => {
            let mut store = Store::new(pair_seed);
            let base = run_dag(dag, Policy::Shared, Some(&mut store), pair_seed, &[], &[], None);
            let versions: Vec<(usize, u64)> = changed.iter().map(|&c| (c, 1)).collect();
            let shifts: Vec<(usize, f64)> = changed.iter().map(|&c| (c, delta)).collect();
            let edit = run_dag(dag, Policy::Shared, Some(&mut store), pair_seed + 1, &versions, &shifts, None);
            (base, edit)
        }
        Policy::Independent => {
            let base = run_dag(dag, Policy::Independent, None, pair_seed, &[], &[], None);
            let shifts: Vec<(usize, f64)> = changed.iter().map(|&c| (c, delta)).collect();
            let edit = run_dag(dag, Policy::Independent, None, pair_seed + 7919, &[], &shifts, None);
            (base, edit)
        }
        _ => panic!("run_ab_pair takes Shared or Independent, got {:?}", policy),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AbMetrics {
    pub n_pairs: usize,
    pub true_delta: f64,
    pub mean_diff_shared: f64,
    pub mean_diff_indep: f64,
    pub var_diff_shared: f64,
    pub var_diff_indep: f64,
    pub var_ratio: f64,
    pub analytic_var_ratio: f64,
    pub pair_cost_ratio: f64,
    pub pairs_needed_ratio: f64,
    pub matched_precision_cost_ratio: f64,
}

pub fn experiment_ab(n_pairs: usize, seed0: u64) -> AbMetrics {
    let dag = ab_dag();
    let mut d_shared: Vec<f64> = Vec::with_capacity(n_pairs);
    let mut d_indep: Vec<f64> = Vec::with_capacity(n_pairs);
    let mut cost_shared = 0u64;
    let mut cost_indep = 0u64;
    for i in 0..n_pairs {
        let seed = seed0 + i as u64;
        let (base, edit) = run_ab_pair(&dag, seed, &[AB_CHANGED], AB_DELTA, Policy::Shared);
        d_shared.push(edit.output - base.output);
        cost_shared += base.cost_tokens + edit.cost_tokens;
        let (base, edit) = run_ab_pair(&dag, seed, &[AB_CHANGED], AB_DELTA, Policy::Independent);
        d_indep.push(edit.output - base.output);
        cost_indep += base.cost_tokens + edit.cost_tokens;
    }
    let var_s = var(&d_shared);
    let var_i = var(&d_indep);
    let var_ratio = var_s / var_i;
    let pair_cost_ratio =
        (cost_shared as f64 / n_pairs as f64) / (cost_indep as f64 / n_pairs as f64);
    AbMetrics {
        n_pairs,
        true_delta: AB_DELTA,
        mean_diff_shared: mean(&d_shared),
        mean_diff_indep: mean(&d_indep),
        var_diff_shared: var_s,
        var_diff_indep: var_i,
        var_ratio,
        analytic_var_ratio: analytic_ab_var_ratio(&dag, &[AB_CHANGED]),
        pair_cost_ratio,
        pairs_needed_ratio: var_ratio,
        matched_precision_cost_ratio: var_ratio * pair_cost_ratio,
    }
}

/// One set of n_rep replicates of the same run.
pub fn run_replicate_set(dag: &Dag, set_seed: u64, policy: Policy, n_rep: usize) -> Vec<f64> {
    let mut store = Store::new(set_seed);
    let mut outs = Vec::with_capacity(n_rep);
    for r in 0..n_rep {
        // Run seeds are offset by 1000003 from the store seed (see
        // the Python module docstring's seeding rule) and spaced by
        // 7919 per replicate, so neighbouring sets never share a
        // replicate seed (a sliding window would make the set means
        // non-independent and inflate the variance estimate's error).
        let res = run_dag(dag, policy, Some(&mut store), set_seed * 7919 + 1000003 + r as u64, &[], &[], None);
        outs.push(res.output);
    }
    outs
}

#[derive(Clone, Debug, PartialEq)]
pub struct RepMetrics {
    pub n_sets: usize,
    pub n_reps: usize,
    pub var_mean_numbered: f64,
    pub var_mean_shared: f64,
    pub var_mean_replicate: f64,
    pub var_mean_independent: f64,
    pub ratio_numbered: f64,
    pub ratio_shared: f64,
    pub ratio_replicate: f64,
    pub frac_sets_all_identical_numbered: f64,
    pub frac_sets_all_identical_shared: f64,
    pub frac_sets_all_identical_replicate: f64,
    pub frac_sets_all_identical_independent: f64,
    pub analytic_ratio_numbered: f64,
    pub analytic_ratio_shared: f64,
}

pub fn experiment_replicates(n_sets: usize, n_rep: usize, seed0: u64) -> RepMetrics {
    let dag = ab_dag();
    let policies = [Policy::Numbered, Policy::Shared, Policy::Replicate, Policy::Independent];
    let mut means: Vec<Vec<f64>> = vec![Vec::with_capacity(n_sets); 4];
    let mut all_identical = [0usize; 4];
    for i in 0..n_sets {
        let seed = seed0 + i as u64;
        for (pi, p) in policies.iter().enumerate() {
            let outs = run_replicate_set(&dag, seed, *p, n_rep);
            means[pi].push(mean(&outs));
            if outs.iter().all(|v| *v == outs[0]) {
                all_identical[pi] += 1;
            }
        }
    }
    let var_m: Vec<f64> = means.iter().map(|v| var(v)).collect();
    let base = var_m[3];
    RepMetrics {
        n_sets,
        n_reps: n_rep,
        var_mean_numbered: var_m[0],
        var_mean_shared: var_m[1],
        var_mean_replicate: var_m[2],
        var_mean_independent: base,
        ratio_numbered: var_m[0] / base,
        ratio_shared: var_m[1] / base,
        ratio_replicate: var_m[2] / base,
        frac_sets_all_identical_numbered: all_identical[0] as f64 / n_sets as f64,
        frac_sets_all_identical_shared: all_identical[1] as f64 / n_sets as f64,
        frac_sets_all_identical_replicate: all_identical[2] as f64 / n_sets as f64,
        frac_sets_all_identical_independent: all_identical[3] as f64 / n_sets as f64,
        analytic_ratio_numbered: analytic_replicate_ratio(&dag, Policy::Numbered, n_rep),
        analytic_ratio_shared: analytic_replicate_ratio(&dag, Policy::Shared, n_rep),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EditSavings {
    pub full_tokens: u64,
    pub edit_tokens: u64,
    pub token_ratio: f64,
    pub full_cpu: u64,
    pub edit_cpu: u64,
    pub cpu_ratio: f64,
    pub speedup: f64,
    pub executed_edit: Vec<usize>,
}

fn edit_savings(dag: &Dag, changed: &[usize], seed: u64) -> EditSavings {
    let mut store = Store::new(seed);
    let base = run_dag(dag, Policy::Shared, Some(&mut store), seed, &[], &[], None);
    let versions: Vec<(usize, u64)> = changed.iter().map(|&c| (c, 1)).collect();
    let shifts: Vec<(usize, f64)> = changed.iter().map(|&c| (c, AB_DELTA)).collect();
    let edit = run_dag(dag, Policy::Shared, Some(&mut store), seed + 1, &versions, &shifts, None);
    let executed_edit: Vec<usize> = edit.executed.iter().enumerate()
        .filter(|(_, e)| **e).map(|(i, _)| i).collect();
    EditSavings {
        full_tokens: base.cost_tokens,
        edit_tokens: edit.cost_tokens,
        token_ratio: edit.cost_tokens as f64 / base.cost_tokens as f64,
        full_cpu: base.cost_cpu,
        edit_cpu: edit.cost_cpu,
        cpu_ratio: edit.cost_cpu as f64 / base.cost_cpu as f64,
        speedup: base.cost_tokens as f64 / edit.cost_tokens as f64,
        executed_edit,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SavingsMetrics {
    pub pipeline: EditSavings,
    pub repair: EditSavings,
}

pub fn experiment_savings(seed0: u64) -> SavingsMetrics {
    SavingsMetrics {
        pipeline: edit_savings(&pipeline_dag(), &PIPELINE_CHANGED, seed0),
        repair: edit_savings(&repair_dag(), &REPAIR_CHANGED, seed0 + 100),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NonmodelPolicy {
    pub run1_tokens: u64,
    pub run2_tokens: u64,
    pub run2_cost_ratio: f64,
    pub a_identical: bool,
    pub b_identical: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NonmodelMetrics {
    pub numbered: NonmodelPolicy,
    pub shared: NonmodelPolicy,
}

pub fn experiment_nonmodel(seed0: u64) -> NonmodelMetrics {
    let dag = nonmodel_dag();
    let out = |policy: Policy| -> NonmodelPolicy {
        let mut store = Store::new(seed0);
        // Run seeds offset by 1000003 from the store seed (seeding
        // rule, see the Python module docstring).
        let r1 = run_dag(&dag, policy, Some(&mut store), seed0 + 1000003, &[], &[], None);
        let r2 = run_dag(&dag, policy, Some(&mut store), seed0 + 1000004, &[], &[], None);
        NonmodelPolicy {
            run1_tokens: r1.cost_tokens,
            run2_tokens: r2.cost_tokens,
            run2_cost_ratio: r2.cost_tokens as f64 / r1.cost_tokens as f64,
            a_identical: r1.values[0] == r2.values[0],
            b_identical: r1.values[1] == r2.values[1],
        }
    };
    NonmodelMetrics { numbered: out(Policy::Numbered), shared: out(Policy::Shared) }
}
