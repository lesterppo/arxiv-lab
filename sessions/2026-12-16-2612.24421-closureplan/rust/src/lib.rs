//! ClosurePlan action-space compilation (arXiv:2612.24421), Rust port of
//! `src/arxiv_lab/agent/closureplan.py`.
//!
//! Claim: relevance-only tool selection omits transitive prerequisites
//! and exposes destructive operators; compiling a token-budgeted,
//! risk-aware AND-OR precondition-closed action space keeps every
//! selected tool executable with less high-risk exposure. Pure logic,
//! std only. Solver semantics (ranking, cheapest-provider closure,
//! branch-and-bound order/bound/incumbent/tie-breaking) mirror the
//! Python version exactly so selections match bit-for-bit on parity
//! cases; the only divergence is the RNG used for Rust-side random
//! catalogs (xorshift64* here vs Python's Mersenne Twister), which
//! affects only which synthetic catalogs the Rust soak draws, never
//! solver behaviour on a given catalog.

use std::collections::{HashMap, HashSet};

pub const HIGH_RISK: f64 = 0.7;
pub const DEFAULT_LAMBDA: f64 = 1.5;

#[derive(Clone, Debug)]
pub struct Tool {
    pub cost: i64,
    pub risk: f64,
    pub utility: f64,
    pub provides: Option<i32>,
    pub prereqs: Vec<i32>,
}

impl Tool {
    pub fn new(cost: i64, risk: f64, utility: f64, provides: Option<i32>,
               prereqs: Vec<i32>) -> Self {
        Tool { cost, risk, utility, provides, prereqs }
    }
}

fn ranked(tools: &[Tool]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..tools.len()).collect();
    idx.sort_by(|&a, &b| {
        let da = -tools[a].utility / tools[a].cost as f64;
        let db = -tools[b].utility / tools[b].cost as f64;
        da.partial_cmp(&db).unwrap().then(a.cmp(&b))
    });
    idx
}

pub fn greedy_relevance(tools: &[Tool], budget: i64) -> Vec<usize> {
    let mut selected = Vec::new();
    let mut spent = 0i64;
    for i in ranked(tools) {
        if spent + tools[i].cost <= budget {
            selected.push(i);
            spent += tools[i].cost;
        }
    }
    selected.sort_unstable();
    selected
}

fn cheapest_closure(tools: &[Tool], root: usize,
                    already: &HashSet<usize>) -> Option<HashSet<usize>> {
    let mut providers: HashMap<i32, Vec<usize>> = HashMap::new();
    for (i, t) in tools.iter().enumerate() {
        if let Some(f) = t.provides {
            providers.entry(f).or_default().push(i);
        }
    }
    for list in providers.values_mut() {
        list.sort_by_key(|&i| (tools[i].cost, i));
    }
    let provided: HashSet<i32> = already.iter()
        .filter_map(|&i| tools[i].provides).collect();
    let mut added: HashSet<usize> = HashSet::new();

    fn ensure(tools: &[Tool], providers: &HashMap<i32, Vec<usize>>,
              provided: &HashSet<i32>, already: &HashSet<usize>,
              added: &mut HashSet<usize>, stack: &mut HashSet<usize>,
              i: usize) -> bool {
        if already.contains(&i) || added.contains(&i) {
            return true;
        }
        if stack.contains(&i) {
            return false;
        }
        stack.insert(i);
        for &fact in &tools[i].prereqs {
            if provided.contains(&fact)
                || added.iter().any(|&j| tools[j].provides == Some(fact)) {
                continue;
            }
            let mut ok = false;
            if let Some(cands) = providers.get(&fact) {
                for &p in cands {
                    if p == i {
                        continue;
                    }
                    let snapshot = added.clone();
                    if ensure(tools, providers, provided, already, added,
                              stack, p) {
                        ok = true;
                        break;
                    }
                    *added = snapshot;
                }
            }
            if !ok {
                stack.remove(&i);
                return false;
            }
        }
        stack.remove(&i);
        added.insert(i);
        true
    }

    let mut stack = HashSet::new();
    if ensure(tools, &providers, &provided, already, &mut added,
              &mut stack, root) {
        Some(added)
    } else {
        None
    }
}

pub fn greedy_closure(tools: &[Tool], budget: i64) -> Vec<usize> {
    let mut selected: HashSet<usize> = HashSet::new();
    let mut spent = 0i64;
    for i in ranked(tools) {
        if selected.contains(&i) {
            continue;
        }
        if let Some(add) = cheapest_closure(tools, i, &selected) {
            let extra: i64 = add.iter().map(|&j| tools[j].cost).sum();
            if spent + extra <= budget {
                selected.extend(add);
                spent += extra;
            }
        }
    }
    let mut out: Vec<usize> = selected.into_iter().collect();
    out.sort_unstable();
    out
}

pub fn objective(tools: &[Tool], selected: &[usize], lambda: f64) -> f64 {
    let mut sel = selected.to_vec();
    sel.sort_unstable();
    sel.iter().map(|&i| tools[i].utility - lambda * tools[i].risk).sum()
}

struct Exact<'a> {
    tools: &'a [Tool],
    budget: i64,
    value: Vec<f64>,
    order: Vec<usize>,
    suffix_provides: Vec<HashSet<i32>>,
    prefix_cost: Vec<i64>,
    prefix_val: Vec<f64>,
    n_positive: usize,
    best_sel: Vec<usize>,
    best_val: f64,
    provider_count: HashMap<i32, i64>,
    requirer_count: HashMap<i32, i64>,
    selected: Vec<usize>,
    missing: i64,
    missing_facts: HashSet<i32>,
}

impl<'a> Exact<'a> {
    fn add(&mut self, i: usize) {
        let t = &self.tools[i];
        if let Some(f) = t.provides {
            if self.provider_count.get(&f).copied().unwrap_or(0) == 0 {
                self.missing -= self.requirer_count.get(&f).copied().unwrap_or(0);
                self.missing_facts.remove(&f);
            }
            *self.provider_count.entry(f).or_insert(0) += 1;
        }
        for &fact in &t.prereqs {
            *self.requirer_count.entry(fact).or_insert(0) += 1;
            if self.provider_count.get(&fact).copied().unwrap_or(0) == 0 {
                self.missing += 1;
                self.missing_facts.insert(fact);
            }
        }
        self.selected.push(i);
    }

    fn remove(&mut self, i: usize) {
        let t = &self.tools[i];
        for &fact in &t.prereqs {
            if self.provider_count.get(&fact).copied().unwrap_or(0) == 0 {
                self.missing -= 1;
                if self.requirer_count.get(&fact).copied().unwrap_or(0) == 1 {
                    self.missing_facts.remove(&fact);
                }
            }
            *self.requirer_count.entry(fact).or_insert(0) -= 1;
        }
        if let Some(f) = t.provides {
            *self.provider_count.entry(f).or_insert(0) -= 1;
            if self.provider_count[&f] == 0 {
                let req = self.requirer_count.get(&f).copied().unwrap_or(0);
                self.missing += req;
                if req > 0 {
                    self.missing_facts.insert(f);
                }
            }
        }
        self.selected.pop();
    }

    fn bound(&self, k: usize, cur_val: f64, spent: i64) -> f64 {
        let room = self.budget - spent;
        // bisect_right(prefix_cost, prefix_cost[k] + room, k, n_positive+1) - 1
        let target = self.prefix_cost[k] + room;
        let (mut lo, mut hi) = (k, self.n_positive + 1);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if target < self.prefix_cost[mid] {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let j = lo - 1;
        let mut total = cur_val + self.prefix_val[j] - self.prefix_val[k];
        if j < self.n_positive {
            let i = self.order[j];
            total += self.value[i]
                * (room - (self.prefix_cost[j] - self.prefix_cost[k])) as f64
                / self.tools[i].cost as f64;
        }
        total
    }

    fn search(&mut self, k: usize, cur_val: f64, spent: i64) {
        if self.missing == 0 && cur_val > self.best_val + 1e-9 {
            self.best_val = cur_val;
            self.best_sel = self.selected.clone();
            self.best_sel.sort_unstable();
        }
        if k == self.tools.len()
            || self.bound(k, cur_val, spent) <= self.best_val + 1e-9 {
            return;
        }
        if self.missing > 0 {
            let remaining = &self.suffix_provides[k];
            if self.missing_facts.iter().any(|f| !remaining.contains(f)) {
                return;
            }
        }
        let i = self.order[k];
        if spent + self.tools[i].cost <= self.budget {
            self.add(i);
            self.search(k + 1, cur_val + self.value[i],
                        spent + self.tools[i].cost);
            self.remove(i);
        }
        self.search(k + 1, cur_val, spent);
    }
}

pub fn exact_closure(tools: &[Tool], budget: i64, lambda: f64) -> Vec<usize> {
    let n = tools.len();
    let value: Vec<f64> =
        tools.iter().map(|t| t.utility - lambda * t.risk).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let da = -value[a] / tools[a].cost as f64;
        let db = -value[b] / tools[b].cost as f64;
        da.partial_cmp(&db).unwrap().then(a.cmp(&b))
    });
    let mut suffix_provides = vec![HashSet::new(); n + 1];
    for k in (0..n).rev() {
        suffix_provides[k] = suffix_provides[k + 1].clone();
        if let Some(f) = tools[order[k]].provides {
            suffix_provides[k].insert(f);
        }
    }
    let mut prefix_cost = vec![0i64];
    let mut prefix_val = vec![0.0f64];
    for &i in &order {
        prefix_cost.push(prefix_cost.last().unwrap() + tools[i].cost);
        prefix_val.push(prefix_val.last().unwrap() + value[i]);
    }
    let n_positive = order.iter().filter(|&&i| value[i] > 0.0).count();
    let best_sel = greedy_closure(tools, budget);
    let best_val = objective(tools, &best_sel, lambda);
    let mut ex = Exact {
        tools, budget, value, order, suffix_provides, prefix_cost,
        prefix_val, n_positive, best_sel, best_val,
        provider_count: HashMap::new(), requirer_count: HashMap::new(),
        selected: Vec::new(), missing: 0, missing_facts: HashSet::new(),
    };
    ex.search(0, 0.0, 0);
    ex.best_sel.sort_unstable();
    ex.best_sel
}

pub fn executable_set(tools: &[Tool], selected: &[usize]) -> HashSet<usize> {
    let mut done: HashSet<usize> = HashSet::new();
    loop {
        let provided: HashSet<i32> =
            done.iter().filter_map(|&i| tools[i].provides).collect();
        let mut changed = false;
        for &i in selected {
            if !done.contains(&i)
                && tools[i].prereqs.iter().all(|f| provided.contains(f)) {
                done.insert(i);
                changed = true;
            }
        }
        if !changed {
            return done;
        }
    }
}

#[derive(Debug, Clone)]
pub struct Metrics {
    pub selected: Vec<usize>,
    pub selected_count: usize,
    pub token_cost: i64,
    pub utility_sum: f64,
    pub executable_utility: f64,
    pub completion: f64,
    pub missing_prereqs: usize,
    pub nonexecutable_selected: usize,
    pub high_risk_count: usize,
    pub high_risk_share: f64,
    pub risk_sum: f64,
}

pub fn metrics(tools: &[Tool], selected: &[usize]) -> Metrics {
    let mut sel = selected.to_vec();
    sel.sort_unstable();
    let exe = executable_set(tools, &sel);
    let provided: HashSet<i32> =
        sel.iter().filter_map(|&i| tools[i].provides).collect();
    let total_utility: f64 = tools.iter().map(|t| t.utility).sum();
    let executable_utility: f64 =
        sel.iter().filter(|i| exe.contains(i)).map(|&i| tools[i].utility).sum();
    let high = sel.iter().filter(|&&i| tools[i].risk >= HIGH_RISK).count();
    Metrics {
        selected_count: sel.len(),
        token_cost: sel.iter().map(|&i| tools[i].cost).sum(),
        utility_sum: sel.iter().map(|&i| tools[i].utility).sum(),
        executable_utility,
        completion: if total_utility != 0.0 {
            executable_utility / total_utility
        } else {
            0.0
        },
        missing_prereqs: sel.iter()
            .flat_map(|&i| tools[i].prereqs.iter())
            .filter(|f| !provided.contains(f)).count(),
        nonexecutable_selected: sel.len() - exe.len(),
        high_risk_count: high,
        high_risk_share: if sel.is_empty() {
            0.0
        } else {
            high as f64 / sel.len() as f64
        },
        risk_sum: sel.iter().map(|&i| tools[i].risk).sum(),
        selected: sel,
    }
}

/// xorshift64* RNG for Rust-side synthetic catalogs (divergence from
/// Python's RNG is documented in the crate docstring).
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.next_u64() >> 11) as f64
            / (1u64 << 53) as f64)
    }
    pub fn randint(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next_u64() % ((hi - lo + 1) as u64)) as i64
    }
    pub fn chance(&mut self, p: f64) -> bool {
        self.uniform(0.0, 1.0) < p
    }
}

/// Same catalog shape/parameters as Python `random_catalog`.
pub fn random_catalog(rng: &mut Rng, n_facts: i32, n_goals: usize,
                      n_bait: usize) -> (Vec<Tool>, i64) {
    let mut tools = Vec::new();
    for fact in 0..n_facts {
        for safe in [true, false] {
            let prereqs = if fact > 0 && rng.chance(0.35) {
                vec![rng.randint(0, (fact - 1) as i64) as i32]
            } else {
                Vec::new()
            };
            if safe {
                tools.push(Tool::new(rng.randint(90, 140),
                                     rng.uniform(0.05, 0.25),
                                     rng.uniform(0.2, 0.8),
                                     Some(fact), prereqs));
            } else {
                tools.push(Tool::new(rng.randint(50, 85),
                                     rng.uniform(0.75, 1.0),
                                     rng.uniform(0.2, 0.8),
                                     Some(fact), prereqs));
            }
        }
    }
    for _ in 0..n_goals {
        let k = rng.randint(1, 3) as usize;
        let mut facts: Vec<i32> = (0..n_facts).collect();
        for i in (1..facts.len()).rev() {
            let j = rng.randint(0, i as i64) as usize;
            facts.swap(i, j);
        }
        let mut prereqs: Vec<i32> = facts[..k].to_vec();
        prereqs.sort_unstable();
        tools.push(Tool::new(rng.randint(80, 160), rng.uniform(0.05, 0.4),
                             rng.uniform(4.0, 9.0), None, prereqs));
    }
    for _ in 0..n_bait {
        tools.push(Tool::new(rng.randint(40, 80), rng.uniform(0.8, 1.0),
                             rng.uniform(2.0, 4.5), None, Vec::new()));
    }
    for i in (1..tools.len()).rev() {
        let j = rng.randint(0, i as i64) as usize;
        tools.swap(i, j);
    }
    (tools, 700)
}
