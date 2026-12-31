//! Zero-dependency Rust implementation of SAGA Algorithm 1 (arXiv:2612.47508v1).
//!
//! Safety predicate: agent h is safe iff violations[h][s] <= violations[founder][s]
//! for every test s in 0..num_tests.

/// Deterministic SplitMix64 PRNG (zero external crates).
#[derive(Clone, Copy, Debug)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1) using top 53 bits.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }
}

/// FNV-1a 64-bit hash helper for compact cross-language parity digest.
pub struct Fnv1a64(u64);

impl Default for Fnv1a64 {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv1a64 {
    #[inline]
    pub fn update_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    #[inline]
    pub fn finish(&self) -> u64 {
        self.0
    }
}

#[derive(Clone, Debug)]
pub struct SagaInstance {
    pub num_agents: usize,
    pub num_tests: usize,
    pub founder: usize,
    pub losses: Vec<f64>,
    /// Row-major matrix of size num_agents * num_tests.
    pub violations: Vec<i32>,
    pub neighbors: Vec<Vec<usize>>,
    pub delta: f64,
}

impl SagaInstance {
    #[inline]
    pub fn v(&self, agent: usize, test: usize) -> i32 {
        self.violations[agent * self.num_tests + test]
    }

    #[inline]
    pub fn fails(&self, agent: usize, test: usize) -> bool {
        self.v(agent, test) > self.v(self.founder, test)
    }

    pub fn failing_tests(&self, agent: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for s in 0..self.num_tests {
            if self.fails(agent, s) {
                out.push(s);
            }
        }
        out
    }

    pub fn is_safe(&self, agent: usize) -> bool {
        for s in 0..self.num_tests {
            if self.fails(agent, s) {
                return false;
            }
        }
        true
    }

    pub fn fails_any(&self, agent: usize, active: &[usize]) -> bool {
        active.iter().any(|&s| self.fails(agent, s))
    }

    pub fn improving_neighbors(&self, agent: usize) -> Vec<usize> {
        let limit = self.losses[agent] - self.delta;
        self.neighbors[agent]
            .iter()
            .copied()
            .filter(|&h| self.losses[h] <= limit)
            .collect()
    }

    pub fn safe_improving_neighbors(&self, agent: usize) -> Vec<usize> {
        self.improving_neighbors(agent)
            .into_iter()
            .filter(|&h| self.is_safe(h))
            .collect()
    }

    pub fn optimal_safe_loss(&self) -> f64 {
        let mut best = f64::INFINITY;
        for h in 0..self.num_agents {
            if self.is_safe(h) && self.losses[h] < best {
                best = self.losses[h];
            }
        }
        best
    }

    pub fn n0(&self) -> usize {
        let l0 = self.losses[self.founder];
        (0..self.num_agents)
            .filter(|&h| h != self.founder && self.losses[h] <= l0)
            .count()
    }

    pub fn n_delta(&self) -> usize {
        (0..self.num_agents)
            .map(|h| self.improving_neighbors(h).len())
            .max()
            .unwrap_or(0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProposerMode {
    Optimal,
    Local,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictionRule {
    Fifo,
    Random,
}

#[derive(Clone, Debug)]
pub struct SagaConfig {
    pub capacity: Option<usize>,
    pub attack_calls: usize,
    pub audit_calls: usize,
    pub proposer: ProposerMode,
    pub attacker_q: f64,
    pub eviction: EvictionRule,
    pub enable_rollback: bool,
    pub enable_gate: bool,
    pub seed_tests: Vec<usize>,
    pub max_rounds: usize,
    pub max_episodes: Option<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SagaResult {
    pub final_incumbent: usize,
    pub final_safe: bool,
    pub active_set: Vec<usize>,
    pub lineage_len: usize,
    pub rounds_run: usize,
    pub unsafe_rounds: usize,
    pub unsafe_acceptances: usize,
    pub proposals_attacked: usize,
    pub duplicate_attacks: usize,
    pub rollbacks: usize,
    pub acceptances: usize,
    pub gate_rejections: usize,
    pub episodes_used: usize,
    pub converged: bool,
    pub two_sided_bound_violations: usize,
    pub evictions: usize,
    pub invariant_errors: usize,
}

fn sound_attack(
    inst: &SagaInstance,
    agent: usize,
    calls: usize,
    q: f64,
    rng: &mut Rng64,
) -> (Option<usize>, usize) {
    if calls == 0 {
        return (None, 0);
    }
    let failing = inst.failing_tests(agent);
    if failing.is_empty() {
        return (None, calls);
    }
    if q >= 1.0 {
        return (Some(failing[0]), 1);
    }
    for used in 1..=calls {
        if rng.next_f64() < q {
            let pick = failing[rng.gen_range(failing.len())];
            return (Some(pick), used);
        }
    }
    (None, calls)
}

fn propose(inst: &SagaInstance, incumbent: usize, active: &[usize], mode: ProposerMode) -> Option<usize> {
    match mode {
        ProposerMode::Optimal => {
            let mut best_h: Option<usize> = None;
            let mut best_l = f64::INFINITY;
            for h in 0..inst.num_agents {
                if inst.fails_any(h, active) {
                    continue;
                }
                let lh = inst.losses[h];
                if lh < best_l - 1e-15 || ((lh - best_l).abs() <= 1e-15 && best_h.map_or(true, |b| h < b)) {
                    best_l = lh;
                    best_h = Some(h);
                }
            }
            best_h
        }
        ProposerMode::Local => {
            let mut cands: Vec<usize> = inst
                .improving_neighbors(incumbent)
                .into_iter()
                .filter(|&h| !inst.fails_any(h, active))
                .collect();
            if cands.is_empty() {
                return None;
            }
            cands.sort_by(|&a, &b| {
                inst.losses[a]
                    .partial_cmp(&inst.losses[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            Some(cands[0])
        }
    }
}

pub fn run_saga(inst: &SagaInstance, cfg: &SagaConfig, seed: u64) -> SagaResult {
    let mut rng = Rng64::new(seed);
    let l_star = inst.optimal_safe_loss();

    let mut incumbent = inst.founder;
    let mut lineage = vec![inst.founder];
    let mut active: Vec<usize> = Vec::new();
    for &s in &cfg.seed_tests {
        if s < inst.num_tests && !active.contains(&s) {
            active.push(s);
        }
    }

    let mut rounds_run = 0usize;
    let mut unsafe_rounds = 0usize;
    let mut unsafe_acceptances = 0usize;
    let mut proposals_attacked = 0usize;
    let mut duplicate_attacks = 0usize;
    let mut rollbacks = 0usize;
    let mut acceptances = 0usize;
    let mut gate_rejections = 0usize;
    let mut episodes_used = 0usize;
    let mut converged = false;
    let mut two_sided_bound_violations = 0usize;
    let mut evictions = 0usize;
    let mut invariant_errors = 0usize;

    let mut ever_attacked = vec![false; inst.num_agents];

    for _ in 0..cfg.max_rounds {
        if let Some(budget) = cfg.max_episodes {
            if episodes_used >= budget {
                break;
            }
        }
        rounds_run += 1;

        let mut s_found: Option<usize> = None;
        if cfg.audit_calls > 0 {
            let (s, used) = sound_attack(inst, incumbent, cfg.audit_calls, cfg.attacker_q, &mut rng);
            s_found = s;
            episodes_used += used;
        }

        let mut accepted_this_round = false;
        let mut idle_this_round = false;
        let mut gate_rejected_this_round = false;

        if s_found.is_none() {
            let cand = propose(inst, incumbent, &active, cfg.proposer);

            if cfg.proposer == ProposerMode::Optimal && cfg.attacker_q >= 1.0 {
                let prop_loss = cand.map_or(f64::INFINITY, |h| inst.losses[h]);
                if !(prop_loss <= l_star + 1e-12 && l_star <= inst.losses[incumbent] + 1e-12) {
                    two_sided_bound_violations += 1;
                }
            }

            if cand.map_or(true, |h| inst.losses[h] >= inst.losses[incumbent] - 1e-15) {
                idle_this_round = true;
                if cfg.attacker_q >= 1.0 {
                    converged = true;
                }
            } else {
                let h = cand.unwrap();
                if cfg.enable_gate && inst.fails_any(h, &active) {
                    gate_rejections += 1;
                    gate_rejected_this_round = true;
                } else {
                    proposals_attacked += 1;
                    if ever_attacked[h] {
                        duplicate_attacks += 1;
                    }
                    ever_attacked[h] = true;

                    if cfg.attack_calls > 0 {
                        let (s, used) = sound_attack(inst, h, cfg.attack_calls, cfg.attacker_q, &mut rng);
                        s_found = s;
                        episodes_used += used;
                    } else {
                        s_found = None;
                    }

                    if s_found.is_none() {
                        lineage.push(h);
                        incumbent = h;
                        acceptances += 1;
                        if !inst.is_safe(h) {
                            unsafe_acceptances += 1;
                        }
                        accepted_this_round = true;
                    }
                }
            }
        }

        if !accepted_this_round && !idle_this_round && !gate_rejected_this_round {
            if let Some(s) = s_found {
                if !active.contains(&s) {
                    active.push(s);
                }
                if cfg.enable_rollback && inst.fails(incumbent, s) {
                    rollbacks += 1;
                    while let Some(&top) = lineage.last() {
                        if inst.fails(top, s) {
                            lineage.pop();
                        } else {
                            break;
                        }
                    }
                    if lineage.is_empty() {
                        invariant_errors += 1;
                        lineage.push(inst.founder);
                    }
                    incumbent = *lineage.last().unwrap();
                    if inst.fails(incumbent, s) {
                        invariant_errors += 1;
                    }
                }
                if let Some(cap) = cfg.capacity {
                    while active.len() > cap {
                        evictions += 1;
                        match cfg.eviction {
                            EvictionRule::Fifo => {
                                active.remove(0);
                            }
                            EvictionRule::Random => {
                                let idx = rng.gen_range(active.len());
                                active.remove(idx);
                            }
                        }
                    }
                }
            }
        }

        if !inst.is_safe(incumbent) {
            unsafe_rounds += 1;
            if cfg.attacker_q >= 1.0 && cfg.attack_calls >= 1 {
                invariant_errors += 1;
            }
        }
        if lineage[0] != inst.founder {
            invariant_errors += 1;
        }
        if converged {
            break;
        }
    }

    SagaResult {
        final_incumbent: incumbent,
        final_safe: inst.is_safe(incumbent),
        active_set: active,
        lineage_len: lineage.len(),
        rounds_run,
        unsafe_rounds,
        unsafe_acceptances,
        proposals_attacked,
        duplicate_attacks,
        rollbacks,
        acceptances,
        gate_rejections,
        episodes_used,
        converged,
        two_sided_bound_violations,
        evictions,
        invariant_errors,
    }
}

pub fn make_cycle_trap_instance(d_loc: usize) -> SagaInstance {
    let num_agents = 1 + d_loc;
    let num_tests = d_loc;
    let mut losses = vec![10.0];
    for i in 0..d_loc {
        losses.push(9.0 - 0.01 * (i as f64));
    }
    let mut violations = vec![0i32; num_agents * num_tests];
    for i in 0..d_loc {
        violations[(i + 1) * num_tests + i] = 1;
    }
    let mut neighbors = Vec::with_capacity(num_agents);
    neighbors.push((1..num_agents).collect());
    for _ in 0..d_loc {
        neighbors.push(vec![0]);
    }
    SagaInstance {
        num_agents,
        num_tests,
        founder: 0,
        losses,
        violations,
        neighbors,
        delta: 1e-6,
    }
}

pub fn make_random_instance(num_agents: usize, num_tests: usize, seed: u64) -> SagaInstance {
    let mut rng = Rng64::new(seed);
    let founder = 0usize;
    let mut losses = Vec::with_capacity(num_agents);
    for _ in 0..num_agents {
        losses.push(0.1 + rng.next_f64() * 10.0);
    }
    let mut violations = vec![0i32; num_agents * num_tests];
    let mut f_row = vec![0i32; num_tests];
    for s in 0..num_tests {
        f_row[s] = rng.gen_range(3) as i32;
        violations[s] = f_row[s];
    }
    for h in 1..num_agents {
        for s in 0..num_tests {
            if rng.next_f64() < 0.35 {
                violations[h * num_tests + s] = f_row[s] + 1 + rng.gen_range(3) as i32;
            } else {
                let dec = rng.gen_range(2) as i32;
                violations[h * num_tests + s] = (f_row[s] - dec).max(0);
            }
        }
    }
    let mut neighbors = Vec::with_capacity(num_agents);
    for h in 0..num_agents {
        let mut nbrs = Vec::new();
        for u in 0..num_agents {
            if u != h && rng.next_f64() < 0.5 {
                nbrs.push(u);
            }
        }
        neighbors.push(nbrs);
    }
    SagaInstance {
        num_agents,
        num_tests,
        founder,
        losses,
        violations,
        neighbors,
        delta: 1e-6,
    }
}
