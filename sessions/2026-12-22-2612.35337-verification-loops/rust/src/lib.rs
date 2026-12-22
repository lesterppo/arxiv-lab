//! Zero-dependency Rust port of `arxiv_lab::agent::verification_loops`
//! (arXiv:2612.35337: Verification Loops in Agentic Workflows).

#[derive(Clone, Copy, Debug)]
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

    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn uniform_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    pub fn rand_usize(&mut self, lo: usize, hi_exclusive: usize) -> usize {
        let span = (hi_exclusive - lo) as u64;
        lo + (self.next_u64() % span) as usize
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LoopParams {
    pub p: f64,
    pub q: f64,
    pub a: f64,
    pub b: f64,
}

impl LoopParams {
    pub fn new(p: f64, q: f64, a: f64, b: f64) -> Self {
        assert!((0.0..=1.0).contains(&p));
        assert!((0.0..=1.0).contains(&q));
        assert!((0.0..=1.0).contains(&a));
        assert!((0.0..=1.0).contains(&b));
        Self { p, q, a, b }
    }

    pub fn pa(&self) -> f64 {
        self.p * self.a
    }

    pub fn qb(&self) -> f64 {
        self.q * self.b
    }

    pub fn lam(&self) -> f64 {
        1.0 - self.pa() - self.qb()
    }

    pub fn is_identity(&self) -> bool {
        (self.pa() + self.qb()) == 0.0
    }

    pub fn is_no_oscillation(&self) -> bool {
        (self.pa() + self.qb()) <= 1.0
    }

    pub fn x_star(&self) -> Option<f64> {
        let denom = self.pa() + self.qb();
        if denom == 0.0 {
            None
        } else {
            Some(self.pa() / denom)
        }
    }
}

pub fn make_loop_from_target(x_star: f64, lam: f64) -> LoopParams {
    let s = 1.0 - lam;
    LoopParams::new(x_star * s, (1.0 - x_star) * s, 1.0, 1.0)
}

pub fn fixed_round_step(x: f64, lp: LoopParams) -> f64 {
    lp.lam() * x + lp.pa()
}

pub fn fixed_round_accuracy(x0: f64, lp: LoopParams, k: usize) -> f64 {
    if k == 0 || lp.is_identity() {
        return x0;
    }
    let xs = lp.x_star().unwrap();
    xs + (x0 - xs) * lp.lam().powi(k as i32)
}

pub fn fixed_round_optimal_k(x0: f64, lp: LoopParams, cost_per_round: f64) -> usize {
    assert!(cost_per_round > 0.0);
    if lp.is_identity() {
        return 0;
    }
    let xs = lp.x_star().unwrap();
    if x0 >= xs {
        return 0;
    }
    let lam = lp.lam();
    if lam <= 0.0 {
        return if lam == 0.0 && (xs - x0) > cost_per_round {
            1
        } else {
            0
        };
    }
    if lam >= 1.0 {
        return 0;
    }
    let gap = (xs - x0) * (1.0 - lam);
    if gap <= cost_per_round {
        return 0;
    }
    let r = cost_per_round / gap;
    let k_val = (r.ln() / lam.ln()).ceil();
    if k_val <= 0.0 {
        0
    } else {
        k_val as usize
    }
}

pub fn accept_stop_accuracy(x0: f64, lp: LoopParams, k: usize) -> f64 {
    let mut u = x0;
    let mut w = 1.0 - x0;
    let mut acc = 0.0;
    for _ in 0..k {
        let acc_next = acc + (1.0 - lp.b) * u;
        let rej_c = lp.b * u;
        let rej_w = lp.a * w;
        u = (1.0 - lp.q) * rej_c + lp.p * rej_w;
        w = lp.q * rej_c + (1.0 - lp.p) * rej_w;
        acc = acc_next;
    }
    acc + u
}

pub fn accept_stop_limit(x0: f64, lp: LoopParams) -> Option<f64> {
    let d = (1.0 - lp.b) * (1.0 - lp.a + lp.pa()) + lp.qb() * (1.0 - lp.a);
    if d == 0.0 {
        None
    } else {
        Some((1.0 - lp.b) * (x0 * (1.0 - lp.a) + lp.pa()) / d)
    }
}

pub fn accept_stop_break_even_holds(x0: f64, lp: LoopParams) -> bool {
    let lhs = x0 * lp.qb() * (1.0 - lp.a);
    let rhs = (1.0 - x0) * lp.pa() * (1.0 - lp.b);
    lhs <= rhs + 1e-15
}

#[derive(Clone, Copy, Debug)]
pub struct ChainNode {
    pub h0: f64,
    pub h1: f64,
}

impl ChainNode {
    pub fn new(h0: f64, h1: f64) -> Self {
        assert!((0.0..=1.0).contains(&h0));
        assert!((0.0..=1.0).contains(&h1));
        Self { h0, h1 }
    }

    pub fn slope(&self) -> f64 {
        self.h1 - self.h0
    }

    pub fn apply(&self, x: f64) -> f64 {
        self.h0 + self.slope() * x
    }
}

pub fn chain_plain_accuracies(x1: f64, nodes: &[ChainNode]) -> Vec<f64> {
    let mut accs = Vec::with_capacity(nodes.len() + 1);
    accs.push(x1);
    let mut x = x1;
    for node in nodes {
        x = node.apply(x);
        accs.push(x);
    }
    accs
}

pub fn eval_chain(
    x1: f64,
    nodes: &[ChainNode],
    loops: &[Option<(LoopParams, usize)>],
) -> f64 {
    let mut x = x1;
    if let Some((lp, k)) = loops[0] {
        x = fixed_round_accuracy(x, lp, k);
    }
    for (i, node) in nodes.iter().enumerate() {
        x = node.apply(x);
        if let Some((lp, k)) = loops[i + 1] {
            x = fixed_round_accuracy(x, lp, k);
        }
    }
    x
}

pub fn chain_importance(
    nodes: &[ChainNode],
    loops: &[Option<(LoopParams, usize)>],
    node_idx: usize,
) -> f64 {
    let n = nodes.len() + 1;
    assert!(node_idx < n);
    let mut imp = 1.0;
    for m in (node_idx + 1)..n {
        imp *= nodes[m - 1].slope();
        if let Some((lp, k)) = loops[m] {
            imp *= lp.lam().powi(k as i32);
        }
    }
    imp
}

pub fn greedy_allocate_rounds(
    x1: f64,
    nodes: &[ChainNode],
    available_loops: &[Option<LoopParams>],
    budget: usize,
) -> (Vec<usize>, f64) {
    let n = nodes.len() + 1;
    let mut counts = vec![0usize; n];
    let eval_counts = |c: &[usize]| -> f64 {
        let mut lmap = vec![None; n];
        for i in 0..n {
            if c[i] > 0 {
                if let Some(lp) = available_loops[i] {
                    lmap[i] = Some((lp, c[i]));
                }
            }
        }
        eval_chain(x1, nodes, &lmap)
    };
    let mut cur_acc = eval_counts(&counts);
    for _ in 0..budget {
        let mut best_v: Option<usize> = None;
        let mut best_acc = cur_acc;
        for v in 0..n {
            if available_loops[v].is_none() {
                continue;
            }
            counts[v] += 1;
            let cand_acc = eval_counts(&counts);
            counts[v] -= 1;
            if cand_acc > best_acc {
                best_acc = cand_acc;
                best_v = Some(v);
            }
        }
        if let Some(v) = best_v {
            counts[v] += 1;
            cur_acc = best_acc;
        } else {
            break;
        }
    }
    (counts, cur_acc)
}

#[derive(Clone, Debug)]
pub struct DagNode {
    pub parents: Vec<usize>,
    pub kernel: Vec<f64>,
}

impl DagNode {
    pub fn new(parents: Vec<usize>, kernel: Vec<f64>) -> Self {
        assert_eq!(kernel.len(), 1usize << parents.len());
        Self { parents, kernel }
    }
}

pub fn eval_dag_exact(
    nodes: &[DagNode],
    loops: &[Option<(LoopParams, usize)>],
) -> (f64, Vec<f64>) {
    let n = nodes.len();
    assert!(n <= 12);
    let mut eff: Vec<DagNode> = Vec::with_capacity(n);
    for (v, node) in nodes.iter().enumerate() {
        if let Some((lp, k)) = loops[v] {
            let k_new = node
                .kernel
                .iter()
                .map(|&h| fixed_round_accuracy(h, lp, k))
                .collect();
            eff.push(DagNode::new(node.parents.clone(), k_new));
        } else {
            eff.push(node.clone());
        }
    }

    let out_bit = 1usize << (n - 1);
    let mut marginals = vec![0.0; n];
    let mut exp_reward = 0.0;
    for assign in 0..(1usize << n) {
        let mut prob = 1.0;
        for (v, node) in eff.iter().enumerate() {
            let mut pmask = 0usize;
            for (i, &p) in node.parents.iter().enumerate() {
                if (assign & (1usize << p)) != 0 {
                    pmask |= 1usize << i;
                }
            }
            let p1 = node.kernel[pmask];
            prob *= if (assign & (1usize << v)) != 0 {
                p1
            } else {
                1.0 - p1
            };
            if prob == 0.0 {
                break;
            }
        }
        if prob > 0.0 {
            if (assign & out_bit) != 0 {
                exp_reward += prob;
            }
            for v in 0..n {
                if (assign & (1usize << v)) != 0 {
                    marginals[v] += prob;
                }
            }
        }
    }
    (exp_reward, marginals)
}

pub fn check_dag_conditional_non_harm(
    nodes: &[DagNode],
    loops: &[Option<(LoopParams, usize)>],
) -> bool {
    for (v, entry) in loops.iter().enumerate() {
        if let Some((lp, _k)) = *entry {
            if lp.is_identity() {
                continue;
            }
            if !lp.is_no_oscillation() {
                return false;
            }
            let xs = lp.x_star().unwrap();
            for &h in &nodes[v].kernel {
                if h > xs + 1e-15 {
                    return false;
                }
            }
        }
    }
    true
}

#[derive(Clone, Copy, Debug)]
pub struct PooledAudit {
    pub true_gain: f64,
    pub pooled_product: f64,
    pub i_hat: f64,
    pub obs_pooled_pred: f64,
}

fn w_mean(w: &[f64], x: &[f64]) -> f64 {
    w.iter().zip(x.iter()).map(|(a, b)| a * b).sum()
}

fn w_cov(w: &[f64], x: &[f64], y: &[f64]) -> f64 {
    let mx = w_mean(w, x);
    let my = w_mean(w, y);
    w.iter()
        .zip(x.iter())
        .zip(y.iter())
        .map(|((wi, xi), yi)| wi * (xi - mx) * (yi - my))
        .sum()
}

pub fn pooled_prediction_audit(
    weights: &[f64],
    z: &[f64],
    c: &[f64],
    imp: &[f64],
    delta: &[f64],
) -> PooledAudit {
    let z_bar = w_mean(weights, z);
    let i_bar = w_mean(weights, imp);
    let d_bar = w_mean(weights, delta);
    let cov_i_d = w_cov(weights, imp, delta);
    let cov_z_i = w_cov(weights, z, imp);
    let cov_z_c = w_cov(weights, z, c);
    let true_gain = i_bar * d_bar + cov_i_d;
    let pooled_product = i_bar * d_bar;
    let i_hat = i_bar + cov_z_i / z_bar + cov_z_c / (z_bar * (1.0 - z_bar));
    let obs_pooled_pred = i_hat * d_bar;
    PooledAudit {
        true_gain,
        pooled_product,
        i_hat,
        obs_pooled_pred,
    }
}
