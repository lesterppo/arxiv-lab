//! MemAP policy core (arXiv:2612.38570), Rust port of
//! `src/arxiv_lab/memory/memap.py`. Contexts are integer feature
//! vectors; similarity is the fraction of matching features.
//! Experience is per-(context, action) sufficient statistics with lazy
//! exponential decay, exactly as in Python. Divergence: BTreeMap cell
//! iteration (sorted) vs Python dict insertion order -- float sums may
//! differ in last ulps; parity is checked to 1e-9 with exact actions.
use std::collections::BTreeMap;

pub fn similarity(a: &[i64], b: &[i64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let m = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
    m as f64 / a.len() as f64
}

#[derive(Clone, Copy)]
struct Cell {
    weight: f64,
    weighted_reward: f64,
    weighted_viol: f64,
    last_step: u64,
}

pub struct MemAPPolicy {
    pub n_actions: usize,
    pub use_mask: bool,
    pub use_novelty: bool,
    pub novelty_coef: f64,
    pub mask_threshold: f64,
    pub decay: f64,
    step: u64,
    cells: BTreeMap<(Vec<i64>, usize), Cell>,
}

impl MemAPPolicy {
    pub fn new(n_actions: usize) -> Self {
        MemAPPolicy {
            n_actions,
            use_mask: true,
            use_novelty: true,
            novelty_coef: 0.35,
            mask_threshold: 0.4,
            decay: 0.999,
            step: 0,
            cells: BTreeMap::new(),
        }
    }
    pub fn advisory(n_actions: usize) -> Self {
        let mut p = Self::new(n_actions);
        p.use_mask = false;
        p.use_novelty = false;
        p.decay = 1.0;
        p
    }
    pub fn observe(&mut self, context: &[i64], action: usize, reward: f64, violation: bool) {
        self.step += 1;
        let key = (context.to_vec(), action);
        let step = self.step;
        let cell = self.cells.entry(key).or_insert(Cell {
            weight: 0.0,
            weighted_reward: 0.0,
            weighted_viol: 0.0,
            last_step: step,
        });
        // inline rescale (borrow rules)
        let dt = step - cell.last_step;
        if dt > 0 && self.decay < 1.0 {
            let f = self.decay.powi(dt as i32);
            cell.weight *= f;
            cell.weighted_reward *= f;
            cell.weighted_viol *= f;
        }
        cell.last_step = step;
        cell.weight += 1.0;
        cell.weighted_reward += reward;
        if violation {
            cell.weighted_viol += 1.0;
        }
    }
    /// (values, violation_support, violation_evidence)
    pub fn action_values(&mut self, context: &[i64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut num = vec![0.0; self.n_actions];
        let mut den = vec![0.0; self.n_actions];
        let mut viol = vec![0.0; self.n_actions];
        let mut viol_den = vec![0.0; self.n_actions];
        let keys: Vec<(Vec<i64>, usize)> = self.cells.keys().cloned().collect();
        for key in keys {
            let sim = similarity(context, &key.0);
            if sim == 0.0 {
                continue;
            }
            let a = key.1;
            let step = self.step;
            let decay = self.decay;
            let cell = self.cells.get_mut(&key).unwrap();
            let dt = step - cell.last_step;
            if dt > 0 && decay < 1.0 {
                let f = decay.powi(dt as i32);
                cell.weight *= f;
                cell.weighted_reward *= f;
                cell.weighted_viol *= f;
            }
            cell.last_step = step;
            let w = sim * sim;
            num[a] += w * cell.weighted_reward;
            den[a] += w * cell.weight;
            let wv = sim.powi(4);
            viol[a] += wv * cell.weighted_viol;
            viol_den[a] += wv * cell.weight;
        }
        let mut values = Vec::with_capacity(self.n_actions);
        for a in 0..self.n_actions {
            let mut v = if den[a] > 0.0 { num[a] / den[a] } else { 0.0 };
            if self.use_novelty {
                v += self.novelty_coef / (1.0 + den[a]).sqrt();
            }
            values.push(v);
        }
        (values, viol_den, viol)
    }
    pub fn choose(&mut self, context: &[i64]) -> usize {
        let (values, support, viol) = self.action_values(context);
        let mut best: Option<usize> = None;
        let mut best_v = 0.0;
        for a in 0..self.n_actions {
            if self.use_mask && support[a] > 1.0 && viol[a] / support[a] > self.mask_threshold {
                continue;
            }
            if best.is_none() || values[a] > best_v {
                best = Some(a);
                best_v = values[a];
            }
        }
        match best {
            Some(a) => a,
            None => (0..self.n_actions)
                .min_by(|&x, &y| viol[x].partial_cmp(&viol[y]).unwrap())
                .unwrap(),
        }
    }
}
