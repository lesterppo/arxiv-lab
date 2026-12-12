//! ASSAY harness-edit testing (arXiv:2612.17171), Rust port of
//! `src/arxiv_lab/agent/assay.py`: trajectory prefix tree with divergence
//! nodes, paired SPRT on discordant branch outcomes, exact one-sided sign
//! test, naive unpaired selection rule, selection metrics. Std only.

use std::collections::HashMap;

/// Counts of trajectory outcomes by shared prefix. A node at a given depth
/// is a divergence node when both successful and failed trajectories pass
/// through it: the outcome is still in play there, so branching an edit
/// test from that state can discriminate.
#[derive(Default)]
pub struct PrefixTree {
    nodes: HashMap<Vec<u8>, (u64, u64)>, // prefix -> (n, n_success)
    pub n_trajectories: u64,
}

impl PrefixTree {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, trajectory: &[u8], success: bool) {
        self.n_trajectories += 1;
        for depth in 0..=trajectory.len() {
            let node = self.nodes.entry(trajectory[..depth].to_vec()).or_insert((0, 0));
            node.0 += 1;
            if success {
                node.1 += 1;
            }
        }
    }

    pub fn node_counts(&self, prefix: &[u8]) -> (u64, u64) {
        self.nodes.get(prefix).copied().unwrap_or((0, 0))
    }

    /// Prefixes at `depth` with both outcomes among descendants, sorted.
    pub fn divergence_nodes(&self, depth: usize, min_count: u64) -> Vec<(Vec<u8>, u64, u64)> {
        let mut out: Vec<(Vec<u8>, u64, u64)> = self
            .nodes
            .iter()
            .filter(|(pfx, (n, s))| pfx.len() == depth && *n >= min_count && *s > 0 && *s < *n)
            .map(|(pfx, (n, s))| (pfx.clone(), *n, *s))
            .collect();
        out.sort();
        out
    }
}

/// Sequential test on paired with/without-edit branch outcomes. Conditional
/// on discordant pairs, H0: edit wins w.p. 0.5; H1: w.p. `theta1`. Ties
/// (incl. paths where the edit never activates) do not move the LLR.
/// Exhaustion without accept is not a keep.
pub struct PairedSprt {
    pub alpha: f64,
    pub beta: f64,
    pub theta1: f64,
    pub accept_bound: f64,
    pub reject_bound: f64,
    win_step: f64,
    loss_step: f64,
    pub llr: f64,
    pub wins: u64,
    pub losses: u64,
    pub ties: u64,
    pub decision: Option<bool>,
}

impl PairedSprt {
    pub fn new(alpha: f64, beta: f64, theta1: f64) -> Self {
        assert!(0.0 < alpha && alpha < 1.0, "alpha must be in (0, 1)");
        assert!(0.0 < beta && beta < 1.0, "beta must be in (0, 1)");
        assert!(0.5 < theta1 && theta1 < 1.0, "theta1 must be in (0.5, 1)");
        PairedSprt {
            alpha,
            beta,
            theta1,
            accept_bound: ((1.0 - beta) / alpha).ln(),
            reject_bound: (beta / (1.0 - alpha)).ln(),
            win_step: (theta1 / 0.5).ln(),
            loss_step: ((1.0 - theta1) / 0.5).ln(),
            llr: 0.0,
            wins: 0,
            losses: 0,
            ties: 0,
            decision: None,
        }
    }

    pub fn pairs(&self) -> u64 {
        self.wins + self.losses + self.ties
    }

    pub fn update(&mut self, with_edit: bool, without_edit: bool) -> Option<bool> {
        if self.decision.is_some() {
            return self.decision;
        }
        if with_edit && !without_edit {
            self.wins += 1;
            self.llr += self.win_step;
        } else if without_edit && !with_edit {
            self.losses += 1;
            self.llr += self.loss_step;
        } else {
            self.ties += 1;
        }
        if self.llr >= self.accept_bound {
            self.decision = Some(true);
        } else if self.llr <= self.reject_bound {
            self.decision = Some(false);
        }
        self.decision
    }

    /// Consume pairs until decision or exhaustion; returns (keep, used).
    pub fn run(&mut self, pairs: &[(bool, bool)]) -> (bool, u64) {
        for &(w, wo) in pairs {
            if self.update(w, wo).is_some() {
                break;
            }
        }
        (self.decision == Some(true), self.pairs())
    }
}

/// Exact one-sided p-value P(X >= wins), X ~ Bin(wins+losses, 0.5),
/// via the binomial pmf recurrence (no factorials, stable for large n).
pub fn sign_test_p(wins: u64, losses: u64) -> f64 {
    let n = wins + losses;
    if n == 0 {
        return 1.0;
    }
    // pmf at k=0 is 2^-n; recur upward, summing k >= wins.
    let mut pmf = 0.5f64.powi(n as i32);
    let mut total = 0.0;
    for k in 0..=n {
        if k >= wins {
            total += pmf;
        }
        // pmf(k+1) = pmf(k) * (n-k)/(k+1)
        if k < n {
            pmf *= (n - k) as f64 / (k + 1) as f64;
        }
    }
    total
}

/// Baseline outcome-based selection: unpaired full-episode reruns, keep iff
/// the with-edit pass rate beats without by a one-sided z-test.
pub fn naive_keep(rate_without: f64, n_without: u64, rate_with: f64, n_with: u64, z_crit: f64) -> (bool, f64) {
    let var = |rate: f64, n: u64| (rate * (1.0 - rate)).max(0.01) / n.max(1) as f64;
    let se = (var(rate_without, n_without) + var(rate_with, n_with)).sqrt();
    let z = if se > 0.0 { (rate_with - rate_without) / se } else { 0.0 };
    (z > z_crit, z)
}

#[derive(Debug, Clone, PartialEq)]
pub struct SelectionMetrics {
    pub tp: u64,
    pub fp: u64,
    pub fn_: u64,
    pub tn: u64,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub true_keep_rate: f64,
    pub false_keep_rate: f64,
}

pub fn selection_metrics(kept: &[bool], beneficial: &[bool]) -> SelectionMetrics {
    let (mut tp, mut fp, mut fn_, mut tn) = (0u64, 0u64, 0u64, 0u64);
    for (&k, &b) in kept.iter().zip(beneficial.iter()) {
        match (k, b) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_ += 1,
            (false, false) => tn += 1,
        }
    }
    let precision = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
    let recall = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };
    SelectionMetrics {
        tp,
        fp,
        fn_,
        tn,
        precision,
        recall,
        f1,
        true_keep_rate: if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 },
        false_keep_rate: if fp + tn > 0 { fp as f64 / (fp + tn) as f64 } else { 0.0 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn divergence_nodes_both_outcomes() {
        let mut t = PrefixTree::new();
        t.add(&[1, 1, 0, 1], true);
        t.add(&[1, 1, 0, 0], false);
        t.add(&[1, 0, 0, 0], false);
        t.add(&[0, 0, 0, 0], false);
        assert_eq!(t.n_trajectories, 4);
        assert_eq!(t.node_counts(&[1, 1]), (2, 1));
        assert_eq!(t.node_counts(&[9]), (0, 0));
        assert_eq!(t.divergence_nodes(2, 2), vec![(vec![1, 1], 2, 1)]);
        assert!(t.divergence_nodes(2, 3).is_empty());
        assert!(t.divergence_nodes(1, 2).contains(&(vec![1], 3, 1)));
    }

    #[test]
    fn sprt_ties_never_move_llr() {
        let mut s = PairedSprt::new(0.10, 0.15, 0.75);
        for _ in 0..50 {
            assert_eq!(s.update(true, true), None);
            assert_eq!(s.update(false, false), None);
        }
        assert_eq!(s.llr, 0.0);
        assert_eq!(s.ties, 100);
    }

    #[test]
    fn sprt_accept_reject_exhaustion() {
        let mut s = PairedSprt::new(0.10, 0.15, 0.75);
        let (keep, used) = s.run(&vec![(true, false); 100]);
        assert!(keep && used <= 8);
        let mut s = PairedSprt::new(0.10, 0.15, 0.75);
        let (keep, used) = s.run(&vec![(false, true); 100]);
        assert!(!keep && used <= 5);
        let mut s = PairedSprt::new(0.10, 0.15, 0.75);
        let (keep, used) = s.run(&vec![(true, true); 10]);
        assert!(!keep && used == 10);
        // decision is sticky
        let mut s = PairedSprt::new(0.10, 0.15, 0.75);
        s.run(&vec![(true, false); 20]);
        assert_eq!(s.update(false, true), Some(true));
    }

    #[test]
    #[should_panic]
    fn sprt_invalid_theta() {
        PairedSprt::new(0.10, 0.15, 0.5);
    }

    #[test]
    fn sign_test_exact() {
        assert_eq!(sign_test_p(0, 0), 1.0);
        assert!((sign_test_p(10, 0) - 1.0 / 1024.0).abs() < 1e-12);
        assert!((sign_test_p(5, 5) - 0.623046875).abs() < 1e-12);
        assert!(sign_test_p(9, 1) < 0.02 && sign_test_p(6, 4) > 0.02);
    }

    #[test]
    fn naive_and_metrics() {
        assert!(naive_keep(0.40, 120, 0.60, 120, 1.645).0);
        assert!(!naive_keep(0.50, 120, 0.52, 120, 1.645).0);
        assert!(!naive_keep(0.60, 120, 0.40, 120, 1.645).0);
        let m = selection_metrics(&[true, true, false, false], &[true, false, true, false]);
        assert_eq!((m.tp, m.fp, m.fn_, m.tn), (1, 1, 1, 1));
        assert_eq!(m.precision, 0.5);
        assert_eq!(m.f1, 0.5);
        assert_eq!(selection_metrics(&[], &[]).f1, 0.0);
    }
}
