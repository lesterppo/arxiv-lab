//! First-to-Repeat Sampling (F2R), arXiv:2612.08857.
//!
//! Std-only Rust port of `src/arxiv_lab/agent/f2r.py`: the
//! first-repeat stopping rule, plurality majority vote, the exact
//! race DP for F2R(m) accuracy / expected rollouts under the
//! (p correct, q concentrated rival, r diffuse never-repeating tail)
//! answer model, and exact MV(n) accuracy by multinomial enumeration
//! with uniform tie-breaking. The Python version stays the primary
//! verdict carrier; this leg checks the mechanism ports faithfully.

/// SplitMix64 PRNG (same arithmetic as the sibling arxiv-lab ports).
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1) with 53 bits of randomness.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
}

/// F2R stopping rule: consume draws one at a time, stop as soon as
/// some answer has appeared `m` times. Returns (answer, rollouts
/// used); answer is None if no answer reaches m in the sequence.
pub fn first_to_repeat(answers: &[u32], m: usize) -> (Option<u32>, usize) {
    assert!(m >= 1, "m must be >= 1");
    let mut counts: Vec<(u32, usize)> = Vec::new();
    for (i, &a) in answers.iter().enumerate() {
        let entry = match counts.iter_mut().find(|(k, _)| *k == a) {
            Some(e) => e,
            None => {
                counts.push((a, 0));
                counts.last_mut().unwrap()
            }
        };
        entry.1 += 1;
        if entry.1 >= m {
            return (Some(a), i + 1);
        }
    }
    (None, answers.len())
}

/// Plurality winner; ties broken by first encounter (deterministic
/// sequence-level rule, as in Python). None on empty input.
pub fn majority_vote(answers: &[u32]) -> Option<u32> {
    let mut counts: Vec<(u32, usize)> = Vec::new();
    for &a in answers {
        match counts.iter_mut().find(|(k, _)| *k == a) {
            Some(e) => e.1 += 1,
            None => counts.push((a, 1)),
        }
    }
    // max by count, first-encountered wins ties: strict > scan
    let mut best: Option<(u32, usize)> = None;
    for (a, c) in counts {
        if best.map_or(true, |(_, bc)| c > bc) {
            best = Some((a, c));
        }
    }
    best.map(|(a, _)| a)
}

fn check_pqr(p: f64, q: f64, r: f64) {
    assert!(p >= 0.0 && q >= 0.0 && r >= 0.0, "probabilities >= 0");
    assert!((p + q + r - 1.0).abs() <= 1e-9, "p+q+r must equal 1");
}

/// Exact (accuracy, expected rollouts) of F2R(m) under (p, q, r).
/// Iterative DP over (correct count, rival count), both < m; the
/// tail self-loop contributes the 1/(1-r) factor. Mirrors the
/// recursive Python DP formula-for-formula.
pub fn f2r_exact(p: f64, q: f64, r: f64, m: usize) -> (f64, f64) {
    check_pqr(p, q, r);
    assert!(m >= 1, "m must be >= 1");
    if m == 1 {
        return (p, 1.0);
    }
    assert!(p + q > 0.0, "p+q must be > 0 for F2R(m>=2) to stop");
    let denom = 1.0 - r;
    // acc[a][b], cost[a][b] for a,b in 0..=m; boundary acc[m][b]=1,
    // acc[a][m]=0, cost[m][*]=cost[*][m]=0.
    let mut acc = vec![vec![0.0f64; m + 1]; m + 1];
    let mut cost = vec![vec![0.0f64; m + 1]; m + 1];
    for b in 0..=m {
        acc[m][b] = 1.0;
    }
    acc[m][m] = 1.0; // unreachable state; Python checks correct first
    for a in (0..m).rev() {
        for b in (0..m).rev() {
            acc[a][b] = (p * acc[a + 1][b] + q * acc[a][b + 1]) / denom;
            cost[a][b] = (1.0 + p * cost[a + 1][b] + q * cost[a][b + 1]) / denom;
        }
    }
    (acc[0][0], cost[0][0])
}

/// Exact accuracy of plurality MV(n) under (p, q, r), uniform
/// tie-breaking (tail singles each count as a tied answer when the
/// top score is 1). Same (A, B) summation order as Python.
pub fn mv_exact(p: f64, q: f64, r: f64, n: usize) -> f64 {
    check_pqr(p, q, r);
    assert!(n >= 1, "n must be >= 1");
    let mut log_fact = vec![0.0f64; n + 1];
    for i in 1..=n {
        log_fact[i] = log_fact[i - 1] + (i as f64).ln();
    }
    let log_pow = |prob: f64, k: usize| -> f64 {
        if k == 0 {
            0.0
        } else if prob <= 0.0 {
            f64::NEG_INFINITY
        } else {
            k as f64 * prob.ln()
        }
    };
    let mut total = 0.0f64;
    for a in 0..=n {
        for b in 0..=(n - a) {
            let c = n - a - b;
            let log_prob = log_fact[n] - log_fact[a] - log_fact[b] - log_fact[c]
                + log_pow(p, a)
                + log_pow(q, b)
                + log_pow(r, c);
            if log_prob == f64::NEG_INFINITY {
                continue;
            }
            let prob = log_prob.exp();
            let top = a.max(b).max(if c > 0 { 1 } else { 0 });
            if a < top {
                continue;
            }
            let mut tied = (a == top) as usize + (b == top) as usize;
            if top == 1 {
                tied += c;
            }
            total += prob / tied as f64;
        }
    }
    total.clamp(0.0, 1.0)
}

/// Fraction of MV's gain over pass@1 recovered; None if MV does not
/// improve on pass@1.
pub fn recovery_fraction(acc: f64, pass_at_1: f64, mv_acc: f64) -> Option<f64> {
    let gain = mv_acc - pass_at_1;
    if gain <= 0.0 {
        None
    } else {
        Some((acc - pass_at_1) / gain)
    }
}

/// One archetype: (weight, p, q, r). Regimes mirror the Python
/// session experiment exactly.
pub type Archetype = (f64, f64, f64, f64);

pub fn regime_a() -> Vec<Archetype> {
    vec![
        (0.60, 0.88, 0.07, 0.05),
        (0.20, 0.62, 0.20, 0.18),
        (0.12, 0.38, 0.30, 0.32),
        (0.08, 0.18, 0.52, 0.30),
    ]
}
pub fn regime_b() -> Vec<Archetype> {
    vec![
        (0.25, 0.85, 0.09, 0.06),
        (0.35, 0.55, 0.25, 0.20),
        (0.25, 0.35, 0.30, 0.35),
        (0.15, 0.20, 0.48, 0.32),
    ]
}
pub fn regime_c() -> Vec<Archetype> {
    vec![(0.50, 0.44, 0.40, 0.16), (0.50, 0.52, 0.44, 0.04)]
}
pub fn regime_d() -> Vec<Archetype> {
    vec![(0.50, 0.20, 0.04, 0.76), (0.50, 0.35, 0.06, 0.59)]
}

/// Exact population (pass@1, MV-3 acc, MV-65 acc, F2R m acc/cost for
/// m=2..=5) for a regime.
pub struct RegimeExact {
    pub pass_at_1: f64,
    pub mv3: f64,
    pub mv65: f64,
    pub f2r: [(f64, f64); 4], // m = 2,3,4,5 -> (acc, mean rollouts)
}

pub fn regime_exact(arch: &[Archetype]) -> RegimeExact {
    let pass_at_1: f64 = arch.iter().map(|&(w, p, _, _)| w * p).sum();
    let mv = |n: usize| -> f64 {
        arch.iter()
            .map(|&(w, p, q, r)| w * mv_exact(p, q, r, n))
            .sum()
    };
    let mut f2r = [(0.0, 0.0); 4];
    for (i, m) in (2..=5usize).enumerate() {
        let (mut acc, mut cost) = (0.0, 0.0);
        for &(w, p, q, r) in arch {
            let (a, c) = f2r_exact(p, q, r, m);
            acc += w * a;
            cost += w * c;
        }
        f2r[i] = (acc, cost);
    }
    RegimeExact {
        pass_at_1,
        mv3: mv(3),
        mv65: mv(65),
        f2r,
    }
}
