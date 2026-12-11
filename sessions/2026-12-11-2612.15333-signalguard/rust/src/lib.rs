//! SignalGuard multiplicity ledger (arXiv:2612.15333), Rust port of
//! `src/arxiv_lab/agent/signalguard.py`. Std only.
//!
//! Divergence from Python: `fisher_exact_greater` uses a Lanczos lgamma
//! approximation (std has no lgamma); parity tolerance 1e-9 relative.
//! Everything else is exact same arithmetic in f64.

/// Append-only record of every hypothesis evaluated.
#[derive(Default)]
pub struct HypothesisLedger {
    tests: Vec<(String, f64)>,
}

impl HypothesisLedger {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn record(&mut self, hypothesis_id: &str, p_value: f64) -> usize {
        assert!((0.0..=1.0).contains(&p_value), "p_value out of range");
        self.tests.push((hypothesis_id.to_string(), p_value));
        self.tests.len()
    }
    pub fn count(&self) -> usize {
        self.tests.len()
    }
    pub fn tests(&self) -> &[(String, f64)] {
        &self.tests
    }
    pub fn p_values(&self) -> Vec<f64> {
        self.tests.iter().map(|t| t.1).collect()
    }
}

/// Li & Ji (2005) effective number of independent tests.
pub fn effective_tests_liji(eigenvalues: &[f64]) -> f64 {
    eigenvalues
        .iter()
        .map(|&lam| {
            let lam = lam.max(0.0);
            (if lam >= 1.0 { 1.0 } else { 0.0 }) + (lam - lam.floor())
        })
        .sum()
}

pub fn bonferroni_threshold(m: usize, alpha: f64) -> f64 {
    assert!(m > 0);
    alpha / m as f64
}

/// Benjamini-Hochberg reject flags aligned with input order.
pub fn bh_reject(p_values: &[f64], q: f64) -> Vec<bool> {
    let m = p_values.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p_values[a].partial_cmp(&p_values[b]).unwrap());
    let mut cutoff = 0usize;
    for (i, &idx) in order.iter().enumerate() {
        let rank = i + 1;
        if p_values[idx] <= q * rank as f64 / m as f64 {
            cutoff = rank;
        }
    }
    let mut reject = vec![false; m];
    for (i, &idx) in order.iter().enumerate() {
        if i + 1 <= cutoff {
            reject[idx] = true;
        }
    }
    reject
}

pub struct Certification {
    pub m: usize,
    pub m_eff: f64,
    pub threshold: f64,
    pub certified: Vec<String>,
}

pub fn certify(ledger: &HypothesisLedger, eigenvalues: Option<&[f64]>, alpha: f64) -> Certification {
    let m = ledger.count();
    if m == 0 {
        return Certification { m: 0, m_eff: 0.0, threshold: alpha, certified: vec![] };
    }
    let m_eff = match eigenvalues {
        Some(ev) => effective_tests_liji(ev).clamp(1.0, m as f64),
        None => m as f64,
    };
    let threshold = alpha / m_eff;
    let certified = ledger
        .tests()
        .iter()
        .filter(|(_, p)| *p < threshold)
        .map(|(id, _)| id.clone())
        .collect();
    Certification { m, m_eff, threshold, certified }
}

/// Lanczos approximation of ln Gamma(x) for x > 0.
pub fn lgamma(x: f64) -> f64 {
    const C: [f64; 9] = [
        0.99999999999980993, 676.5203681218851, -1259.1392167224028,
        771.32342877765313, -176.61502916214059, 12.507343278686905,
        -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - lgamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + 7.5;
    for (i, &c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// One-sided Fisher exact p for [[a,b],[c,d]].
pub fn fisher_exact_greater(a: i64, b: i64, c: i64, d: i64) -> f64 {
    let n = a + b + c + d;
    let row1 = a + b;
    let col1 = a + c;
    let logpmf = |x: i64| -> f64 {
        let (x, n, r, co) = (x as f64, n as f64, row1 as f64, col1 as f64);
        lgamma(co + 1.0) - lgamma(x + 1.0) - lgamma(co - x + 1.0)
            + lgamma(n - co + 1.0) - lgamma(r - x + 1.0)
            - lgamma(n - co - r + x + 1.0)
            - (lgamma(n + 1.0) - lgamma(r + 1.0) - lgamma(n - r + 1.0))
    };
    let hi = row1.min(col1);
    let s: f64 = (a..=hi).map(|x| logpmf(x).exp()).sum();
    s.min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_and_bonferroni() {
        let mut led = HypothesisLedger::new();
        for i in 0..92 {
            led.record(&format!("h{i}"), if i == 3 { 0.0001 } else { 0.5 });
        }
        let out = certify(&led, None, 0.05);
        assert_eq!(out.m, 92);
        assert_eq!(out.m_eff, 92.0);
        assert_eq!(out.certified, vec!["h3".to_string()]);
    }

    #[test]
    fn liji_extremes() {
        assert_eq!(effective_tests_liji(&[1.0; 10]), 10.0);
        let mut ev = vec![0.0; 9];
        ev.insert(0, 10.0);
        assert_eq!(effective_tests_liji(&ev), 1.0);
    }

    #[test]
    fn bh_known() {
        assert_eq!(bh_reject(&[0.001, 0.01, 0.04, 0.5], 0.05),
                   vec![true, true, false, false]);
        assert_eq!(bh_reject(&[0.9, 0.95], 0.05), vec![false, false]);
    }

    #[test]
    fn fisher_paper_numbers() {
        assert!(fisher_exact_greater(18, 10, 0, 28) < 1e-5);
        assert!(fisher_exact_greater(5, 23, 5, 23) > 0.3);
    }

    #[test]
    fn correlation_adjusted_less_strict() {
        let mut led = HypothesisLedger::new();
        led.record("a", 0.0008);
        for i in 0..91 {
            led.record(&format!("x{i}"), 0.9);
        }
        assert!(certify(&led, None, 0.05).certified.is_empty());
        let mut ev = vec![2.0; 44];
        ev.extend(vec![0.1; 48]);
        let out = certify(&led, Some(&ev), 0.05);
        assert!((out.m_eff - 48.8).abs() < 1e-9);
        assert_eq!(out.certified, vec!["a".to_string()]);
    }
}
