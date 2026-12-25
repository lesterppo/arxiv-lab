//! Last-place memory rule with prepaid loss account -- arXiv:2612.41406.
//!
//! Rust port of the session `mechanism.py`: prepaid account (Table A1),
//! oracle-selector bound (Thm. 3), net-gain formula (Prop. 6).
//! Zero dependencies. Invariant: U >= 0, U + T = B + N + Z, N >= -B - Z.

use std::collections::HashMap;

const EPS: f64 = 1e-12;

#[derive(Debug, Clone)]
pub struct PrepaidAccount {
    pub budget: f64,
    pub u: f64,
    pub n: f64,
    pub z: f64,
    open: HashMap<u64, (f64, f64)>,    // aid -> (cost cap, reserve)
    pending: HashMap<u64, (f64, f64)>, // aid -> (true d, credit ell)
    next_id: u64,
    pub started: u64,
    pub refused: u64,
}

impl PrepaidAccount {
    pub fn new(budget: f64) -> Self {
        assert!(budget.is_finite() && budget >= 0.0, "bad budget");
        PrepaidAccount {
            budget,
            u: budget,
            n: 0.0,
            z: 0.0,
            open: HashMap::new(),
            pending: HashMap::new(),
            next_id: 0,
            started: 0,
            refused: 0,
        }
    }

    pub fn admits(&self, cost_cap: f64, reserve: f64) -> bool {
        self.u + EPS >= cost_cap + reserve
    }

    pub fn try_start(&mut self, cost_cap: f64, reserve: f64) -> Option<u64> {
        assert!(cost_cap.is_finite() && cost_cap >= 0.0);
        assert!(reserve.is_finite() && reserve >= 0.0);
        if self.u + EPS < cost_cap + reserve {
            self.refused += 1;
            return None;
        }
        self.u -= cost_cap + reserve;
        if self.u < 0.0 {
            self.u = 0.0;
        }
        let aid = self.next_id;
        self.next_id += 1;
        self.open.insert(aid, (cost_cap, reserve));
        self.started += 1;
        Some(aid)
    }

    pub fn end_attempt(&mut self, aid: u64, cost: f64, returned: bool,
                       reward_diff: Option<f64>) {
        assert!(cost.is_finite() && cost >= 0.0);
        if returned {
            assert!(reward_diff.is_some(), "returned needs reward_diff");
        }
        let (c, a) = self.open.remove(&aid).expect("attempt not open");
        self.u += (c - cost).max(0.0);
        self.z += (cost - c).max(0.0);
        if returned {
            let d = reward_diff.unwrap();
            assert!(d.is_finite());
            self.n += d - cost;
            self.z += (-a - d).max(0.0);
            self.pending.insert(aid, (d, -a));
        } else {
            self.u += a;
            self.n -= cost;
        }
    }

    /// Replace credit ell by ell' capped so U never drops below 0.
    pub fn assess(&mut self, aid: u64, credit: f64) -> f64 {
        assert!(credit.is_finite());
        let (d, ell) = *self.pending.get(&aid).expect("not pending");
        let applied = credit.max(ell - self.u);
        self.u += applied - ell;
        if self.u < 0.0 {
            self.u = 0.0;
        }
        self.z += (applied - d).max(0.0) - (ell - d).max(0.0);
        self.pending.insert(aid, (d, applied));
        applied
    }

    pub fn external_harm(&mut self, z: f64) {
        assert!(z.is_finite() && z >= 0.0);
        self.n -= z;
        self.z += z;
    }

    pub fn hold(&self) -> f64 {
        self.open.values().map(|(c, a)| c + a).sum::<f64>()
            + self.pending.values().map(|(d, ell)| (d - ell).max(0.0)).sum::<f64>()
    }

    pub fn invariant_error(&self) -> f64 {
        (self.u + self.hold() - (self.budget + self.n + self.z)).abs()
    }

    pub fn bound_slack(&self) -> f64 {
        self.n + self.budget + self.z
    }

    pub fn is_pending(&self, aid: u64) -> bool {
        self.pending.contains_key(&aid)
    }
}

/// Theorem 3: returns (oracle_gain, bound) for one failed issue.
/// retry/record are (accepted, reward, cost); b = rejected baseline reward.
pub fn selector_gain_bound(b: f64, retry: (bool, f64, f64),
                           record: (bool, f64, f64)) -> (f64, f64) {
    let (qp, yp, ep) = (if retry.0 { 1.0 } else { 0.0 }, retry.1, retry.2);
    let (q, y, e) = (if record.0 { 1.0 } else { 0.0 }, record.1, record.2);
    let k = q * y + (1.0 - q) * b;
    let o = qp * yp + (1.0 - qp) * b - ep;
    let r = k - e;
    let a = qp * yp + (1.0 - qp) * k - ep - (1.0 - qp) * e;
    let delta = qp * (k - yp).max(0.0) + (1.0 - qp) * q * (b - y).max(0.0);
    (o.max(r) - a, ep.max(e) + delta)
}

/// Proposition 6: V = q - L*u - f*(q+u) - e.
pub fn net_gain_v(q: f64, u: f64, f: f64, penalty: f64, cost: f64) -> f64 {
    q - penalty * u - f * (q + u) - cost
}

pub fn break_even(v_incorrect: f64, v_correct: f64) -> f64 {
    -v_incorrect / (v_correct - v_incorrect)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool { (a - b).abs() < 1e-12 }

    #[test]
    fn worked_example() {
        let mut acc = PrepaidAccount::new(5.0);
        let aid = acc.try_start(0.05, 2.0).unwrap();
        acc.end_attempt(aid, 0.02, false, None);
        assert!(close(acc.u, 4.98));
        let aid = acc.try_start(0.05, 2.0).unwrap();
        acc.end_attempt(aid, 0.02, true, Some(1.0));
        assert!(close(acc.u, 2.96));
        acc.assess(aid, 1.0);
        assert!(close(acc.u, 5.96));
    }

    #[test]
    fn suspension_exact_funding() {
        let mut acc = PrepaidAccount::new(2.05);
        assert!(acc.try_start(0.05, 2.0).is_some());
        assert!(acc.try_start(0.05, 2.0).is_none());
        let mut acc2 = PrepaidAccount::new(2.049);
        assert!(acc2.try_start(0.05, 2.0).is_none());
    }

    #[test]
    fn tightness() {
        let mut acc = PrepaidAccount::new(3.0 * 2.05);
        for _ in 0..3 {
            let aid = acc.try_start(0.05, 2.0).unwrap();
            acc.end_attempt(aid, 0.05, true, Some(-2.0));
        }
        assert!(close(acc.n, -3.0 * 2.05));
        assert!(close(acc.z, 0.0));
    }

    #[test]
    fn violations_priced() {
        let mut acc = PrepaidAccount::new(5.0);
        let aid = acc.try_start(0.05, 2.0).unwrap();
        acc.end_attempt(aid, 0.35, false, None);
        assert!(close(acc.z, 0.30));
        let mut acc = PrepaidAccount::new(2.05);
        let aid = acc.try_start(0.05, 2.0).unwrap();
        acc.end_attempt(aid, 0.05, true, Some(-3.5));
        assert!(close(acc.z, 1.5));
        assert!(acc.n < -2.05 && acc.bound_slack() >= -1e-12);
    }

    #[test]
    fn overcredit_withdrawal() {
        let mut acc = PrepaidAccount::new(5.0);
        let aid = acc.try_start(0.05, 2.0).unwrap();
        acc.end_attempt(aid, 0.02, true, Some(-1.0));
        acc.assess(aid, 1.0);
        assert!(close(acc.z, 2.0));
        acc.assess(aid, -1.0);
        assert!(close(acc.z, 0.0));
    }

    #[test]
    fn downward_cap() {
        let mut acc = PrepaidAccount::new(2.05);
        let aid = acc.try_start(0.05, 2.0).unwrap();
        acc.end_attempt(aid, 0.02, true, Some(1.0));
        acc.assess(aid, 1.0);
        let applied = acc.assess(aid, -100.0);
        assert!(acc.u >= 0.0 && applied > -100.0);
        assert!(acc.invariant_error() < 1e-9);
    }

    #[test]
    fn selector_bound_grid() {
        let outcomes = [(false, 0.0), (true, 1.0), (true, -1.0), (true, -3.0)];
        for b in [0.0, 1.0] {
            for (qp, yp) in outcomes {
                for (q, y) in outcomes {
                    for ep in [0.0, 0.02, 0.1] {
                        for e in [0.0, 0.05, 0.5] {
                            let (gain, bound) =
                                selector_gain_bound(b, (qp, yp, ep), (q, y, e));
                            assert!(gain - bound <= 1e-12);
                        }
                    }
                }
            }
        }
        let (gain, _) = selector_gain_bound(0.0, (false, 0.0, 0.02),
                                            (false, 0.0, 0.05));
        assert!(close(gain, 0.05)); // tight when both fail
    }

    #[test]
    fn net_gain_and_break_even() {
        assert!(close(net_gain_v(0.638, 0.014, 0.0, 1.0, 0.02), 0.604));
        assert!(close(net_gain_v(0.292, 0.354, 0.0, 1.0, 0.02), -0.082));
        assert!(close(break_even(-0.082, 0.604), 0.082 / 0.686));
    }

    #[test]
    fn invariant_random_walk() {
        // deterministic LCG stream, dirty violations included
        let mut s: u64 = 0x41406;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (s >> 33) as f64 / (1u64 << 31) as f64
        };
        let mut acc = PrepaidAccount::new(5.0);
        let mut pending: Vec<(u64, f64)> = Vec::new();
        for _ in 0..5000 {
            if !pending.is_empty() && rnd() < 0.4 {
                let (aid, d) = pending.remove(0);
                acc.assess(aid, d + if rnd() < 0.3 { 1.0 } else { 0.0 });
            } else if let Some(aid) = acc.try_start(0.05, 2.0) {
                let returned = rnd() < 0.6;
                let d = [-2.0, -1.0, 0.0, 1.0][(rnd() * 4.0) as usize % 4];
                let e = [0.02, 0.05, 0.2][(rnd() * 3.0) as usize % 3];
                acc.end_attempt(aid, e, returned,
                                if returned { Some(d) } else { None });
                if returned { pending.push((aid, d)); }
            }
            assert!(acc.u >= -1e-12);
            assert!(acc.invariant_error() < 1e-9);
            assert!(acc.bound_slack() >= -1e-9);
        }
    }
}
