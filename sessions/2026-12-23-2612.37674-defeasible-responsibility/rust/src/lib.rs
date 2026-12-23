//! Zero-dependency exact-rational port of arXiv:2612.37674v1:
//! Defeasible Responsibility Attribution in Probabilistic Multiagent Systems
//! with Imperfect Information.

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Sub};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Rat {
    pub num: i128,
    pub den: i128,
}

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    if a == 0 { 1 } else { a }
}

impl Rat {
    pub const ZERO: Rat = Rat { num: 0, den: 1 };
    pub const ONE: Rat = Rat { num: 1, den: 1 };

    pub fn new(mut num: i128, mut den: i128) -> Rat {
        assert!(den != 0, "division by zero");
        if num == 0 {
            return Rat::ZERO;
        }
        if den < 0 {
            num = -num;
            den = -den;
        }
        let g = gcd_i128(num, den);
        Rat { num: num / g, den: den / g }
    }

    pub fn from_int(n: i128) -> Rat {
        Rat { num: n, den: 1 }
    }
}

impl Ord for Rat {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.num * other.den).cmp(&(other.num * self.den))
    }
}

impl PartialOrd for Rat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Add for Rat {
    type Output = Rat;
    fn add(self, rhs: Rat) -> Rat {
        let g = gcd_i128(self.den, rhs.den);
        let l = self.den / g;
        let r = rhs.den / g;
        Rat::new(self.num * r + rhs.num * l, self.den * r)
    }
}

impl Sub for Rat {
    type Output = Rat;
    fn sub(self, rhs: Rat) -> Rat {
        let g = gcd_i128(self.den, rhs.den);
        let l = self.den / g;
        let r = rhs.den / g;
        Rat::new(self.num * r - rhs.num * l, self.den * r)
    }
}

impl Mul for Rat {
    type Output = Rat;
    fn mul(self, rhs: Rat) -> Rat {
        if self.num == 0 || rhs.num == 0 {
            return Rat::ZERO;
        }
        let g1 = gcd_i128(self.num, rhs.den);
        let g2 = gcd_i128(rhs.num, self.den);
        Rat::new((self.num / g1) * (rhs.num / g2), (self.den / g2) * (rhs.den / g1))
    }
}

impl Div for Rat {
    type Output = Rat;
    fn div(self, rhs: Rat) -> Rat {
        assert!(rhs.num != 0, "division by zero");
        self * Rat::new(rhs.den, rhs.num)
    }
}

/// Deterministic SplitMix64 PRNG used identically in Python & Rust parity sweeps.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn next_range(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound
    }
}

/// FNV-1a 64-bit hash accumulator for compact cross-language parity digests.
#[derive(Clone, Debug)]
pub struct Fnv1a64 {
    hash: u64,
}

impl Default for Fnv1a64 {
    fn default() -> Self {
        Self::new()
    }
}

impl Fnv1a64 {
    pub fn new() -> Self {
        Self { hash: 0xcbf29ce484222325 }
    }

    pub fn update_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.hash ^= b as u64;
            self.hash = self.hash.wrapping_mul(0x100000001b3);
        }
    }

    pub fn update_str(&mut self, s: &str) {
        self.update_bytes(s.as_bytes());
    }

    pub fn finish(&self) -> u64 {
        self.hash
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Verdict {
    Responsible,
    Contested,
    NotResponsible,
}

impl Verdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Verdict::Responsible => "responsible",
            Verdict::Contested => "contested",
            Verdict::NotResponsible => "not_responsible",
        }
    }
}

/// Two-agent, two-state (s0, s1), two-action (a=0, b=1), horizon-1 game with crash/safe.
#[derive(Clone, Debug)]
pub struct TwoAgentOneStep {
    /// p_bad[state][a0][a1]
    pub p_bad: [[[Rat; 2]; 2]; 2],
    /// prior probability of s0 (prior of s1 is 1 - prior_s0)
    pub prior_s0: Rat,
    /// reference probability that agent j chooses action 0 (a)
    pub ref_p0: [Rat; 2],
    /// realized action at s0: [a0, a1]
    pub realized_act: [usize; 2],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Record1 {
    pub agent: usize,
    /// true = complete (exact class), false = plain (superset)
    pub complete: bool,
    pub certified: bool,
    /// bitmask over {s0=1, s1=2}
    pub content_mask: u8,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Adjudication1 {
    pub verdict: Verdict,
    pub degree: Rat,
    pub cr_bar: Rat,
    pub theta_star: Option<Rat>,
    pub epsilon_star: Option<Rat>,
    pub num_scenarios: usize,
    pub adverse: bool,
}

impl TwoAgentOneStep {
    /// Exact Shapley act-level causal contribution CR_{i,0} for both agents at s0.
    pub fn act_cr_s0(&self) -> [Rat; 2] {
        let a0 = self.realized_act[0];
        let a1 = self.realized_act[1];
        let p = &self.p_bad[0];
        let v_ag = p[a0][a1];
        let v_0 = p[a0][0].min(p[a0][1]);
        let v_1 = p[0][a1].min(p[1][a1]);
        let v_empty = p[0][0].min(p[0][1]).min(p[1][0]).min(p[1][1]);
        let half = Rat::new(1, 2);
        let cr0 = half * (v_0 - v_empty) + half * (v_ag - v_1);
        let cr1 = half * (v_1 - v_empty) + half * (v_ag - v_0);
        [cr0, cr1]
    }

    /// Expected risk R^{obs}_{agent, 0}(act) where blind=true means {s0, s1}, false means {s0}.
    pub fn expected_risk(&self, agent: usize, blind: bool, act: usize) -> Rat {
        let other = 1 - agent;
        let q0 = self.ref_p0[other];
        let q1 = Rat::ONE - q0;
        let risk_at = |s: usize| -> Rat {
            if agent == 0 {
                q0 * self.p_bad[s][act][0] + q1 * self.p_bad[s][act][1]
            } else {
                q0 * self.p_bad[s][0][act] + q1 * self.p_bad[s][1][act]
            }
        };
        if !blind {
            risk_at(0)
        } else {
            self.prior_s0 * risk_at(0) + (Rat::ONE - self.prior_s0) * risk_at(1)
        }
    }

    /// Check consistency of relation (blind=true => mask=3, false => mask=1) with record at s0.
    pub fn consistent(blind: bool, rec: &Record1) -> bool {
        let cls_mask: u8 = if blind { 3 } else { 1 };
        if rec.complete {
            cls_mask == rec.content_mask
        } else {
            (cls_mask & rec.content_mask) == cls_mask
        }
    }

    /// Compute scenarios for `agent` over menu [blind=true, seeing=false].
    pub fn scenarios(&self, agent: usize, records: &[Record1]) -> (Vec<(u64, Vec<bool>)>, Vec<bool>) {
        let menu = [true, false]; // blind, seeing
        let rel_recs: Vec<&Record1> = records.iter().filter(|r| r.agent == agent).collect();
        let mut o_cert: Vec<bool> = menu
            .iter()
            .copied()
            .filter(|&b| rel_recs.iter().filter(|r| r.certified).all(|r| Self::consistent(b, r)))
            .collect();
        if o_cert.is_empty() {
            // Trust failure fallback
            o_cert = menu.to_vec();
        }
        let mask_of = |b: bool| -> u64 {
            let mut m = 0u64;
            for (idx, r) in rel_recs.iter().enumerate() {
                if Self::consistent(b, r) {
                    m |= 1u64 << idx;
                }
            }
            m
        };
        let mut all_masks: Vec<u64> = o_cert.iter().map(|&b| mask_of(b)).collect();
        all_masks.sort_unstable();
        all_masks.dedup();
        let max_masks: Vec<u64> = all_masks
            .iter()
            .copied()
            .filter(|&m| !all_masks.iter().any(|&other| other != m && (m & other) == m))
            .collect();
        let sc: Vec<(u64, Vec<bool>)> = max_masks
            .into_iter()
            .map(|m| {
                let hyps: Vec<bool> = menu.iter().copied().filter(|&b| mask_of(b) == m).collect();
                (m, hyps)
            })
            .collect();
        (sc, o_cert)
    }

    /// Full adjudication at horizon 1 (beta = false) for `agent`.
    pub fn adjudicate(
        &self,
        agent: usize,
        records: &[Record1],
        theta: Rat,
        epsilon: Rat,
        retention_duty: bool,
    ) -> Adjudication1 {
        let cr = self.act_cr_s0()[agent];
        let (scenarios, o_cert) = self.scenarios(agent, records);
        let has_cert_complete = records
            .iter()
            .any(|r| r.agent == agent && r.certified && r.complete);
        let adverse = retention_duty && !has_cert_complete;
        let actual_act = self.realized_act[agent];

        let eval_hyp = |blind: bool| -> (bool, Rat, Rat) {
            let r_a = self.expected_risk(agent, blind, actual_act);
            let r_0 = self.expected_risk(agent, blind, 0);
            let r_1 = self.expected_risk(agent, blind, 1);
            let r_min = r_0.min(r_1);
            let gap = r_a - r_min;
            let fault = gap > epsilon;
            let fore = r_a >= theta;
            let exc = !(fault && fore);
            (exc, r_a, gap)
        };

        if adverse {
            let faulty = o_cert.iter().any(|&b| !eval_hyp(b).0);
            let grounded = cr > Rat::ZERO && faulty;
            return Adjudication1 {
                verdict: if grounded { Verdict::Responsible } else { Verdict::NotResponsible },
                degree: if grounded { cr } else { Rat::ZERO },
                cr_bar: cr,
                theta_star: None,
                epsilon_star: None,
                num_scenarios: 1,
                adverse: true,
            };
        }

        let mut resp_vec = Vec::with_capacity(scenarios.len());
        let mut t_star_first = None;
        let mut e_star_first = None;
        for (idx, (_, hyps)) in scenarios.iter().enumerate() {
            let mut exc_count = 0usize;
            let mut t_min: Option<Rat> = None;
            let mut e_min: Option<Rat> = None;
            for &b in hyps {
                let (exc, ra, gap) = eval_hyp(b);
                if exc {
                    exc_count += 1;
                }
                t_min = Some(match t_min {
                    Some(v) => v.min(ra),
                    None => ra,
                });
                e_min = Some(match e_min {
                    Some(v) => v.min(gap),
                    None => gap,
                });
            }
            if idx == 0 {
                t_star_first = t_min;
                e_star_first = e_min;
            }
            let faulty = exc_count == 0;
            resp_vec.push(cr > Rat::ZERO && faulty);
        }

        let all_r = resp_vec.iter().all(|&x| x);
        let any_r = resp_vec.iter().any(|&x| x);
        let verdict = if all_r {
            Verdict::Responsible
        } else if any_r {
            Verdict::Contested
        } else {
            Verdict::NotResponsible
        };
        let degree = if verdict == Verdict::Responsible { cr } else { Rat::ZERO };
        Adjudication1 {
            verdict,
            degree,
            cr_bar: cr,
            theta_star: t_star_first,
            epsilon_star: e_star_first,
            num_scenarios: scenarios.len(),
            adverse: false,
        }
    }
}

/// Canonical Junction game (Examples 3, 4, 6, 7, 10).
pub fn junction_game() -> TwoAgentOneStep {
    // s0=icy, s1=dry; a0=g(0)/p(1)
    let mut p_bad = [[[Rat::ZERO; 2]; 2]; 2];
    p_bad[0][1][1] = Rat::new(9, 10);
    p_bad[1][1][1] = Rat::new(3, 10);
    TwoAgentOneStep {
        p_bad,
        prior_s0: Rat::new(1, 4),
        ref_p0: [Rat::new(2, 5), Rat::new(2, 5)], // p(give way) = 0.4, p(proceed) = 0.6
        realized_act: [1, 1],
    }
}

/// Two-agent horizon-2 game for Proposition 5 decomposition soak.
#[derive(Clone, Debug)]
pub struct TwoStepGame {
    pub p_mid0: [Rat; 2],         // start, a0 in {0,1} -> m0 (else m1)
    pub p_bad: [[Rat; 2]; 2],     // [m in {0,1}][a1 in {0,1}] -> bad
    pub robot_blind: bool,
}

impl TwoStepGame {
    /// Returns (lhs = 1 - V(pi_0), sum_cr, sum_chi, exp_chi0).
    pub fn check_prop5(&self, a0: usize, m: usize, a1: usize) -> (Rat, Rat, Rat, Rat) {
        let v_after_a0 = |act0: usize| -> Rat {
            let p0 = self.p_mid0[act0];
            let p1 = Rat::ONE - p0;
            if !self.robot_blind {
                let best0 = self.p_bad[0][0].min(self.p_bad[0][1]);
                let best1 = self.p_bad[1][0].min(self.p_bad[1][1]);
                p0 * best0 + p1 * best1
            } else {
                let r0 = p0 * self.p_bad[0][0] + p1 * self.p_bad[1][0];
                let r1 = p0 * self.p_bad[0][1] + p1 * self.p_bad[1][1];
                r0.min(r1)
            }
        };
        let va0 = v_after_a0(0);
        let va1 = v_after_a0(1);
        let v0 = va0.min(va1);
        let v0_a = if a0 == 0 { va0 } else { va1 };
        let cr0_a0 = v0_a - v0; // agent 1 is null at t=0

        let v1_0 = self.p_bad[0][0].min(self.p_bad[0][1]);
        let v1_1 = self.p_bad[1][0].min(self.p_bad[1][1]);
        let v1 = if m == 0 { v1_0 } else { v1_1 };
        let v1_a = self.p_bad[m][a1];
        let cr1_a1 = v1_a - v1; // agent 0 is null at t=1

        let chi0 = v1 - v0_a;
        let chi1 = Rat::ONE - v1_a;
        let p0 = self.p_mid0[a0];
        let exp_v1 = p0 * v1_0 + (Rat::ONE - p0) * v1_1;
        let exp_chi0 = exp_v1 - v0_a;

        (Rat::ONE - v0, cr0_a0 + cr1_a1, chi0 + chi1, exp_chi0)
    }
}

/// Generate one deterministic parity case using SplitMix64 (matches Python verbatim).
pub fn gen_parity_game(rng: &mut SplitMix64) -> (TwoAgentOneStep, Vec<Record1>, usize, Rat, Rat, bool) {
    let mut p_bad = [[[Rat::ZERO; 2]; 2]; 2];
    for s in 0..2 {
        for a0 in 0..2 {
            for a1 in 0..2 {
                p_bad[s][a0][a1] = Rat::new(rng.next_range(11) as i128, 10);
            }
        }
    }
    let prior_s0 = Rat::new((1 + rng.next_range(9)) as i128, 10);
    let ref_p0 = [
        Rat::new((1 + rng.next_range(9)) as i128, 10),
        Rat::new((1 + rng.next_range(9)) as i128, 10),
    ];
    let realized_act = [rng.next_range(2) as usize, rng.next_range(2) as usize];
    let game = TwoAgentOneStep { p_bad, prior_s0, ref_p0, realized_act };

    let nrec = rng.next_range(3) as usize;
    let mut recs = Vec::with_capacity(nrec);
    for _ in 0..nrec {
        let ag = rng.next_range(2) as usize;
        let complete = rng.next_range(2) == 1;
        let certified = rng.next_range(2) == 1;
        let mask_choice = rng.next_range(3);
        let content_mask = match mask_choice {
            0 => 1u8, // {s0}
            1 => 2u8, // {s1}
            _ => 3u8, // {s0, s1}
        };
        recs.push(Record1 { agent: ag, complete, certified, content_mask });
    }
    let agent = rng.next_range(2) as usize;
    let theta = Rat::new((1 + rng.next_range(9)) as i128, 10);
    let epsilon = Rat::new(rng.next_range(4) as i128, 10);
    let retention_duty = rng.next_range(2) == 1;
    (game, recs, agent, theta, epsilon, retention_duty)
}

/// Compute FNV-1a 64-bit parity digest over `n` seeded cases.
pub fn compute_parity_digest(seed: u64, n: usize) -> u64 {
    let mut rng = SplitMix64::new(seed);
    let mut hasher = Fnv1a64::new();
    for _ in 0..n {
        let (game, recs, agent, theta, epsilon, duty) = gen_parity_game(&mut rng);
        let res = game.adjudicate(agent, &recs, theta, epsilon, duty);
        let line = format!(
            "{}|{}/{}|{}/{}|{}|{}\n",
            res.verdict.as_str(),
            res.degree.num,
            res.degree.den,
            res.cr_bar.num,
            res.cr_bar.den,
            res.num_scenarios,
            if res.adverse { 1 } else { 0 },
        );
        hasher.update_str(&line);
    }
    hasher.finish()
}
