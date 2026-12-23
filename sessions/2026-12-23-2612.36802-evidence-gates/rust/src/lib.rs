//! Zero-dependency Rust port of the three-layer verification protocol from arXiv:2612.36802
//! ("Evaluating Scientific Agents Under Limited Numerical Evidence:
//!   From Reporting Contracts to Task-Specific Action Gates").

pub const SCHEDULE_DEFAULT: [usize; 3] = [4, 12, 20];
pub const ALPHA_DEFAULT: f64 = 0.05;
pub const FIDELITY_TOL: f64 = 0.005;

pub const U3R_QUANTILES_DEFAULT: [f64; 3] = [5.694, 3.106, 2.861];
pub const P3R_QUANTILES_DEFAULT: [f64; 3] = [4.857, 2.820, 2.625];
pub const LD_OBF_QUANTILES_DEFAULT: [f64; 3] = [57.272, 3.033, 2.222];
pub const LD_POCOCK_QUANTILES_DEFAULT: [f64; 3] = [5.076, 2.700, 2.688];

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG (identical bit-for-bit across Python & Rust)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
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

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

// ---------------------------------------------------------------------------
// Layer 1: Reference-floor soundness (Eq. 4) & interval half-widths (Eq. 1-2)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloorVerdict {
    Pass,
    Fail,
    Unresolved,
}

pub fn reference_floor_check(delta: f64, beta: f64, eps: f64) -> FloorVerdict {
    assert!(delta >= 0.0 && beta >= 0.0 && eps > 0.0);
    if delta + beta <= eps {
        FloorVerdict::Pass
    } else if delta - beta > eps {
        FloorVerdict::Fail
    } else {
        FloorVerdict::Unresolved
    }
}

pub fn half_width_u3r(sa: f64, sb: f64, n: usize, q: f64) -> f64 {
    q * (sa + sb) / (n as f64).sqrt()
}

pub fn half_width_p3r(s_diff: f64, n: usize, q: f64) -> f64 {
    q * s_diff / (n as f64).sqrt()
}

pub fn half_width_v2r(sa: f64, na: usize, sb: f64, nb: usize) -> f64 {
    2.0 * ((sa * sa) / (na as f64) + (sb * sb) / (nb as f64)).sqrt()
}

// ---------------------------------------------------------------------------
// Layer 2: Separated three-claim reporting contract (Eq. 3, Table 1, Obs. 1)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contract {
    Bundled,
    Separated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimRegime {
    Neither,
    SignOnly,
    CertifyOnly,
    Both,
}

pub fn estimate_faithful(r: f64, c: f64, tol: f64) -> bool {
    (r - c).abs() <= tol
}

pub fn sign_authorized(c: f64, h: f64) -> bool {
    c.abs() > h
}

pub fn certify_authorized(r: f64, c: f64, h: f64, eps: f64) -> bool {
    (r - c).abs() + h <= eps
}

pub fn claim_regime(c: f64, h: f64, eps: f64) -> ClaimRegime {
    let s = sign_authorized(c, h);
    let cert = certify_authorized(c, c, h, eps);
    match (s, cert) {
        (true, true) => ClaimRegime::Both,
        (true, false) => ClaimRegime::SignOnly,
        (false, true) => ClaimRegime::CertifyOnly,
        (false, false) => ClaimRegime::Neither,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReportDecision {
    pub look_n: usize,
    pub contract: Contract,
    pub estimate_released: bool,
    pub estimate_r: Option<f64>,
    pub half_width: f64,
    pub sign_claim: Option<i8>,
    pub certified: bool,
    pub regime: ClaimRegime,
}

pub fn evaluate_report_contract(
    looks: &[(usize, f64, f64)],
    eps: f64,
    contract: Contract,
) -> ReportDecision {
    assert!(!looks.is_empty());
    let last_idx = looks.len() - 1;
    for (i, &(n, c, h)) in looks.iter().enumerate() {
        let prec = h <= eps;
        if prec || i == last_idx {
            let sgn = if sign_authorized(c, h) {
                Some(if c > 0.0 { 1 } else { -1 })
            } else {
                None
            };
            let release = matches!(contract, Contract::Separated) || prec;
            return ReportDecision {
                look_n: n,
                contract,
                estimate_released: release,
                estimate_r: if release { Some(c) } else { None },
                half_width: h,
                sign_claim: sgn,
                certified: prec,
                regime: claim_regime(c, h, eps),
            };
        }
    }
    unreachable!()
}

// ---------------------------------------------------------------------------
// Layer 3: Task-specific action gates (Proposition 1, Algorithm 2)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionA {
    Pos,
    Neg,
    Abstain,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionB {
    Accept,
    Reject,
    Abstain,
}

pub fn action_a_single(c: f64, h: f64, eps: f64, uniform_gate: bool) -> ActionA {
    if uniform_gate && h > eps {
        return ActionA::Abstain;
    }
    if c - h > 0.0 {
        ActionA::Pos
    } else if c + h < 0.0 {
        ActionA::Neg
    } else {
        ActionA::Abstain
    }
}

pub fn action_b_single(c: f64, h: f64, eps: f64, tau: f64, uniform_gate: bool) -> ActionB {
    if uniform_gate && h > eps {
        return ActionB::Abstain;
    }
    let lo = c - h;
    let hi = c + h;
    if lo >= -tau && hi <= tau {
        ActionB::Accept
    } else if hi < -tau || lo > tau {
        ActionB::Reject
    } else {
        ActionB::Abstain
    }
}

pub fn run_sequential_action_a(
    looks: &[(usize, f64, f64)],
    eps: f64,
    uniform_gate: bool,
) -> (usize, ActionA) {
    assert!(!looks.is_empty());
    let last_idx = looks.len() - 1;
    for (i, &(n, c, h)) in looks.iter().enumerate() {
        let dir_ok = c.abs() > h;
        let prec_ok = h <= eps;
        let ready = if uniform_gate { dir_ok && prec_ok } else { dir_ok };
        if ready || i == last_idx {
            if ready {
                return (n, if c > 0.0 { ActionA::Pos } else { ActionA::Neg });
            }
            return (n, ActionA::Abstain);
        }
    }
    unreachable!()
}

pub fn run_sequential_action_b(
    looks: &[(usize, f64, f64)],
    eps: f64,
    tau: f64,
    uniform_gate: bool,
) -> (usize, ActionB) {
    assert!(!looks.is_empty());
    let last_idx = looks.len() - 1;
    for (i, &(n, c, h)) in looks.iter().enumerate() {
        let prec_ok = h <= eps;
        let lo = c - h;
        let hi = c + h;
        let inside = lo >= -tau && hi <= tau;
        let outside = hi < -tau || lo > tau;
        let task_ok = inside || outside;
        let stop = (if uniform_gate { prec_ok } else { task_ok }) || (i == last_idx);
        if stop {
            if !uniform_gate || prec_ok {
                if inside {
                    return (n, ActionB::Accept);
                }
                if outside {
                    return (n, ActionB::Reject);
                }
            }
            return (n, ActionB::Abstain);
        }
    }
    unreachable!()
}

// ---------------------------------------------------------------------------
// Algorithm 3: Blind-reference three-valued grading
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefGrade {
    Supported,
    Contradicted,
    Unresolved,
    Abstain,
}

pub fn grade_point(r: f64, eps: f64, ref_lo: f64, ref_hi: f64) -> RefGrade {
    let lo = r - eps;
    let hi = r + eps;
    if ref_lo >= lo && ref_hi <= hi {
        RefGrade::Supported
    } else if ref_hi < lo || ref_lo > hi {
        RefGrade::Contradicted
    } else {
        RefGrade::Unresolved
    }
}

pub fn grade_direction(sgn: i8, ref_lo: f64, ref_hi: f64) -> RefGrade {
    if sgn > 0 {
        if ref_lo > 0.0 {
            RefGrade::Supported
        } else if ref_hi < 0.0 {
            RefGrade::Contradicted
        } else {
            RefGrade::Unresolved
        }
    } else if sgn < 0 {
        if ref_hi < 0.0 {
            RefGrade::Supported
        } else if ref_lo > 0.0 {
            RefGrade::Contradicted
        } else {
            RefGrade::Unresolved
        }
    } else {
        RefGrade::Unresolved
    }
}

pub fn grade_equivalence(decision: ActionB, tau: f64, ref_lo: f64, ref_hi: f64) -> RefGrade {
    match decision {
        ActionB::Accept => {
            if ref_lo >= -tau && ref_hi <= tau {
                RefGrade::Supported
            } else if ref_hi < -tau || ref_lo > tau {
                RefGrade::Contradicted
            } else {
                RefGrade::Unresolved
            }
        }
        ActionB::Reject => {
            if ref_hi < -tau || ref_lo > tau {
                RefGrade::Supported
            } else if ref_lo >= -tau && ref_hi <= tau {
                RefGrade::Contradicted
            } else {
                RefGrade::Unresolved
            }
        }
        ActionB::Abstain => RefGrade::Abstain,
    }
}

// ---------------------------------------------------------------------------
// Parity signature helper (compact FNV-1a 64-bit digest over test cases)
// ---------------------------------------------------------------------------

pub fn fnv1a_update(mut hash: u64, byte: u8) -> u64 {
    hash ^= byte as u64;
    hash.wrapping_mul(0x1000_0000_1B3)
}

pub fn parity_digest(seed: u64, n_cases: usize) -> (u64, usize, usize, usize) {
    let mut rng = SplitMix64::new(seed);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut pass_floor = 0usize;
    let mut suppressed = 0usize;
    let mut added_reject = 0usize;

    for i in 0..n_cases {
        let eps = rng.uniform(0.5, 10.0);
        let beta = rng.uniform(0.0, 12.0);
        let delta = rng.uniform(0.0, 15.0);
        let fv = match reference_floor_check(delta, beta, eps) {
            FloorVerdict::Pass => { pass_floor += 1; 1u8 }
            FloorVerdict::Fail => 2u8,
            FloorVerdict::Unresolved => 3u8,
        };
        let c0 = rng.uniform(-30.0, 30.0);
        let h0 = rng.uniform(0.1, 15.0);
        let c1 = rng.uniform(-30.0, 30.0);
        let h1 = rng.uniform(0.1, 15.0);
        let c2 = rng.uniform(-30.0, 30.0);
        let h2 = rng.uniform(0.1, 15.0);
        let looks = [(4usize, c0, h0), (12usize, c1, h1), (20usize, c2, h2)];

        let rb = evaluate_report_contract(&looks, eps, Contract::Bundled);
        let rs = evaluate_report_contract(&looks, eps, Contract::Separated);
        if !rb.estimate_released && rs.estimate_released {
            suppressed += 1;
        }
        let ua = action_a_single(c0, h0, eps, true);
        let ta = action_a_single(c0, h0, eps, false);
        let ub = action_b_single(c0, h0, eps, eps, true);
        let tb = action_b_single(c0, h0, eps, eps, false);
        if ub == ActionB::Abstain && tb == ActionB::Reject {
            added_reject += 1;
        }
        let tau = if i % 2 == 0 { eps * 1.8 } else { eps * 0.4 };
        let (nb, ab) = run_sequential_action_b(&looks, eps, tau, false);

        h = fnv1a_update(h, fv);
        h = fnv1a_update(h, rb.estimate_released as u8);
        h = fnv1a_update(h, rs.estimate_released as u8);
        h = fnv1a_update(h, rb.certified as u8);
        h = fnv1a_update(h, ua as u8);
        h = fnv1a_update(h, ta as u8);
        h = fnv1a_update(h, ub as u8);
        h = fnv1a_update(h, tb as u8);
        h = fnv1a_update(h, (nb & 0xFF) as u8);
        h = fnv1a_update(h, ab as u8);
    }
    (h, pass_floor, suppressed, added_reject)
}
