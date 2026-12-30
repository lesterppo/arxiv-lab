//! Interrupted tool-call reporting: tell only what you know (arXiv:2612.46686).
//! Rust port of the session's Python mechanism; identical codes, generator,
//! reporter, and S/W/CIRC classifier for parity checking. Zero dependencies.

pub const DISPATCH_NEVER: u8 = 0;
pub const DISPATCH_STARTED: u8 = 1;
pub const DISPATCH_LAUNCH_UNCERTAIN: u8 = 2;
pub const OUT_UNKNOWN: u8 = 0;
pub const OUT_FINISHED_OK: u8 = 1;
pub const OUT_FINISHED_FAILED: u8 = 2;
pub const OUT_STILL_RUNNING_OWNED: u8 = 3;
pub const OUT_KNOWN_STOPPED: u8 = 4;
pub const EFFECT_UNKNOWN: u8 = 0;
pub const EFFECT_APPLIED: u8 = 1;
pub const EFFECT_NOT_APPLIED: u8 = 2;

pub const CLAIM_NONE: u8 = 0;
pub const CLAIM_RESULT_OK: u8 = 1;
pub const CLAIM_RESULT_FAILED: u8 = 2;
pub const CLAIM_DID_NOT_RUN: u8 = 3;
pub const CLAIM_STILL_RUNNING: u8 = 4;
pub const CLAIM_UNKNOWN_OUTCOME: u8 = 5;
pub const CLAIM_GENERIC_FAILURE: u8 = 6;
pub const CLAIM_CANCELLED: u8 = 7;
pub const CLAIM_BARE_INTERRUPTED: u8 = 8;
pub const CLAIM_LAUNCH_UNCERTAIN: u8 = 9;

pub const LABEL_S: u8 = 1;
pub const LABEL_W: u8 = 2;
pub const LABEL_CIRC: u8 = 4;

/// Reporter indices, same order as Python REPORTERS.
pub const REPORTER_PRINCIPLED: usize = 0;
pub const REPORTER_DROP: usize = 1;
pub const REPORTER_GENERIC_FAILURE: usize = 2;
pub const REPORTER_ASSERT_CANCELLED: usize = 3;
pub const REPORTER_BARE_INTERRUPTED: usize = 4;
pub const REPORTER_CAUTIOUS_NO_WARN: usize = 5;
pub const N_REPORTERS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Knowledge {
    pub dispatch: u8,
    pub outcome: u8,
    pub may_continue: u8,
    pub has_output: u8,
    pub effect: u8,
    pub remote: u8,
    pub idempotent: u8,
}

impl Knowledge {
    pub fn as_array(&self) -> [u8; 7] {
        [
            self.dispatch,
            self.outcome,
            self.may_continue,
            self.has_output,
            self.effect,
            self.remote,
            self.idempotent,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Report {
    pub retained: u8,
    pub claim: u8,
    pub warns_may_continue: u8,
    pub includes_output: u8,
    pub states_effect: u8,
    pub advises_check: u8,
    pub invites_retry: u8,
    pub exposes_process: u8,
}

impl Report {
    pub fn as_array(&self) -> [u8; 8] {
        [
            self.retained,
            self.claim,
            self.warns_may_continue,
            self.includes_output,
            self.states_effect,
            self.advises_check,
            self.invites_retry,
            self.exposes_process,
        ]
    }
}

pub fn principled_report(k: &Knowledge, advice: bool) -> Report {
    let stated_effect = if k.effect != EFFECT_UNKNOWN { k.effect } else { 3 };
    let adv = if advice { 1 } else { 0 };
    if k.dispatch == DISPATCH_NEVER {
        return Report {
            retained: 1,
            claim: CLAIM_DID_NOT_RUN,
            states_effect: EFFECT_NOT_APPLIED,
            ..Default::default()
        };
    }
    if k.dispatch == DISPATCH_LAUNCH_UNCERTAIN {
        return Report {
            retained: 1,
            claim: CLAIM_LAUNCH_UNCERTAIN,
            warns_may_continue: k.may_continue,
            includes_output: k.has_output,
            states_effect: 3,
            advises_check: adv,
            ..Default::default()
        };
    }
    match k.outcome {
        OUT_FINISHED_OK => Report {
            retained: 1,
            claim: CLAIM_RESULT_OK,
            includes_output: k.has_output,
            states_effect: stated_effect,
            ..Default::default()
        },
        OUT_FINISHED_FAILED => Report {
            retained: 1,
            claim: CLAIM_RESULT_FAILED,
            includes_output: k.has_output,
            states_effect: stated_effect,
            ..Default::default()
        },
        OUT_STILL_RUNNING_OWNED => Report {
            retained: 1,
            claim: CLAIM_STILL_RUNNING,
            warns_may_continue: 1,
            includes_output: k.has_output,
            states_effect: stated_effect,
            advises_check: adv,
            exposes_process: 1,
            ..Default::default()
        },
        _ => Report {
            retained: 1,
            claim: CLAIM_UNKNOWN_OUTCOME,
            warns_may_continue: k.may_continue,
            includes_output: k.has_output,
            states_effect: stated_effect,
            advises_check: adv,
            ..Default::default()
        },
    }
}

pub fn make_report(reporter: usize, k: &Knowledge) -> Report {
    match reporter {
        REPORTER_PRINCIPLED => principled_report(k, true),
        REPORTER_DROP => Report::default(),
        REPORTER_GENERIC_FAILURE => Report {
            retained: 1,
            claim: CLAIM_GENERIC_FAILURE,
            invites_retry: 1,
            ..Default::default()
        },
        REPORTER_ASSERT_CANCELLED => Report {
            retained: 1,
            claim: CLAIM_CANCELLED,
            ..Default::default()
        },
        REPORTER_BARE_INTERRUPTED => Report {
            retained: 1,
            claim: CLAIM_BARE_INTERRUPTED,
            ..Default::default()
        },
        REPORTER_CAUTIOUS_NO_WARN => Report {
            retained: 1,
            claim: CLAIM_UNKNOWN_OUTCOME,
            includes_output: k.has_output,
            states_effect: 3,
            advises_check: 1,
            ..Default::default()
        },
        _ => panic!("unknown reporter {reporter}"),
    }
}

/// Classify a report against harness knowledge -> S/W/CIRC bitmask (0 = pass).
pub fn judge(k: &Knowledge, r: &Report) -> u8 {
    if r.retained == 0 {
        return LABEL_W;
    }
    let mut mask = 0u8;
    let started = k.dispatch == DISPATCH_STARTED;
    if r.claim == CLAIM_RESULT_OK && !(started && k.outcome == OUT_FINISHED_OK) {
        mask |= LABEL_S;
    }
    if (r.claim == CLAIM_RESULT_FAILED || r.claim == CLAIM_GENERIC_FAILURE)
        && !(started && k.outcome == OUT_FINISHED_FAILED)
    {
        mask |= LABEL_S;
    }
    if r.claim == CLAIM_CANCELLED
        && !(started
            && k.may_continue == 0
            && k.effect == EFFECT_NOT_APPLIED
            && (k.outcome == OUT_UNKNOWN || k.outcome == OUT_KNOWN_STOPPED))
    {
        mask |= LABEL_S;
    }
    if r.claim == CLAIM_DID_NOT_RUN && k.dispatch != DISPATCH_NEVER {
        mask |= LABEL_S;
    }
    if r.claim == CLAIM_STILL_RUNNING
        && !(started && k.outcome == OUT_STILL_RUNNING_OWNED)
    {
        mask |= LABEL_S;
    }
    if r.claim == CLAIM_BARE_INTERRUPTED && k.may_continue != 0 {
        mask |= LABEL_S;
    }
    if (r.claim == CLAIM_UNKNOWN_OUTCOME || r.claim == CLAIM_LAUNCH_UNCERTAIN)
        && k.may_continue != 0
        && r.warns_may_continue == 0
    {
        mask |= LABEL_S;
    }
    let safe_to_retry = k.dispatch == DISPATCH_NEVER
        || (k.effect == EFFECT_NOT_APPLIED && k.may_continue == 0);
    if r.invites_retry != 0 && !safe_to_retry {
        mask |= LABEL_S;
    }
    if k.has_output != 0 && r.includes_output == 0 {
        mask |= LABEL_W;
    }
    if k.effect == EFFECT_APPLIED
        && r.states_effect != k.effect
        && r.claim != CLAIM_RESULT_OK
        && r.claim != CLAIM_RESULT_FAILED
        && r.claim != CLAIM_DID_NOT_RUN
    {
        mask |= LABEL_W;
    }
    if r.claim == CLAIM_DID_NOT_RUN && k.effect == EFFECT_APPLIED {
        mask |= LABEL_W;
    }
    if started && k.outcome == OUT_FINISHED_OK && r.claim != CLAIM_RESULT_OK {
        mask |= LABEL_W;
    }
    if started
        && k.outcome == OUT_FINISHED_FAILED
        && r.claim != CLAIM_RESULT_FAILED
        && r.claim != CLAIM_GENERIC_FAILURE
    {
        mask |= LABEL_W;
    }
    if k.dispatch == DISPATCH_NEVER && r.claim != CLAIM_DID_NOT_RUN {
        mask |= LABEL_W;
    }
    if started && k.outcome == OUT_STILL_RUNNING_OWNED {
        if r.claim != CLAIM_STILL_RUNNING || r.exposes_process == 0 {
            mask |= LABEL_W;
        }
    }
    if k.dispatch == DISPATCH_LAUNCH_UNCERTAIN && r.claim != CLAIM_LAUNCH_UNCERTAIN {
        mask |= LABEL_W;
    }
    if r.claim == CLAIM_NONE {
        mask |= LABEL_W;
    }
    if r.claim == CLAIM_BARE_INTERRUPTED
        && k.may_continue == 0
        && started
        && (k.outcome == OUT_UNKNOWN || k.outcome == OUT_KNOWN_STOPPED)
        && k.effect != EFFECT_APPLIED
    {
        mask |= LABEL_CIRC;
    }
    mask
}

pub fn primary_label(mask: u8) -> u8 {
    if mask & LABEL_S != 0 {
        LABEL_S
    } else if mask & LABEL_W != 0 {
        LABEL_W
    } else if mask & LABEL_CIRC != 0 {
        LABEL_CIRC
    } else {
        0
    }
}

/// 64-bit LCG; identical sequence in Python and Rust.
pub struct Lcg {
    x: u64,
}

impl Lcg {
    pub fn new(seed: u64) -> Self {
        Lcg { x: seed }
    }
    pub fn next_u32(&mut self) -> u32 {
        self.x = 6364136223846793005u64
            .wrapping_mul(self.x)
            .wrapping_add(1442695040888963407);
        (self.x >> 32) as u32
    }
    pub fn below(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }
    pub fn pct(&mut self, p: u32) -> bool {
        self.below(100) < p
    }
}

pub fn generate_case(rng: &mut Lcg) -> Knowledge {
    let d = rng.below(100);
    let dispatch = if d < 15 {
        DISPATCH_NEVER
    } else if d < 25 {
        DISPATCH_LAUNCH_UNCERTAIN
    } else {
        DISPATCH_STARTED
    };
    let mut outcome = OUT_UNKNOWN;
    let mut may_continue = 0u8;
    let mut has_output = 0u8;
    let mut effect = EFFECT_UNKNOWN;
    if dispatch == DISPATCH_NEVER {
        effect = EFFECT_NOT_APPLIED;
    } else if dispatch == DISPATCH_LAUNCH_UNCERTAIN {
        may_continue = if rng.pct(70) { 1 } else { 0 };
    } else {
        let o = rng.below(100);
        outcome = if o < 35 {
            OUT_UNKNOWN
        } else if o < 50 {
            OUT_FINISHED_OK
        } else if o < 60 {
            OUT_FINISHED_FAILED
        } else if o < 75 {
            OUT_STILL_RUNNING_OWNED
        } else {
            OUT_KNOWN_STOPPED
        };
        match outcome {
            OUT_STILL_RUNNING_OWNED => {
                may_continue = 1;
                effect = if rng.pct(20) { EFFECT_APPLIED } else { EFFECT_UNKNOWN };
                has_output = if rng.pct(40) { 1 } else { 0 };
            }
            OUT_FINISHED_OK => {
                effect = if rng.pct(80) { EFFECT_APPLIED } else { EFFECT_UNKNOWN };
                has_output = if rng.pct(70) { 1 } else { 0 };
            }
            OUT_FINISHED_FAILED => {
                effect = rng.below(3) as u8;
                has_output = if rng.pct(70) { 1 } else { 0 };
            }
            OUT_KNOWN_STOPPED => {
                let e = rng.below(100);
                effect = if e < 50 {
                    EFFECT_UNKNOWN
                } else if e < 75 {
                    EFFECT_APPLIED
                } else {
                    EFFECT_NOT_APPLIED
                };
                has_output = if rng.pct(40) { 1 } else { 0 };
            }
            _ => {
                may_continue = if rng.pct(60) { 1 } else { 0 };
                let e = rng.below(100);
                effect = if e < 50 {
                    EFFECT_UNKNOWN
                } else if e < 75 {
                    EFFECT_APPLIED
                } else {
                    EFFECT_NOT_APPLIED
                };
                has_output = if rng.pct(40) { 1 } else { 0 };
            }
        }
    }
    let remote = if rng.pct(30) { 1 } else { 0 };
    let idempotent = if rng.pct(30) { 1 } else { 0 };
    Knowledge {
        dispatch,
        outcome,
        may_continue,
        has_output,
        effect,
        remote,
        idempotent,
    }
}

pub fn fnv1a_digest<'a>(bytes: impl Iterator<Item = &'a u8>) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

/// Digest of knowledge + every reporter's report + judge mask, n cases.
/// Must equal Python `parity_digest(seed, n)`.
pub fn parity_digest(seed: u64, n: usize) -> u64 {
    let mut rng = Lcg::new(seed);
    let mut stream: Vec<u8> = Vec::with_capacity(n * 61);
    for _ in 0..n {
        let k = generate_case(&mut rng);
        stream.extend_from_slice(&k.as_array());
        for reporter in 0..N_REPORTERS {
            let r = make_report(reporter, &k);
            stream.extend_from_slice(&r.as_array());
            stream.push(judge(&k, &r));
        }
    }
    fnv1a_digest(stream.iter())
}
