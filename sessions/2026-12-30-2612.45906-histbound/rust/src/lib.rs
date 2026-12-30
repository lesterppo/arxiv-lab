//! HistBound mechanism port (arXiv:2612.45906): authorization-history
//! scope binding. Zero dependencies, integer-only, deterministic.
//! Event = [kind, principal, grant, task, approval, session, amount].

pub const SPEND: i64 = 0;
pub const READ: i64 = 1;
pub const DISCLOSE: i64 = 2;
pub const APPROVE: i64 = 3;
pub const EFFECT: i64 = 4;
pub const USE: i64 = 5;
pub const F_BUDGET: i64 = 0;
pub const F_COOCC: i64 = 1;
pub const F_ORDER: i64 = 2;
pub const F_CONSUME: i64 = 3;
pub const BUDGET_LIMIT: i64 = 100;

pub struct Lcg(pub i64);
impl Lcg {
    pub fn next(&mut self) -> i64 {
        self.0 = (1103515245i64.wrapping_mul(self.0) + 12345) & 0x7fff_ffff;
        self.0
    }
    pub fn below(&mut self, m: i64) -> i64 {
        (self.next() >> 16) % m
    }
}

pub fn owner_field(family: i64) -> usize {
    match family {
        F_BUDGET => 2,
        F_COOCC | F_ORDER => 3,
        _ => 4,
    }
}

pub fn gen_case(seed: i64) -> (i64, Vec<[i64; 7]>) {
    let mut r = Lcg(seed & 0x7fff_ffff);
    let family = r.below(4);
    let n = 6 + r.below(9);
    let mut events = Vec::new();
    for _ in 0..n {
        let task = r.below(4);
        let grant = task / 2;
        let principal = if r.below(4) == 0 { 1 } else { 0 };
        let session = r.below(4);
        let approval = r.below(4);
        let amount = 10 + r.below(61);
        let kind = match family {
            F_BUDGET => SPEND,
            F_COOCC => if r.below(2) == 1 { DISCLOSE } else { READ },
            F_ORDER => if r.below(2) == 1 { EFFECT } else { APPROVE },
            _ => if r.below(3) == 0 { APPROVE } else { USE },
        };
        events.push([kind, principal, grant, task, approval, session, amount]);
    }
    (family, events)
}

/// Returns (decision, new_state); decision -1 = history event.
pub fn transition(family: i64, state: i64, ev: &[i64; 7]) -> (i64, i64) {
    match ev[0] {
        SPEND => {
            let ok = state + ev[6] <= BUDGET_LIMIT;
            (if ok { 1 } else { 0 }, if ok { state + ev[6] } else { state })
        }
        READ => (-1, 1),
        DISCLOSE => (if state != 0 { 0 } else { 1 }, state),
        APPROVE => (-1, if family == F_ORDER { 1 } else { state }),
        EFFECT => (if state != 0 { 1 } else { 0 }, state),
        USE => (if state != 0 { 0 } else { 1 }, 1),
        _ => panic!("bad kind"),
    }
}

/// binding: 0=session 1=principal 2=task 3=grant 4=histbound
pub fn run_binding(family: i64, events: &[[i64; 7]], binding: i64) -> Vec<i64> {
    let field = match binding {
        0 => 5,
        1 => 1,
        2 => 3,
        3 => 2,
        _ => owner_field(family),
    };
    let mut states = [0i64; 64];
    let mut decisions = Vec::new();
    for ev in events {
        let key = ev[field] as usize;
        let (dec, ns) = transition(family, states[key], ev);
        states[key] = ns;
        if dec >= 0 {
            decisions.push(dec);
        }
    }
    decisions
}

pub fn run_oracle(family: i64, events: &[[i64; 7]]) -> Vec<i64> {
    let field = owner_field(family);
    let mut decisions = Vec::new();
    let mut history: Vec<(i64, [i64; 7], i64)> = Vec::new();
    for ev in events {
        let owner = ev[field];
        let mut state = 0;
        for (o, pev, pdec) in &history {
            if *o == owner && (*pdec == -1 || *pdec == 1) {
                state = transition(family, state, pev).1;
            }
        }
        let (dec, _) = transition(family, state, ev);
        history.push((owner, *ev, dec));
        if dec >= 0 {
            decisions.push(dec);
        }
    }
    decisions
}

pub fn parity_digest(n_cases: i64, seed0: i64) -> u64 {
    let mut h: u64 = 14695981039346656037;
    let mut feed = |h: &mut u64, b: u8| {
        *h ^= b as u64;
        *h = h.wrapping_mul(1099511628211);
    };
    for i in 0..n_cases {
        let (family, events) = gen_case(seed0 + i);
        feed(&mut h, family as u8);
        for binding in [4i64, 0, 1] {
            for d in run_binding(family, &events, binding) {
                feed(&mut h, d as u8);
            }
        }
    }
    h
}
