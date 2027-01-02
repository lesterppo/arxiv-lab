//! ProtoGuard mechanism port (arXiv:2612.48936): protocol validation +
//! deterministic pre-delivery monitor. Zero dependencies, integer-coded,
//! bit-exact with the Python session implementation.

pub const KIND_NORMAL: i64 = 0;
pub const KIND_DECISION: i64 = 1;
pub const KIND_ACTION: i64 = 2;

pub const D_EMPTY: u64 = 1;
pub const D_DEADLOCK: u64 = 2;
pub const D_UNREACHABLE: u64 = 4;
pub const D_NONDET: u64 = 8;
pub const D_PREMATURE: u64 = 16;
pub const D_BAD_ENDPOINT: u64 = 32;
pub const D_NO_TERMINAL: u64 = 64;
pub const D_TERMINAL_OUTGOING: u64 = 128;

/// Transition: (src, sender, receiver, msg, kind, dst)
pub type Transition = (i64, i64, i64, i64, i64, i64);

#[derive(Clone, Debug)]
pub struct Protocol {
    pub n_states: i64,
    pub n_roles: i64,
    pub initial: i64,
    pub terminals: Vec<i64>,
    pub transitions: Vec<Transition>,
}

fn reachable(p: &Protocol, banned: &dyn Fn(&Transition) -> bool) -> Vec<bool> {
    let n = p.n_states.max(0) as usize;
    let mut seen = vec![false; n];
    if p.initial < 0 || p.initial >= p.n_states {
        return seen;
    }
    let mut stack = vec![p.initial];
    seen[p.initial as usize] = true;
    while let Some(s) = stack.pop() {
        for t in &p.transitions {
            if t.0 == s && !banned(t) && t.5 >= 0 && t.5 < p.n_states {
                if !seen[t.5 as usize] {
                    seen[t.5 as usize] = true;
                    stack.push(t.5);
                }
            }
        }
    }
    seen
}

/// Defect mask, same bits/semantics as Python `validate`.
pub fn validate(p: &Protocol) -> u64 {
    let mut mask = 0u64;
    if p.n_states <= 0 || p.n_roles <= 0 || p.initial < 0 || p.initial >= p.n_states {
        return D_EMPTY;
    }
    if p.transitions.is_empty() && !p.terminals.contains(&p.initial) {
        mask |= D_EMPTY;
    }
    if p.terminals.is_empty() {
        mask |= D_NO_TERMINAL;
    }
    for t in &p.terminals {
        if *t < 0 || *t >= p.n_states {
            mask |= D_BAD_ENDPOINT;
        }
    }
    let mut seen_keys: Vec<(i64, i64, i64, i64)> = Vec::new();
    let mut outgoing = vec![0i64; p.n_states as usize];
    for t in &p.transitions {
        let (src, sender, receiver, msg, kind, dst) = *t;
        if src < 0 || src >= p.n_states || dst < 0 || dst >= p.n_states
            || sender < 0 || sender >= p.n_roles || receiver < 0
            || receiver >= p.n_roles || sender == receiver
            || !(0..=2).contains(&kind)
        {
            mask |= D_BAD_ENDPOINT;
            continue;
        }
        outgoing[src as usize] += 1;
        let key = (src, sender, receiver, msg);
        if seen_keys.contains(&key) {
            mask |= D_NONDET;
        } else {
            seen_keys.push(key);
        }
        if p.terminals.contains(&src) {
            mask |= D_TERMINAL_OUTGOING;
        }
    }
    let reach = reachable(p, &|_| false);
    for s in 0..p.n_states {
        if !reach[s as usize] {
            mask |= D_UNREACHABLE;
        } else if !p.terminals.contains(&s) && outgoing[s as usize] == 0 {
            mask |= D_DEADLOCK;
        }
    }
    let mut roles: Vec<i64> = Vec::new();
    for t in &p.transitions {
        if t.4 == KIND_ACTION && !roles.contains(&t.1) {
            roles.push(t.1);
        }
    }
    for role in roles {
        let reach_nd = reachable(p, &|t: &Transition| {
            t.4 == KIND_DECISION && t.2 == role
        });
        for t in &p.transitions {
            if t.4 == KIND_ACTION && t.1 == role && t.0 >= 0 && t.0 < p.n_states
                && reach_nd[t.0 as usize]
            {
                mask |= D_PREMATURE;
            }
        }
    }
    mask
}

pub struct Monitor {
    proto: Protocol,
    pub state: i64,
    pub delivered: u64,
    pub blocked: u64,
    pub delivered_violations: u64,
}

impl Monitor {
    pub fn new(proto: Protocol) -> Self {
        let state = proto.initial;
        Monitor { proto, state, delivered: 0, blocked: 0, delivered_violations: 0 }
    }
    pub fn complete(&self) -> bool {
        self.proto.terminals.contains(&self.state)
    }
    pub fn propose(&mut self, sender: i64, receiver: i64, msg: i64) -> bool {
        for t in &self.proto.transitions {
            if t.0 == self.state && t.1 == sender && t.2 == receiver && t.3 == msg {
                self.state = t.5;
                self.delivered += 1;
                return true;
            }
        }
        self.blocked += 1;
        false
    }
}

pub struct Lcg {
    x: u64,
}

impl Lcg {
    pub fn new(seed: u64) -> Self {
        Lcg { x: seed.wrapping_mul(2685821657736338717).wrapping_add(1) }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.x = self.x.wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.x >> 11
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

pub fn fnv1a(values: &[u64]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for v in values {
        let mut x = *v;
        for _ in 0..8 {
            h ^= x & 0xFF;
            h = h.wrapping_mul(1099511628211);
            x >>= 8;
        }
    }
    h
}

/// Same generated-case spec as Python experiment.parity_digest.
pub fn parity_digest(n_cases: u64) -> u64 {
    let mut values: Vec<u64> = Vec::new();
    for i in 0..n_cases {
        let mut rng = Lcg::new(1000003 + i * 97);
        let n_states = 3 + rng.below(6) as i64;
        let n_roles = 2 + rng.below(3) as i64;
        let n_tr = rng.below(12);
        let mut tr = Vec::new();
        for _ in 0..n_tr {
            tr.push((
                rng.below(n_states as u64) as i64,
                rng.below(n_roles as u64) as i64,
                rng.below(n_roles as u64) as i64,
                rng.below(5) as i64,
                rng.below(3) as i64,
                rng.below(n_states as u64) as i64,
            ));
        }
        let terminals = if rng.below(4) != 0 { vec![n_states - 1] } else { vec![] };
        let proto = Protocol { n_states, n_roles, initial: 0, terminals, transitions: tr };
        let mask = validate(&proto);
        let mut mon = Monitor::new(proto);
        for _ in 0..20 {
            let s = rng.below(n_roles as u64) as i64;
            let r = rng.below(n_roles as u64) as i64;
            let m = rng.below(5) as i64;
            mon.propose(s, r, m);
        }
        values.extend_from_slice(&[mask, mon.delivered, mon.blocked, mon.state as u64]);
    }
    fnv1a(&values)
}
