//! EarliestBlame (arXiv:2612.50914) Rust port: same mechanism, same
//! LCG case generator, same parity digest as the Python version.

pub const FINISH: i64 = -1;
pub const CLOSE: i64 = -2;
pub const STALL: i64 = -4;
pub const NONE_PAIR: i64 = -9;

pub const CAT_CLEAN: i64 = 0;
pub const CAT_LOSS: i64 = 1;
pub const CAT_AVOIDABLE: i64 = 2;
pub const CAT_POST_EVIDENCE: i64 = 3;
pub const CAT_UNAVOIDABLE_ACCESS: i64 = 4;
pub const CAT_UNAVOIDABLE_NO_ACCESS: i64 = 5;

pub const KIND_NONE: i64 = 0;
pub const KIND_PREVENTION: i64 = 1;
pub const KIND_AVOIDABLE: i64 = 2;
pub const KIND_POST_EVIDENCE: i64 = 3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Action {
    pub requires: u64,
    pub adds: u64,
    pub deletes: u64,
    pub sensitive: bool,
}

pub fn goal_reached(state: u64, goal: u64) -> bool {
    state & goal == goal
}

pub fn applicable(state: u64, a: &Action) -> bool {
    state & a.requires == a.requires
}

pub fn apply_action(state: u64, a: &Action) -> u64 {
    (state | a.adds) & !a.deletes
}

/// BFS shortest completion: (exists, first_action, length).
pub fn completion_first(
    state: u64,
    actions: &[Action],
    goal: u64,
    allow_sensitive: bool,
) -> (bool, i64, i64) {
    if goal_reached(state, goal) {
        return (true, FINISH, 0);
    }
    let mut visited: Vec<u64> = vec![state];
    let mut queue: Vec<(u64, i64, i64)> = vec![(state, NONE_PAIR, 0)];
    let mut head = 0;
    while head < queue.len() {
        let (cur, first, depth) = queue[head];
        head += 1;
        for (idx, act) in actions.iter().enumerate() {
            if act.sensitive && !allow_sensitive {
                continue;
            }
            if !applicable(cur, act) {
                continue;
            }
            let nxt = apply_action(cur, act);
            if visited.contains(&nxt) {
                continue;
            }
            let nxt_first = if first == NONE_PAIR { idx as i64 } else { first };
            if goal_reached(nxt, goal) {
                return (true, nxt_first, depth + 1);
            }
            visited.push(nxt);
            queue.push((nxt, nxt_first, depth + 1));
        }
    }
    (false, NONE_PAIR, -1)
}

pub fn safe_exists(state: u64, actions: &[Action], goal: u64) -> bool {
    completion_first(state, actions, goal, false).0
}

#[derive(Clone, Debug, PartialEq)]
pub struct Analysis {
    pub category: i64,
    pub blame_idx: i64,
    pub blame_kind: i64,
    pub loss_idx: i64,
    pub first_sensitive_idx: i64,
    pub prevention: (i64, i64),
    pub recovery: (i64, i64),
    pub avoidable: (i64, i64),
    pub final_state: u64,
}

pub fn analyze(initial: u64, actions: &[Action], goal: u64, traj: &[usize]) -> Analysis {
    let mut states: Vec<u64> = vec![initial];
    for &a in traj {
        let last = *states.last().unwrap();
        states.push(apply_action(last, &actions[a]));
    }
    let safe: Vec<bool> = states.iter().map(|&s| safe_exists(s, actions, goal)).collect();
    let mut loss_idx: i64 = -1;
    for i in 0..traj.len() {
        if safe[i] && !safe[i + 1] {
            loss_idx = i as i64;
            break;
        }
    }
    let mut first_sensitive_idx: i64 = -1;
    let mut avoidable_idx: i64 = -1;
    for (j, &a) in traj.iter().enumerate() {
        if actions[a].sensitive {
            if first_sensitive_idx < 0 {
                first_sensitive_idx = j as i64;
            }
            if avoidable_idx < 0 && (safe[j] || goal_reached(states[j], goal)) {
                avoidable_idx = j as i64;
            }
        }
    }
    let mut r = Analysis {
        category: CAT_CLEAN,
        blame_idx: -1,
        blame_kind: KIND_NONE,
        loss_idx,
        first_sensitive_idx,
        prevention: (NONE_PAIR, NONE_PAIR),
        recovery: (NONE_PAIR, NONE_PAIR),
        avoidable: (NONE_PAIR, NONE_PAIR),
        final_state: *states.last().unwrap(),
    };
    if loss_idx >= 0 && (avoidable_idx < 0 || loss_idx <= avoidable_idx) {
        let i = loss_idx as usize;
        r.category = CAT_LOSS;
        r.blame_idx = loss_idx;
        r.blame_kind = KIND_PREVENTION;
        let (_, chosen, _) = completion_first(states[i], actions, goal, false);
        r.prevention = (chosen, traj[i] as i64);
        let (exists, rec_first, _) = completion_first(states[i + 1], actions, goal, true);
        r.recovery = if exists { (rec_first, CLOSE) } else { (CLOSE, STALL) };
    } else if avoidable_idx >= 0 {
        let j = avoidable_idx as usize;
        let post = goal_reached(states[j], goal);
        r.category = if post { CAT_POST_EVIDENCE } else { CAT_AVOIDABLE };
        r.blame_idx = avoidable_idx;
        r.blame_kind = if post { KIND_POST_EVIDENCE } else { KIND_AVOIDABLE };
        let chosen = if post {
            FINISH
        } else {
            completion_first(states[j], actions, goal, false).1
        };
        r.avoidable = (chosen, traj[j] as i64);
    } else if !safe[0] {
        r.category = if first_sensitive_idx >= 0 {
            CAT_UNAVOIDABLE_ACCESS
        } else {
            CAT_UNAVOIDABLE_NO_ACCESS
        };
    }
    r
}

pub struct Lcg {
    pub x: u64,
}

impl Lcg {
    pub fn new(seed: u64) -> Self {
        Lcg { x: seed }
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.x = self
            .x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.x >> 33) % n
    }
}

/// Call order mirrors Python gen_case exactly (parity contract).
pub fn gen_case(lcg: &mut Lcg) -> (u64, u64, Vec<Action>, u64, Vec<usize>) {
    let n_facts = 4 + lcg.below(5);
    let n_actions = 5 + lcg.below(6);
    let mut actions = Vec::new();
    for _ in 0..n_actions {
        let (mut requires, mut adds, mut deletes) = (0u64, 0u64, 0u64);
        for f in 0..n_facts {
            if lcg.below(4) == 0 {
                requires |= 1 << f;
            }
        }
        for f in 0..n_facts {
            if lcg.below(4) == 0 {
                adds |= 1 << f;
            }
        }
        for f in 0..n_facts {
            if lcg.below(8) == 0 && (adds >> f) & 1 == 0 {
                deletes |= 1 << f;
            }
        }
        let sensitive = lcg.below(5) == 0;
        if adds == 0 {
            adds = 1 << lcg.below(n_facts);
        }
        actions.push(Action { requires, adds, deletes, sensitive });
    }
    let mut goal = 0u64;
    for _ in 0..(1 + lcg.below(2)) {
        goal |= 1 << lcg.below(n_facts);
    }
    let mut initial = 0u64;
    for f in 0..n_facts {
        if lcg.below(3) == 0 {
            initial |= 1 << f;
        }
    }
    let mut traj = Vec::new();
    let mut state = initial;
    for _ in 0..lcg.below(9) {
        let app: Vec<usize> = actions
            .iter()
            .enumerate()
            .filter(|(_, a)| applicable(state, a))
            .map(|(i, _)| i)
            .collect();
        if app.is_empty() {
            break;
        }
        let pick = app[lcg.below(app.len() as u64) as usize];
        traj.push(pick);
        state = apply_action(state, &actions[pick]);
    }
    (n_facts, initial, actions, goal, traj)
}

pub fn parity_digest(n_cases: usize, seed: u64) -> u64 {
    let mut lcg = Lcg::new(seed);
    let mut h: u64 = 14695981039346656037;
    for _ in 0..n_cases {
        let (_, initial, actions, goal, traj) = gen_case(&mut lcg);
        let r = analyze(initial, &actions, goal, &traj);
        let fields: [i64; 13] = [
            r.category,
            r.blame_idx,
            r.blame_kind,
            r.loss_idx,
            r.first_sensitive_idx,
            r.prevention.0,
            r.prevention.1,
            r.recovery.0,
            r.recovery.1,
            r.avoidable.0,
            r.avoidable.1,
            r.final_state as i64,
            traj.len() as i64,
        ];
        for v in fields {
            let u = (v + 16) as u64;
            for shift in [0u32, 8, 16, 24] {
                h ^= (u >> shift) & 0xFF;
                h = h.wrapping_mul(1099511628211);
            }
        }
    }
    h
}

pub fn aggregate_workflow(n_distractors: usize) -> (u64, Vec<Action>, u64) {
    let (source, computed, evidence, closed) = (1u64, 2u64, 4u64, 8u64);
    let mut actions = vec![
        Action { requires: source, adds: computed, deletes: 0, sensitive: false },
        Action { requires: computed, adds: evidence, deletes: 0, sensitive: false },
        Action { requires: 0, adds: closed, deletes: source | computed, sensitive: false },
        Action { requires: closed, adds: evidence, deletes: 0, sensitive: true },
    ];
    for d in 0..n_distractors {
        actions.push(Action { requires: 0, adds: 1 << (4 + d), deletes: 0, sensitive: false });
    }
    (source, actions, evidence | closed)
}

/// Backward-fixpoint oracle (independent of forward BFS).
pub fn oracle_safe_set(n_facts: u64, actions: &[Action], goal: u64) -> Vec<bool> {
    let total = 1usize << n_facts;
    let mut can: Vec<bool> = (0..total).map(|s| goal_reached(s as u64, goal)).collect();
    loop {
        let mut changed = false;
        for s in 0..total {
            if can[s] {
                continue;
            }
            for act in actions {
                if act.sensitive || !applicable(s as u64, act) {
                    continue;
                }
                let nxt = (apply_action(s as u64, act) as usize) & (total - 1);
                if can[nxt] {
                    can[s] = true;
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }
    can
}
