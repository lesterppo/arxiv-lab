//! Undo repair by alternative-set journal + unanimity replay.
//! Paper: arXiv 2612.48887. Mirror of ../undo_repair.py + experiment.py
//! generation (same LCG, same consumption order) for parity checking.
//! Kinds: 0 assign, 1 add, 2 floor, 3 ceil, 4 copy, 5 scaled_copy, 6 add_src.

pub type State = [Option<i64>; 4];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Op {
    pub kind: u8,
    pub target: usize,
    pub param: Option<i64>,
    pub src: i32,
}

pub const SCALES: [i64; 4] = [-2, -1, 2, 3];

pub fn apply_op(op: &Op, state: &State) -> Option<State> {
    let cur = state[op.target];
    let p = op.param;
    let val: Option<i64> = match op.kind {
        0 => p,
        1 => Some(cur? + p?),
        2 => Some(cur?.max(p?)),
        3 => Some(cur?.min(p?)),
        4 => state[op.src as usize],
        5 => Some(p? * state[op.src as usize]?),
        6 => Some(state[op.src as usize]? + p?),
        _ => panic!("unknown kind"),
    };
    let mut out = *state;
    out[op.target] = val;
    Some(out)
}

pub fn candidates_for(before: &State, after: &State, target: usize) -> Vec<Op> {
    for i in 0..4 {
        if i != target && before[i] != after[i] {
            return Vec::new();
        }
    }
    let (b, a) = (before[target], after[target]);
    let mut cands = vec![Op { kind: 0, target, param: a, src: -1 }];
    if let (Some(bv), Some(av)) = (b, a) {
        cands.push(Op { kind: 1, target, param: Some(av - bv), src: -1 });
        if av >= bv {
            cands.push(Op { kind: 2, target, param: Some(av), src: -1 });
        }
        if av <= bv {
            cands.push(Op { kind: 3, target, param: Some(av), src: -1 });
        }
    }
    for src in 0..4 {
        if src == target {
            continue;
        }
        let s = before[src];
        if s == a {
            cands.push(Op { kind: 4, target, param: Some(0), src: src as i32 });
        }
        if let (Some(sv), Some(av)) = (s, a) {
            for k in SCALES {
                if k * sv == av {
                    cands.push(Op { kind: 5, target, param: Some(k), src: src as i32 });
                }
            }
            cands.push(Op { kind: 6, target, param: Some(av - sv), src: src as i32 });
        }
    }
    let mut out: Vec<Op> = Vec::new();
    for c in cands {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

pub fn filter_by_example(cands: &[Op], z: &State, reply: &Option<State>) -> Vec<Op> {
    cands.iter().cloned().filter(|c| &apply_op(c, z) == reply).collect()
}

pub fn choose_example(cands: &[Op], before: &State) -> (Option<State>, i64) {
    let menu: [Option<i64>; 5] = [Some(0), Some(7), Some(17), Some(42), None];
    let (mut best_z, mut best_score) = (None, 0i64);
    for cell in 0..4 {
        for v in menu {
            if before[cell] == v {
                continue;
            }
            let mut z = *before;
            z[cell] = v;
            // key: None = undefined, Some(cell value) otherwise
            let mut counts: Vec<(Option<Option<i64>>, i64)> = Vec::new();
            for c in cands {
                let key = apply_op(c, &z).map(|out| out[c.target]);
                match counts.iter_mut().find(|(k, _)| *k == key) {
                    Some(entry) => entry.1 += 1,
                    None => counts.push((key, 1)),
                }
            }
            let n = cands.len() as i64;
            let score = n * n - counts.iter().map(|(_, c)| c * c).sum::<i64>();
            if score > best_score {
                best_z = Some(z);
                best_score = score;
            }
        }
    }
    (best_z, best_score)
}

pub fn undo_final_unanimity(start: &State, cand_sets: &[Vec<Op>]) -> Option<State> {
    if cand_sets.iter().any(|c| c.is_empty()) {
        return None;
    }
    let mut states: Vec<State> = vec![*start];
    let mut undefined = false;
    for cands in cand_sets {
        let mut nxt: Vec<State> = Vec::new();
        for st in &states {
            for c in cands {
                match apply_op(c, st) {
                    None => undefined = true,
                    Some(out) => {
                        if !nxt.contains(&out) {
                            nxt.push(out);
                        }
                    }
                }
            }
        }
        states = nxt;
    }
    if undefined || states.len() != 1 {
        None
    } else {
        Some(states[0])
    }
}

pub fn undo_intermediate_unanimity(start: &State, cand_sets: &[Vec<Op>]) -> Option<State> {
    if cand_sets.iter().any(|c| c.is_empty()) {
        return None;
    }
    let mut states: Vec<State> = vec![*start];
    for cands in cand_sets {
        let mut nxt: Vec<State> = Vec::new();
        let mut undefined = false;
        for st in &states {
            for c in cands {
                match apply_op(c, st) {
                    None => undefined = true,
                    Some(out) => {
                        if !nxt.contains(&out) {
                            nxt.push(out);
                        }
                    }
                }
            }
        }
        if undefined || nxt.len() != 1 {
            return None;
        }
        states = nxt;
    }
    Some(states[0])
}

pub fn undo_unique_operation(start: &State, cand_sets: &[Vec<Op>]) -> Option<State> {
    if cand_sets.iter().any(|c| c.len() != 1) {
        return None;
    }
    let mut state = *start;
    for cands in cand_sets {
        state = apply_op(&cands[0], &state)?;
    }
    Some(state)
}

pub fn truth_replay(start: &State, true_ops: &[Op]) -> Option<State> {
    let mut state = *start;
    for op in true_ops {
        state = apply_op(op, &state)?;
    }
    Some(state)
}

pub struct Lcg {
    pub state: u64,
}

impl Lcg {
    pub fn new(seed: u64) -> Self {
        Lcg { state: seed }
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.state >> 33) % n
    }
}

pub fn gen_history(rng: &mut Lcg) -> (Vec<State>, Vec<Op>, usize) {
    let mut initial: State = [None; 4];
    for cell in initial.iter_mut() {
        *cell = if rng.below(10) == 0 {
            None
        } else {
            Some(rng.below(31) as i64)
        };
    }
    let total = 4 + rng.below(3) as usize;
    let withdraw = rng.below((total - 2) as u64) as usize;
    let mut states = vec![initial];
    let mut true_ops: Vec<Op> = Vec::new();
    for _ in 0..total {
        let mut chosen: Option<(Op, State)> = None;
        for _attempt in 0..20 {
            let kind = rng.below(7) as u8;
            let target = rng.below(4) as usize;
            let mut src = rng.below(4) as usize;
            if src == target {
                src = (src + 1) % 4;
            }
            let cur = states.last().unwrap()[target];
            let param: Option<i64> = match kind {
                0 => {
                    if rng.below(8) == 0 {
                        None
                    } else {
                        Some(rng.below(41) as i64)
                    }
                }
                1 => {
                    let d = rng.below(21) as i64 - 10;
                    Some(if d == 0 { 3 } else { d })
                }
                2 => Some(match cur {
                    Some(cv) => cv + 1 + rng.below(15) as i64,
                    None => 0,
                }),
                3 => Some(match cur {
                    Some(cv) => cv - 1 - rng.below(15) as i64,
                    None => 0,
                }),
                4 => Some(0),
                5 => Some(SCALES[rng.below(4) as usize]),
                _ => Some(rng.below(21) as i64 - 10),
            };
            let cand = Op {
                kind,
                target,
                param,
                src: if matches!(kind, 4 | 5 | 6) { src as i32 } else { -1 },
            };
            if let Some(out) = apply_op(&cand, states.last().unwrap()) {
                chosen = Some((cand, out));
                break;
            }
        }
        let (op, out) = chosen.unwrap_or_else(|| {
            let op = Op { kind: 0, target: 0, param: Some(7), src: -1 };
            let out = apply_op(&op, states.last().unwrap()).unwrap();
            (op, out)
        });
        true_ops.push(op);
        states.push(out);
    }
    (states, true_ops, withdraw)
}

pub fn journal(
    rng: &mut Lcg,
    states: &[State],
    true_ops: &[Op],
    withdraw: usize,
) -> Vec<Vec<Op>> {
    let mut with_ex: Vec<Vec<Op>> = Vec::new();
    for t in (withdraw + 1)..true_ops.len() {
        let mut cands = candidates_for(&states[t], &states[t + 1], true_ops[t].target);
        if rng.below(10) < 7 && rng.below(10) >= 2 {
            let (z, _score) = choose_example(&cands, &states[t]);
            if let Some(z) = z {
                let reply = apply_op(&true_ops[t], &z);
                cands = filter_by_example(&cands, &z, &reply);
            }
        }
        with_ex.push(cands);
    }
    with_ex
}

pub fn enc(state: &Option<State>) -> String {
    match state {
        None => "U".to_string(),
        Some(s) => s
            .iter()
            .map(|c| match c {
                None => "N".to_string(),
                Some(v) => v.to_string(),
            })
            .collect::<Vec<_>>()
            .join(","),
    }
}

pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for byte in data {
        h ^= *byte as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
