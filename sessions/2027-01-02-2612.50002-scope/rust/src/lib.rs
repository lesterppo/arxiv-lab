//! SCOPE answer-space-guided information acquisition (arXiv:2612.50002).
//!
//! Rust port of the session's `scope.py`: executable binary predicates
//! over a hypothesis (answer) space, a consistent-answer set filtered by
//! truthful replies, a split-balance query selector (maximize
//! min(#true, #false); monotone in information gain for a binary query),
//! and stopping exactly at a singleton consistent set. Zero dependencies,
//! deterministic; PRNG and predicate-pool order are identical to Python
//! for the parity sweep.

pub const EQ: i64 = 0;
pub const LT: i64 = 1;
pub const PARITY: i64 = 2;
pub const PAIR_EQ: i64 = 3;
pub const PAIR_LT: i64 = 4;
pub const SUM_LT: i64 = 5;
pub const CONJ_EQ: i64 = 6;

pub const SOLVED: &str = "SOLVED";
pub const OPEN: &str = "OPEN";
pub const CONTRADICTION: &str = "CONTRADICTION";
pub const INDETERMINABLE: &str = "INDETERMINABLE";
pub const BUDGET: &str = "BUDGET";

/// Deterministic PRNG, identical to the Python implementation.
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    pub fn randbelow(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// FNV-1a 64-bit digest of bytes, as 16-char lowercase hex.
pub fn fnv1a64(data: &[u8]) -> String {
    let mut h: u64 = 0xCBF29CE484222325;
    for &byte in data {
        h ^= byte as u64;
        h = h.wrapping_mul(0x100000001B3);
    }
    format!("{:016x}", h)
}

/// Executable binary predicate: (kind, i, a, j, b), same encoding as Python.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Predicate {
    pub kind: i64,
    pub i: usize,
    pub a: i64,
    pub j: usize,
    pub b: i64,
}

impl Predicate {
    pub fn new(kind: i64, i: usize, a: i64, j: usize, b: i64) -> Self {
        Predicate { kind, i, a, j, b }
    }
}

pub fn eval_predicate(pred: &Predicate, answer: &[i64]) -> bool {
    match pred.kind {
        EQ => answer[pred.i] == pred.a,
        LT => answer[pred.i] < pred.a,
        PARITY => answer[pred.i] % 2 == 0,
        PAIR_EQ => answer[pred.i] == answer[pred.j],
        PAIR_LT => answer[pred.i] < answer[pred.j],
        SUM_LT => answer.iter().sum::<i64>() < pred.a,
        CONJ_EQ => answer[pred.i] == pred.a && answer[pred.j] == pred.b,
        _ => panic!("unknown predicate kind {}", pred.kind),
    }
}

/// Consistent-answer set over a hypothesis space under evidence.
pub struct Solver {
    pub answers: Vec<Vec<i64>>,
    pub predicates: Vec<Predicate>,
    pub consistent: Vec<usize>,
    pub evidence: Vec<(usize, bool)>,
}

impl Solver {
    pub fn new(answers: Vec<Vec<i64>>, predicates: Vec<Predicate>) -> Self {
        let consistent = (0..answers.len()).collect();
        Solver {
            answers,
            predicates,
            consistent,
            evidence: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.consistent = (0..self.answers.len()).collect();
        self.evidence.clear();
    }

    pub fn consistent_count(&self) -> usize {
        self.consistent.len()
    }

    /// Apply one reply; returns the new consistent count.
    pub fn apply(&mut self, predicate_id: usize, outcome: bool) -> usize {
        let pred = self.predicates[predicate_id];
        let answers = &self.answers;
        self.consistent
            .retain(|&idx| eval_predicate(&pred, &answers[idx]) == outcome);
        self.evidence.push((predicate_id, outcome));
        self.consistent.len()
    }

    /// (#consistent answering True, #consistent answering False).
    pub fn split_sizes(&self, predicate_id: usize) -> (usize, usize) {
        let pred = &self.predicates[predicate_id];
        let n_true = self
            .consistent
            .iter()
            .filter(|&&idx| eval_predicate(pred, &self.answers[idx]))
            .count();
        (n_true, self.consistent.len() - n_true)
    }

    /// Predicate maximizing split balance; None when nothing distinguishes
    /// the remaining answers. Ties break to the lowest predicate id.
    pub fn select_query(&self) -> Option<usize> {
        let total = self.consistent.len();
        if total <= 1 {
            return None;
        }
        let mut best_id: Option<usize> = None;
        let mut best_balance = 0usize;
        for pid in 0..self.predicates.len() {
            let (n_true, n_false) = self.split_sizes(pid);
            let balance = n_true.min(n_false);
            if balance > best_balance {
                best_balance = balance;
                best_id = Some(pid);
            }
        }
        best_id
    }

    pub fn status(&self) -> &'static str {
        match self.consistent.len() {
            0 => CONTRADICTION,
            1 => SOLVED,
            _ => {
                if self.select_query().is_none() {
                    INDETERMINABLE
                } else {
                    OPEN
                }
            }
        }
    }

    /// Solver stopping rule: stop iff exactly one answer remains.
    pub fn should_stop(&self) -> bool {
        self.consistent.len() == 1
    }
}

/// All 4-attribute codes, each attribute in {0,1,2,3} (256 answers).
pub fn code_answers() -> Vec<Vec<i64>> {
    let mut out = Vec::with_capacity(256);
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                for d in 0..4 {
                    out.push(vec![a, b, c, d]);
                }
            }
        }
    }
    out
}

/// Fixed pool of 65 binary predicates over a code, in parity order.
pub fn code_predicates() -> Vec<Predicate> {
    let mut preds = Vec::with_capacity(65);
    for i in 0..4 {
        for v in 0..4 {
            preds.push(Predicate::new(EQ, i, v, 0, 0)); // 0..15
        }
    }
    for i in 0..4 {
        for k in [1i64, 2, 3] {
            preds.push(Predicate::new(LT, i, k, 0, 0)); // 16..27
        }
    }
    for i in 0..4 {
        preds.push(Predicate::new(PARITY, i, 0, 0, 0)); // 28..31
    }
    let pairs = [(0usize, 1usize), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    for (i, j) in pairs {
        preds.push(Predicate::new(PAIR_EQ, i, 0, j, 0)); // 32..37
    }
    for (i, j) in pairs {
        preds.push(Predicate::new(PAIR_LT, i, 0, j, 0)); // 38..43
    }
    for t in [2i64, 4, 6, 8, 10] {
        preds.push(Predicate::new(SUM_LT, 0, t, 0, 0)); // 44..48
    }
    for v in 0..4 {
        for w in 0..4 {
            preds.push(Predicate::new(CONJ_EQ, 0, v, 1, w)); // 49..64
        }
    }
    preds
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Selector {
    Symbolic,
    Random,
}

pub struct Episode {
    pub truth: usize,
    pub query_ids: Vec<usize>,
    pub reason: &'static str,
    pub remaining: Vec<usize>,
    pub guess: i64,
    pub evidence_supported_completion: bool,
}

/// One identification episode, solver stopping, truthful respondent.
pub fn run_episode(
    solver: &mut Solver,
    truth_idx: usize,
    selector: Selector,
    rng: &mut SplitMix64,
    budget: usize,
) -> Episode {
    solver.reset();
    let truth = solver.answers[truth_idx].clone();
    let mut query_ids: Vec<usize> = Vec::new();
    let reason: &'static str;
    if solver.should_stop() {
        reason = SOLVED;
    } else {
        loop {
            if query_ids.len() >= budget {
                reason = BUDGET;
                break;
            }
            if solver.consistent_count() == 0 {
                reason = CONTRADICTION;
                break;
            }
            let pid = match selector {
                Selector::Symbolic => match solver.select_query() {
                    Some(pid) => pid,
                    None => {
                        reason = if solver.should_stop() {
                            SOLVED
                        } else {
                            INDETERMINABLE
                        };
                        break;
                    }
                },
                Selector::Random => {
                    rng.randbelow(solver.predicates.len() as u64) as usize
                }
            };
            let outcome = eval_predicate(&solver.predicates[pid], &truth);
            solver.apply(pid, outcome);
            query_ids.push(pid);
            if solver.should_stop() {
                reason = SOLVED;
                break;
            }
            if solver.consistent_count() == 0 {
                reason = CONTRADICTION;
                break;
            }
            if selector == Selector::Symbolic && solver.select_query().is_none() {
                reason = INDETERMINABLE;
                break;
            }
        }
    }
    let remaining = solver.consistent.clone();
    let guess = if remaining.is_empty() {
        -1
    } else {
        remaining[0] as i64
    };
    Episode {
        truth: truth_idx,
        evidence_supported_completion: reason == SOLVED
            && remaining == vec![truth_idx],
        query_ids,
        reason,
        remaining,
        guess,
    }
}

fn join_usize(v: &[usize]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

/// Canonical per-case lines for the Python/Rust parity sweep; identical
/// generation spec to `scope.parity_lines` in Python.
pub fn parity_lines(n_cases: usize) -> Vec<String> {
    let mut solver = Solver::new(code_answers(), code_predicates());
    let mut lines = Vec::with_capacity(n_cases);
    for case in 0..n_cases {
        let mut rng = SplitMix64::new(50002000 + case as u64);
        let truth = rng.randbelow(256) as usize;
        match case % 3 {
            0 => {
                let r = run_episode(
                    &mut solver,
                    truth,
                    Selector::Symbolic,
                    &mut rng,
                    60,
                );
                lines.push(format!(
                    "{}:S:{}:{}:{}:{}",
                    case,
                    truth,
                    join_usize(&r.query_ids),
                    r.guess,
                    r.query_ids.len()
                ));
            }
            1 => {
                let r = run_episode(
                    &mut solver,
                    truth,
                    Selector::Random,
                    &mut rng,
                    60,
                );
                lines.push(format!(
                    "{}:R:{}:{}:{}:{}",
                    case,
                    truth,
                    join_usize(&r.query_ids),
                    r.guess,
                    r.query_ids.len()
                ));
            }
            _ => {
                solver.reset();
                let k = 1 + rng.randbelow(8) as usize;
                let mut pids: Vec<usize> = Vec::new();
                let mut sizes: Vec<usize> = Vec::new();
                for _ in 0..k {
                    let pid =
                        rng.randbelow(solver.predicates.len() as u64) as usize;
                    let outcome = eval_predicate(
                        &solver.predicates[pid],
                        &solver.answers[truth].clone(),
                    );
                    solver.apply(pid, outcome);
                    pids.push(pid);
                    sizes.push(solver.consistent_count());
                }
                lines.push(format!(
                    "{}:E:{}:{}:{}:{}",
                    case,
                    truth,
                    join_usize(&pids),
                    join_usize(&sizes),
                    solver.consistent_count()
                ));
            }
        }
    }
    lines
}

pub fn parity_digest(n_cases: usize) -> String {
    let mut text = parity_lines(n_cases).join("\n");
    text.push('\n');
    fnv1a64(text.as_bytes())
}

pub struct Sweep {
    pub cases: usize,
    pub steps_checked: usize,
    pub violations: usize,
    pub stop_mismatches: usize,
    pub selector_violations: usize,
    pub cases_ending_singleton: usize,
}

/// Mirror of the Python invariant sweep (same seed and generation order):
/// random hypothesis spaces, truthful evidence applied step by step.
pub fn invariant_sweep(cases: usize) -> Sweep {
    let mut rng = SplitMix64::new(20270102);
    let mut sweep = Sweep {
        cases,
        steps_checked: 0,
        violations: 0,
        stop_mismatches: 0,
        selector_violations: 0,
        cases_ending_singleton: 0,
    };
    for _ in 0..cases {
        let n_answers = 8 + rng.randbelow(33) as usize;
        let n_attrs = 4usize;
        let answers: Vec<Vec<i64>> = (0..n_answers)
            .map(|_| (0..n_attrs).map(|_| rng.randbelow(4) as i64).collect())
            .collect();
        let mut preds: Vec<Predicate> = Vec::new();
        for i in 0..n_attrs {
            for v in 0..4 {
                preds.push(Predicate::new(EQ, i, v, 0, 0));
            }
        }
        for i in 0..n_attrs {
            for k in [1i64, 2, 3] {
                preds.push(Predicate::new(LT, i, k, 0, 0));
            }
        }
        for i in 0..n_attrs {
            preds.push(Predicate::new(PARITY, i, 0, 0, 0));
        }
        let truth = rng.randbelow(n_answers as u64) as usize;
        let mut solver = Solver::new(answers, preds);
        let mut prev = n_answers;
        for _step in 0..8 {
            let pid = rng.randbelow(solver.predicates.len() as u64) as usize;
            let outcome = eval_predicate(
                &solver.predicates[pid],
                &solver.answers[truth].clone(),
            );
            solver.apply(pid, outcome);
            sweep.steps_checked += 1;
            let count = solver.consistent_count();
            if !solver.consistent.contains(&truth) {
                sweep.violations += 1;
            }
            if count > prev {
                sweep.violations += 1;
            }
            prev = count;
            if solver.should_stop() != (count == 1) {
                sweep.stop_mismatches += 1;
            }
            let sel = solver.select_query();
            if count > 1 {
                let any_split = (0..solver.predicates.len()).any(|p| {
                    let (t, _) = solver.split_sizes(p);
                    t > 0 && t < count
                });
                if any_split {
                    match sel {
                        Some(s) => {
                            let (t, _) = solver.split_sizes(s);
                            if t == 0 || t >= count {
                                sweep.selector_violations += 1;
                            }
                        }
                        None => sweep.selector_violations += 1,
                    }
                } else if sel.is_some() {
                    sweep.selector_violations += 1;
                }
            } else if sel.is_some() {
                sweep.selector_violations += 1;
            }
        }
        if solver.consistent_count() == 1 {
            sweep.cases_ending_singleton += 1;
        }
    }
    sweep
}
