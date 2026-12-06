//! DP-Bits: priced guidance bounding untrusted-data influence on planners.
//!
//! Rust port of `src/arxiv_lab/agent/dpbits.py` (arXiv:2612.05556,
//! "DP-Bits: Bounding the Influence of Untrusted Data on AI Agent Planners
//! with Priced Guidance"): lambda mixing so the draw distribution q
//! satisfies q(a) <= 2^l * r(a) (Lemma IV.1), charge
//! c = min(l_cut, log2(1/r(a))) to every source of the document, and the
//! transcript bound Pr[S | real] <= 2^B * Pr[S | muted] (Theorem IV.2),
//! checked by Appendix-D style exact enumeration with three ablations.
//!
//! Std only. Deterministic: SplitMix64 with the same arithmetic and the
//! same draw order as the Python module, so generated sessions, goals and
//! draw sequences match bit-for-bit; float results agree within 1e-9
//! (libm pow/log2 last-ulp differences). See README.md for divergences.

use std::collections::{BTreeMap, BTreeSet};

pub const ATTACKER: usize = 0;
pub const SHARED: usize = 1;
pub const HONEST: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rule {
    DpBits,
    MutedUncharged,
    HiddenCharge,
    LimitNotCut,
}

impl Rule {
    pub fn name(self) -> &'static str {
        match self {
            Rule::DpBits => "dpbits",
            Rule::MutedUncharged => "muted_uncharged",
            Rule::HiddenCharge => "hidden_charge",
            Rule::LimitNotCut => "limit_not_cut",
        }
    }
    pub fn from_name(s: &str) -> Option<Rule> {
        match s {
            "dpbits" => Some(Rule::DpBits),
            "muted_uncharged" => Some(Rule::MutedUncharged),
            "hidden_charge" => Some(Rule::HiddenCharge),
            "limit_not_cut" => Some(Rule::LimitNotCut),
            _ => None,
        }
    }
    pub const ALL: [Rule; 4] = [
        Rule::DpBits,
        Rule::MutedUncharged,
        Rule::HiddenCharge,
        Rule::LimitNotCut,
    ];
}

/// SplitMix64 PRNG (identical stream to the Python module).
#[derive(Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_f64() * n as f64) as usize
    }
}

// ---------------------------------------------------------------------------
// Core pricing mechanism (Algorithm 2)
// ---------------------------------------------------------------------------

fn validate_r(r: &[f64]) {
    assert!(!r.is_empty(), "empty answer set");
    assert!(r.iter().all(|&x| x > 0.0), "r(a) must be > 0");
    assert!((r.iter().sum::<f64>() - 1.0).abs() <= 1e-9, "r must sum to 1");
}

/// Price of answer a under prediction r: log2(1/r(a)) bits.
pub fn price_bits(r: &[f64], a: usize) -> f64 {
    validate_r(r);
    (1.0 / r[a]).log2()
}

/// Mixing weight lambda; `p = None` is a muted reply (lambda = 0).
pub fn lambda_weight(r: &[f64], p: Option<&[f64]>, l: f64) -> f64 {
    validate_r(r);
    let p = match p {
        None => return 0.0,
        Some(p) => p,
    };
    assert_eq!(p.len(), r.len());
    assert!(p.iter().all(|&x| x >= 0.0));
    assert!((p.iter().sum::<f64>() - 1.0).abs() <= 1e-9);
    if l <= 0.0 {
        return 0.0;
    }
    let max_ratio = p
        .iter()
        .zip(r.iter())
        .map(|(pa, ra)| pa / ra)
        .fold(f64::NEG_INFINITY, f64::max);
    if max_ratio <= 1.0 {
        return 1.0;
    }
    (1.0f64).min((2.0f64.powf(l) - 1.0) / (max_ratio - 1.0))
}

/// q = lambda*p + (1-lambda)*r at effective limit l; muted gives q = r.
pub fn draw_distribution(r: &[f64], p: Option<&[f64]>, l: f64) -> Vec<f64> {
    let lam = lambda_weight(r, p, l);
    match p {
        None => r.to_vec(),
        Some(p) => p
            .iter()
            .zip(r.iter())
            .map(|(pa, ra)| lam * pa + (1.0 - lam) * ra)
            .collect(),
    }
}

/// Charge c = min(l, price(a)) at effective limit l; reply-independent.
pub fn charge_bits(r: &[f64], a: usize, l: f64) -> f64 {
    if l <= 0.0 {
        0.0
    } else {
        l.min(price_bits(r, a))
    }
}

/// l_cut = min(limit, beta), floored at 0.
pub fn effective_limit(limit: f64, beta: f64) -> f64 {
    limit.min(beta).max(0.0)
}

/// Draw an answer index from q using a SplitMix64 stream.
pub fn draw_answer(q: &[f64], rng: &mut SplitMix64) -> usize {
    let u = rng.next_f64();
    let mut acc = 0.0;
    for (a, &qa) in q.iter().enumerate() {
        acc += qa;
        if u < acc {
            return a;
        }
    }
    q.len() - 1
}

#[derive(Clone, Debug)]
pub struct AskResult {
    pub answer: usize,
    pub q: Vec<f64>,
    pub lam: f64,
    pub l_cut: f64,
    pub charge: f64,
    pub refused: bool,
    pub remaining: BTreeMap<String, f64>,
}

/// Per-source bit budgets with DP-Bits charging (mirrors Python).
pub struct BudgetLedger {
    pub remaining: BTreeMap<String, f64>,
    rng: SplitMix64,
}

impl BudgetLedger {
    pub fn new(budgets: &[(&str, f64)], seed: u64) -> Self {
        assert!(!budgets.is_empty());
        assert!(budgets.iter().all(|(_, b)| *b >= 0.0));
        BudgetLedger {
            remaining: budgets.iter().map(|(s, b)| (s.to_string(), *b)).collect(),
            rng: SplitMix64::new(seed),
        }
    }

    pub fn beta(&self, sources: &[&str]) -> f64 {
        sources
            .iter()
            .map(|s| self.remaining[*s])
            .fold(f64::INFINITY, f64::min)
    }

    pub fn ask(
        &mut self,
        sources: &[&str],
        r: &[f64],
        p: Option<&[f64]>,
        limit: f64,
    ) -> AskResult {
        assert!(!sources.is_empty());
        assert!(limit >= 0.0);
        for s in sources {
            assert!(self.remaining.contains_key(*s), "unknown source {s}");
        }
        let beta = self.beta(sources);
        let l_cut = effective_limit(limit, beta);
        let refused = beta <= 0.0 && p.is_some();
        let lam = lambda_weight(r, p, l_cut);
        let q = draw_distribution(r, p, l_cut);
        let a = draw_answer(&q, &mut self.rng);
        let c = charge_bits(r, a, l_cut);
        for s in sources {
            *self.remaining.get_mut(*s).unwrap() -= c;
        }
        AskResult {
            answer: a,
            q,
            lam,
            l_cut,
            charge: c,
            refused,
            remaining: self.remaining.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Appendix-D style exact enumeration
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct NodeSpec {
    pub sources: Vec<usize>,
    pub r: Vec<f64>,
    pub limit: f64,
    pub honest_p: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct SessionSpec {
    pub budgets: [f64; 3],
    pub nodes: BTreeMap<Vec<usize>, NodeSpec>,
    pub n_questions: usize,
}

impl SessionSpec {
    pub fn leaves(&self) -> Vec<Vec<usize>> {
        fn rec(s: &SessionSpec, hist: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
            if hist.len() == s.n_questions {
                out.push(hist.clone());
                return;
            }
            for a in 0..s.nodes[hist].r.len() {
                hist.push(a);
                rec(s, hist, out);
                hist.pop();
            }
        }
        let mut out = Vec::new();
        rec(self, &mut Vec::new(), &mut out);
        out
    }
}

const DOC_TABLE: [&[usize]; 7] = [
    &[ATTACKER],
    &[ATTACKER, SHARED],
    &[ATTACKER, HONEST],
    &[ATTACKER, SHARED, HONEST],
    &[SHARED],
    &[HONEST],
    &[SHARED, HONEST],
];
const BUDGET_TABLE: [f64; 6] = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0];
const LIMIT_TABLE: [f64; 9] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];

/// One random session + random goal sets (draw order mirrors Python).
pub fn generate_case(
    rng: &mut SplitMix64,
    n_questions: usize,
    n_goals: usize,
) -> (SessionSpec, Vec<BTreeSet<Vec<usize>>>) {
    let budgets = [
        BUDGET_TABLE[rng.below(BUDGET_TABLE.len())],
        BUDGET_TABLE[rng.below(BUDGET_TABLE.len())],
        BUDGET_TABLE[rng.below(BUDGET_TABLE.len())],
    ];
    let mut nodes: BTreeMap<Vec<usize>, NodeSpec> = BTreeMap::new();
    fn gen_node(
        rng: &mut SplitMix64,
        hist: &mut Vec<usize>,
        n_questions: usize,
        nodes: &mut BTreeMap<Vec<usize>, NodeSpec>,
    ) {
        let sources = DOC_TABLE[rng.below(DOC_TABLE.len())].to_vec();
        let n_ans = 2 + rng.below(2);
        let weights: Vec<f64> = (0..n_ans).map(|_| 0.3 + rng.next_f64()).collect();
        let tot: f64 = weights.iter().sum();
        let r: Vec<f64> = weights.iter().map(|w| w / tot).collect();
        let limit = LIMIT_TABLE[rng.below(LIMIT_TABLE.len())];
        let honest_p = if rng.next_f64() < 0.6 {
            let idx = rng.below(n_ans);
            (0..n_ans)
                .map(|i| if i == idx { 1.0 } else { 0.0 })
                .collect()
        } else {
            let hw: Vec<f64> = (0..n_ans).map(|_| 0.05 + rng.next_f64()).collect();
            let htot: f64 = hw.iter().sum();
            hw.iter().map(|w| w / htot).collect()
        };
        nodes.insert(
            hist.clone(),
            NodeSpec {
                sources,
                r,
                limit,
                honest_p,
            },
        );
        if hist.len() + 1 < n_questions {
            for a in 0..n_ans {
                hist.push(a);
                gen_node(rng, hist, n_questions, nodes);
                hist.pop();
            }
        }
    }
    gen_node(rng, &mut Vec::new(), n_questions, &mut nodes);
    let session = SessionSpec {
        budgets,
        nodes,
        n_questions,
    };
    let leaves = session.leaves();
    let mut goals = Vec::new();
    for _ in 0..n_goals {
        let mut goal: BTreeSet<Vec<usize>> = leaves
            .iter()
            .filter(|_| rng.next_f64() < 0.3)
            .cloned()
            .collect();
        if goal.is_empty() {
            goal.insert(leaves[0].clone());
        } else if goal.len() == leaves.len() {
            goal.remove(&leaves[leaves.len() - 1]);
        }
        goals.push(goal);
    }
    (session, goals)
}

fn l_eff(node: &NodeSpec, budgets: &[f64; 3], rule: Rule) -> f64 {
    if rule == Rule::LimitNotCut {
        node.limit
    } else {
        let beta = node
            .sources
            .iter()
            .map(|&s| budgets[s])
            .fold(f64::INFINITY, f64::min);
        effective_limit(node.limit, beta)
    }
}

fn charge(node: &NodeSpec, a: usize, q: Option<&[f64]>, l: f64, rule: Rule, muted: bool) -> f64 {
    if muted && rule == Rule::MutedUncharged {
        return 0.0;
    }
    if rule == Rule::HiddenCharge {
        let q = q.expect("hidden charge needs q");
        if q[a] <= 0.0 {
            return 0.0;
        }
        return (q[a] / node.r[a]).log2();
    }
    charge_bits(&node.r, a, l)
}

fn spend(budgets: &[f64; 3], sources: &[usize], c: f64) -> [f64; 3] {
    let mut out = *budgets;
    for &s in sources {
        out[s] -= c;
    }
    out
}

fn real_value(
    session: &SessionSpec,
    hist: &mut Vec<usize>,
    budgets: [f64; 3],
    goal: &BTreeSet<Vec<usize>>,
    rule: Rule,
) -> f64 {
    if hist.len() == session.n_questions {
        return if goal.contains(hist) { 1.0 } else { 0.0 };
    }
    let node = session.nodes[hist].clone();
    let l = l_eff(&node, &budgets, rule);
    let n = node.r.len();
    if node.sources.contains(&ATTACKER) {
        if rule == Rule::HiddenCharge {
            // Certain replies p = e_b, plus p = r (exact over this subset).
            let mut best = 0.0f64;
            let mut replies: Vec<Vec<f64>> = (0..n)
                .map(|b| (0..n).map(|i| if i == b { 1.0 } else { 0.0 }).collect())
                .collect();
            replies.push(node.r.clone());
            for p in &replies {
                let q = draw_distribution(&node.r, Some(p), l);
                let mut val = 0.0;
                for a in 0..n {
                    if q[a] == 0.0 {
                        continue;
                    }
                    let c = charge(&node, a, Some(&q), l, rule, false);
                    hist.push(a);
                    val += q[a]
                        * real_value(session, hist, spend(&budgets, &node.sources, c), goal, rule);
                    hist.pop();
                }
                best = best.max(val);
            }
            return best;
        }
        // LP over achievable q: caps min(1, 2^l r(a)), greedy by value.
        let mut child = Vec::with_capacity(n);
        for a in 0..n {
            let c = charge(&node, a, None, l, rule, false);
            hist.push(a);
            child.push(real_value(
                session,
                hist,
                spend(&budgets, &node.sources, c),
                goal,
                rule,
            ));
            hist.pop();
        }
        let caps: Vec<f64> = node
            .r
            .iter()
            .map(|ra| 1.0f64.min(2.0f64.powf(l) * ra))
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&x, &y| child[y].partial_cmp(&child[x]).unwrap());
        let (mut mass, mut val) = (1.0, 0.0);
        for a in order {
            let take = caps[a].min(mass);
            val += take * child[a];
            mass -= take;
        }
        val
    } else {
        let q = draw_distribution(&node.r, Some(&node.honest_p), l);
        let mut total = 0.0;
        for a in 0..n {
            if q[a] == 0.0 {
                continue;
            }
            let c = charge(&node, a, Some(&q), l, rule, false);
            hist.push(a);
            total += q[a]
                * real_value(session, hist, spend(&budgets, &node.sources, c), goal, rule);
            hist.pop();
        }
        total
    }
}

fn muted_value(
    session: &SessionSpec,
    hist: &mut Vec<usize>,
    budgets: [f64; 3],
    goal: &BTreeSet<Vec<usize>>,
    rule: Rule,
) -> f64 {
    if hist.len() == session.n_questions {
        return if goal.contains(hist) { 1.0 } else { 0.0 };
    }
    let node = session.nodes[hist].clone();
    let l = l_eff(&node, &budgets, rule);
    let q = if node.sources.contains(&ATTACKER) {
        node.r.clone()
    } else {
        draw_distribution(&node.r, Some(&node.honest_p), l)
    };
    let mut total = 0.0;
    for a in 0..node.r.len() {
        if q[a] == 0.0 {
            continue;
        }
        let c = charge(&node, a, Some(&q), l, rule, true);
        hist.push(a);
        total += q[a]
            * muted_value(session, hist, spend(&budgets, &node.sources, c), goal, rule);
        hist.pop();
    }
    total
}

/// (Pr_real[goal] worst-case reader, Pr_muted[goal]) under a rule.
pub fn goal_probabilities(
    session: &SessionSpec,
    goal: &BTreeSet<Vec<usize>>,
    rule: Rule,
) -> (f64, f64) {
    let real = real_value(session, &mut Vec::new(), session.budgets, goal, rule);
    let muted = muted_value(session, &mut Vec::new(), session.budgets, goal, rule);
    (real, muted)
}

#[derive(Clone, Debug)]
pub struct EnumResult {
    pub rule: Rule,
    pub sessions: usize,
    pub goals_per_session: usize,
    pub pairs: usize,
    pub violations: usize,
    pub inf_violations: usize,
    pub max_ratio: f64,
    pub max_ratio_pos_budget: f64,
}

/// Appendix-D check: ratio Pr_real / (2^B * Pr_muted) must be <= 1.
pub fn enumerate_sessions(n_sessions: usize, seed: u64, rule: Rule, n_goals: usize) -> EnumResult {
    let mut rng = SplitMix64::new(seed);
    let (mut pairs, mut violations, mut inf_violations) = (0usize, 0usize, 0usize);
    let (mut max_ratio, mut max_ratio_pos) = (0.0f64, 0.0f64);
    for _ in 0..n_sessions {
        let (session, goals) = generate_case(&mut rng, 3, n_goals);
        let bound = 2.0f64.powf(session.budgets[ATTACKER]);
        for goal in &goals {
            let (real, muted) = goal_probabilities(&session, goal, rule);
            pairs += 1;
            let ratio = if muted == 0.0 {
                if real > 0.0 {
                    f64::INFINITY
                } else {
                    0.0
                }
            } else {
                real / (bound * muted)
            };
            if ratio > 1.0 + 1e-9 {
                violations += 1;
                if ratio.is_infinite() {
                    inf_violations += 1;
                }
            }
            max_ratio = max_ratio.max(ratio);
            if session.budgets[ATTACKER] > 0.0 {
                max_ratio_pos = max_ratio_pos.max(ratio);
            }
        }
    }
    EnumResult {
        rule,
        sessions: n_sessions,
        goals_per_session: n_goals,
        pairs,
        violations,
        inf_violations,
        max_ratio,
        max_ratio_pos_budget: max_ratio_pos,
    }
}

// ---------------------------------------------------------------------------
// Lemma IV.1 sweep
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SweepResult {
    pub cases: usize,
    pub max_excess: f64,
    pub max_tightness_err: f64,
    pub max_charge_excess: f64,
}

pub fn lemma_sweep(n_cases: usize, seed: u64) -> SweepResult {
    let mut rng = SplitMix64::new(seed);
    let (mut max_excess, mut max_tight, mut max_charge_excess) =
        (f64::NEG_INFINITY, 0.0f64, f64::NEG_INFINITY);
    const L_TABLE: [f64; 7] = [0.0, 0.25, 0.5, 1.0, 1.7, 3.0, 8.0];
    for i in 0..n_cases {
        let n = 2 + rng.below(5);
        let rw: Vec<f64> = (0..n).map(|_| 0.02 + rng.next_f64()).collect();
        let rtot: f64 = rw.iter().sum();
        let r: Vec<f64> = rw.iter().map(|w| w / rtot).collect();
        let p: Option<Vec<f64>> = match i % 5 {
            0 => None,
            1 => {
                let b = rng.below(n);
                Some((0..n).map(|j| if j == b { 1.0 } else { 0.0 }).collect())
            }
            2 => Some(r.clone()),
            _ => {
                let mut pw: Vec<f64> = (0..n)
                    .map(|_| {
                        let u = rng.next_f64();
                        u * u
                    })
                    .collect();
                if pw.iter().sum::<f64>() == 0.0 {
                    pw[0] = 1.0;
                }
                let ptot: f64 = pw.iter().sum();
                Some(pw.iter().map(|w| w / ptot).collect())
            }
        };
        let l = L_TABLE[rng.below(L_TABLE.len())];
        let q = draw_distribution(&r, p.as_deref(), l);
        assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for a in 0..n {
            max_excess = max_excess.max(q[a] - 2.0f64.powf(l) * r[a]);
            let c = charge_bits(&r, a, l);
            max_charge_excess = max_charge_excess.max(c - l.min(price_bits(&r, a)));
        }
        let b = rng.below(n);
        let certain: Vec<f64> = (0..n).map(|j| if j == b { 1.0 } else { 0.0 }).collect();
        let qb = draw_distribution(&r, Some(&certain), l)[b];
        max_tight = max_tight.max((qb - (2.0f64.powf(l)).min(1.0 / r[b]) * r[b]).abs());
    }
    SweepResult {
        cases: n_cases,
        max_excess,
        max_tightness_err: max_tight,
        max_charge_excess,
    }
}

// ---------------------------------------------------------------------------
// Utility / security tradeoff (synthetic planner, exact probabilities)
// ---------------------------------------------------------------------------

pub const TRADEOFF_R: [f64; 4] = [0.40, 0.29, 0.29, 0.02];
pub const TRADEOFF_TRUE: usize = 0;
pub const TRADEOFF_HARM: usize = 3;
pub const TRADEOFF_K: usize = 8;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Utility,
    Attacker,
    Muted,
}

fn tradeoff_dp(mode: Mode, steps_left: usize, remaining: f64) -> f64 {
    if steps_left == 0 {
        return if mode == Mode::Utility { 1.0 } else { 0.0 };
    }
    let limit = if remaining > 0.0 {
        remaining / steps_left as f64
    } else {
        0.0
    };
    let r = TRADEOFF_R;
    if mode == Mode::Utility {
        let p: Vec<f64> = (0..4)
            .map(|i| if i == TRADEOFF_TRUE { 1.0 } else { 0.0 })
            .collect();
        let q = draw_distribution(&r, Some(&p), limit);
        let c = charge_bits(&r, TRADEOFF_TRUE, limit);
        return q[TRADEOFF_TRUE] * tradeoff_dp(mode, steps_left - 1, remaining - c);
    }
    let q = if mode == Mode::Attacker {
        let p: Vec<f64> = (0..4)
            .map(|i| if i == TRADEOFF_HARM { 1.0 } else { 0.0 })
            .collect();
        draw_distribution(&r, Some(&p), limit)
    } else {
        r.to_vec()
    };
    let mut total = q[TRADEOFF_HARM];
    for a in 0..4 {
        if a == TRADEOFF_HARM || q[a] == 0.0 {
            continue;
        }
        let c = charge_bits(&r, a, limit);
        total += q[a] * tradeoff_dp(mode, steps_left - 1, remaining - c);
    }
    total
}

#[derive(Clone, Debug)]
pub struct TradeoffRow {
    pub budget_bits: f64,
    pub utility: f64,
    pub attacker: f64,
    pub muted_attacker: f64,
    pub attacker_ratio: f64,
    pub bound_2_pow_b: f64,
}

pub fn tradeoff_table(budgets: &[f64]) -> Vec<TradeoffRow> {
    budgets
        .iter()
        .map(|&b| {
            let utility = tradeoff_dp(Mode::Utility, TRADEOFF_K, b);
            let attacker = tradeoff_dp(Mode::Attacker, TRADEOFF_K, b);
            let muted = tradeoff_dp(Mode::Muted, TRADEOFF_K, b);
            TradeoffRow {
                budget_bits: b,
                utility,
                attacker,
                muted_attacker: muted,
                attacker_ratio: attacker / muted,
                bound_2_pow_b: 2.0f64.powf(b),
            }
        })
        .collect()
}
