//! Zero-dependency Rust port of the CORVA deterministic core (arXiv:2612.42961).
//! Mirrors src/arxiv_lab/agent/corva.py for Eq. (5), (10), (11), (12), and Fig. 2.

use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetVector {
    pub calls: i64,
    pub tokens: i64,
}

impl BudgetVector {
    pub const fn new(calls: i64, tokens: i64) -> Self {
        Self { calls, tokens }
    }
    pub fn leq(self, other: Self) -> bool {
        self.calls <= other.calls && self.tokens <= other.tokens
    }
    pub fn non_negative(self) -> bool {
        self.calls >= 0 && self.tokens >= 0
    }
    pub fn sub(self, other: Self) -> Self {
        Self { calls: self.calls - other.calls, tokens: self.tokens - other.tokens }
    }
    pub fn add(self, other: Self) -> Self {
        Self { calls: self.calls + other.calls, tokens: self.tokens + other.tokens }
    }
    pub fn cmin(a: Self, b: Self) -> Self {
        Self { calls: a.calls.min(b.calls), tokens: a.tokens.min(b.tokens) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BBox {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub original_frame: bool,
}

impl BBox {
    pub fn in_bounds(self, img_w: f64, img_h: f64) -> bool {
        self.w > 0.0
            && self.h > 0.0
            && self.x >= 0.0
            && self.y >= 0.0
            && (self.x + self.w) <= img_w + 1e-9
            && (self.y + self.h) <= img_h + 1e-9
    }
    pub fn relabel_only(self) -> Self {
        Self { original_frame: true, ..self }
    }
    pub fn inverse_scale(self, sx: f64, sy: f64) -> Self {
        Self {
            x: self.x / sx,
            y: self.y / sy,
            w: self.w / sx,
            h: self.h / sy,
            original_frame: true,
        }
    }
}

pub fn box_l_inf_residual(a: BBox, b: BBox) -> f64 {
    (a.x - b.x)
        .abs()
        .max((a.y - b.y).abs())
        .max((a.w - b.w).abs())
        .max((a.h - b.h).abs())
}

pub fn box_iou(a: BBox, b: BBox) -> f64 {
    let ix1 = a.x.max(b.x);
    let iy1 = a.y.max(b.y);
    let ix2 = (a.x + a.w).min(b.x + b.w);
    let iy2 = (a.y + a.h).min(b.y + b.h);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let union = a.w.max(0.0) * a.h.max(0.0) + b.w.max(0.0) * b.h.max(0.0) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

#[derive(Clone, Debug)]
pub struct Candidate<'a> {
    pub id: &'a str,
    pub target_group: &'a str,
    pub functional_sig: &'a str,
    pub gap_is_delivery: bool,
    pub stage_allowance: BudgetVector,
    pub checker_reserve: BudgetVector,
    pub missing_input: bool,
    pub permission_violation: bool,
    pub unregistered_predicate: bool,
    pub contract_violation: bool,
    pub is_correction: bool,
    pub attested_from: bool,
}

#[derive(Clone, Debug)]
pub struct HistoryRecord<'a> {
    pub target_group: &'a str,
    pub functional_sig: &'a str,
    pub resolved_delivery: i64,
    pub delta_quality: Option<f64>,
    pub failed: i64,
    pub calls_used: i64,
    pub tokens_used: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionKind {
    Stop = 0,
    Keep = 1,
    Reroll = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteKind {
    None = 0,
    Empirical = 1,
    Probe = 2,
    Retry = 3,
    Correction = 4,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetDecision {
    pub decision: DecisionKind,
    pub selected_id: Option<String>,
    pub route: RouteKind,
}

fn ceil_div_mean(sum: i64, n: usize) -> i64 {
    let nu = n as i64;
    if sum >= 0 {
        (sum + nu - 1) / nu
    } else {
        sum / nu
    }
}

pub fn validate_array(candidates: &[Candidate<'_>]) -> bool {
    let mut ids = BTreeSet::new();
    let mut groups = BTreeSet::new();
    let mut sigs = BTreeSet::new();
    for c in candidates {
        if !ids.insert(c.id) || !groups.insert(c.target_group) || !sigs.insert(c.functional_sig) {
            return false;
        }
        if c.stage_allowance.calls <= 0 || c.stage_allowance.tokens <= 0 {
            return false;
        }
        if !c.checker_reserve.non_negative() || !c.checker_reserve.leq(c.stage_allowance) {
            return false;
        }
        if c.missing_input || c.permission_violation || c.unregistered_predicate || c.contract_violation {
            return false;
        }
    }
    true
}

pub fn select_budget(
    candidates: &[Candidate<'_>],
    balance: BudgetVector,
    history: &[HistoryRecord<'_>],
    cold_probes_used: &BTreeSet<(&str, &str)>,
    recovery_tickets_used: &BTreeSet<(&str, &str)>,
    last_key: Option<(&str, &str)>,
    has_unresolved_delivery: bool,
    last_failed_tool_only: bool,
) -> BudgetDecision {
    if !validate_array(candidates) {
        return BudgetDecision { decision: DecisionKind::Stop, selected_id: None, route: RouteKind::None };
    }

    let mut eligible: Vec<((i64, f64, i64, i64, f64, &str), &Candidate<'_>, RouteKind)> = Vec::new();
    for c in candidates {
        let key = (c.target_group, c.functional_sig);
        let cap = BudgetVector::cmin(c.stage_allowance, balance);
        if !c.checker_reserve.leq(cap) {
            continue;
        }

        let mut n = 0usize;
        let mut sum_d = 0i64;
        let mut sum_q = 0.0f64;
        let mut sum_f = 0i64;
        let mut sum_c = 0i64;
        let mut sum_t = 0i64;
        for h in history {
            if h.target_group == key.0 && h.functional_sig == key.1 {
                n += 1;
                sum_d += h.resolved_delivery;
                sum_q += h.delta_quality.unwrap_or(0.0);
                sum_f += h.failed;
                sum_c += h.calls_used;
                sum_t += h.tokens_used;
            }
        }

        let (delta_d, delta_q, fail_rate, est_cost) = if n == 0 {
            (0.0, 0.0, 0.0, c.stage_allowance)
        } else {
            let nf = n as f64;
            (
                sum_d as f64 / nf,
                sum_q / nf,
                sum_f as f64 / nf,
                BudgetVector::new(ceil_div_mean(sum_c, n), ceil_div_mean(sum_t, n)),
            )
        };

        if !est_cost.leq(balance) {
            continue;
        }

        let target_util = if c.gap_is_delivery { delta_d } else { delta_q };
        let mut rank_util = target_util;
        let route = if n > 0 && fail_rate < 1.0 && target_util > 0.0 {
            RouteKind::Empirical
        } else if !cold_probes_used.contains(&key) {
            rank_util = 0.0;
            RouteKind::Probe
        } else if has_unresolved_delivery && !recovery_tickets_used.contains(&key) {
            if last_failed_tool_only && !c.contract_violation && !c.permission_violation && !c.is_correction {
                RouteKind::Retry
            } else if c.is_correction && c.attested_from && !c.permission_violation {
                rank_util = 0.0;
                RouteKind::Correction
            } else {
                continue;
            }
        } else {
            continue;
        };

        let tau_a = if c.gap_is_delivery { 0i64 } else { 1i64 };
        let scarcity = 1.0 / (n as f64 + 1.0);
        eligible.push(((tau_a, -rank_util, est_cost.calls, est_cost.tokens, scarcity, c.id), c, route));
    }

    if eligible.is_empty() {
        return BudgetDecision { decision: DecisionKind::Stop, selected_id: None, route: RouteKind::None };
    }
    eligible.sort_by(|a, b| {
        a.0 .0.cmp(&b.0 .0)
            .then_with(|| a.0 .1.total_cmp(&b.0 .1))
            .then_with(|| a.0 .2.cmp(&b.0 .2))
            .then_with(|| a.0 .3.cmp(&b.0 .3))
            .then_with(|| a.0 .4.total_cmp(&b.0 .4))
            .then_with(|| a.0 .5.cmp(b.0 .5))
    });
    let best = &eligible[0];
    let best_key = (best.1.target_group, best.1.functional_sig);
    let decision = if last_key == Some(best_key) { DecisionKind::Keep } else { DecisionKind::Reroll };
    BudgetDecision {
        decision,
        selected_id: Some(best.1.id.to_string()),
        route: best.2,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SettlementResult {
    pub duplicate_skipped: bool,
    pub b_after: BudgetVector,
    pub c_bud: BudgetVector,
    pub l_t: i64,
    pub o_t: i64,
    pub accepted_now: bool,
    pub promoted_now: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn settle_round(
    balance: BudgetVector,
    ctrl_cost: BudgetVector,
    exec_cost: BudgetVector,
    artifact_id: String,
    produced_this_round: bool,
    path_ok: bool,
    submit_ok: bool,
    terminal_success: bool,
    output_contract_ok: bool,
    profile_id: String,
    accepted_ids: &mut BTreeSet<String>,
    promoted_ids: &mut BTreeSet<String>,
    seen_attempt_ids: &mut BTreeSet<String>,
    attempt_id: String,
) -> SettlementResult {
    let duplicate = seen_attempt_ids.contains(&attempt_id);
    let b_after = if duplicate {
        balance
    } else {
        seen_attempt_ids.insert(attempt_id);
        balance.sub(ctrl_cost).sub(exec_cost)
    };
    let l_t = produced_this_round && path_ok && submit_ok;
    let o_t = terminal_success && output_contract_ok;
    let mut accepted_now = false;
    let mut promoted_now = false;
    if !duplicate && l_t {
        accepted_ids.insert(artifact_id);
        accepted_now = true;
        if o_t {
            promoted_ids.insert(profile_id);
            promoted_now = true;
        }
    }
    SettlementResult {
        duplicate_skipped: duplicate,
        b_after,
        c_bud: BudgetVector::new(0, 0),
        l_t: i64::from(l_t),
        o_t: i64::from(o_t),
        accepted_now,
        promoted_now,
    }
}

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
    pub fn next_range(&mut self, upper: u64) -> i64 {
        (self.next_u64() % upper) as i64
    }
    pub fn next_bool(&mut self, num: u64, den: u64) -> bool {
        (self.next_u64() % den) < num
    }
}

pub fn fnv1a_64_update(mut h: u64, data: &[u8]) -> u64 {
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01B3);
    }
    h
}

pub fn parity_digest(seed: u64, n_cases: usize) -> String {
    let mut rng = SplitMix64::new(seed);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;

    for i in 0..n_cases {
        let b_calls = 5 + rng.next_range(60);
        let b_tok = 1500 + rng.next_range(40_000);
        let balance = BudgetVector::new(b_calls, b_tok);

        let r_calls = 2 + rng.next_range(10);
        let r_tok = 500 + rng.next_range(3_000);
        let s_calls = r_calls + 5 + rng.next_range(50);
        let s_tok = r_tok + 1000 + rng.next_range(18_000);

        let cands = [
            Candidate {
                id: "c_deliv",
                target_group: "g_deliv",
                functional_sig: "sig_d",
                gap_is_delivery: true,
                stage_allowance: BudgetVector::new(s_calls, s_tok),
                checker_reserve: BudgetVector::new(r_calls, r_tok),
                missing_input: false,
                permission_violation: false,
                unregistered_predicate: false,
                contract_violation: false,
                is_correction: false,
                attested_from: false,
            },
            Candidate {
                id: "c_qual",
                target_group: "g_qual",
                functional_sig: "sig_q",
                gap_is_delivery: false,
                stage_allowance: BudgetVector::new(s_calls, s_tok),
                checker_reserve: BudgetVector::new(r_calls, r_tok),
                missing_input: false,
                permission_violation: false,
                unregistered_predicate: false,
                contract_violation: false,
                is_correction: false,
                attested_from: false,
            },
        ];

        let mut hist = Vec::new();
        let n_h = rng.next_range(4) as usize;
        for _ in 0..n_h {
            let is_d = rng.next_bool(1, 2);
            hist.push(HistoryRecord {
                target_group: if is_d { "g_deliv" } else { "g_qual" },
                functional_sig: if is_d { "sig_d" } else { "sig_q" },
                resolved_delivery: i64::from(rng.next_bool(3, 4)),
                delta_quality: Some(rng.next_range(6) as f64 / 2.0),
                failed: i64::from(rng.next_bool(1, 4)),
                calls_used: 1 + rng.next_range(20),
                tokens_used: 200 + rng.next_range(12_000),
            });
        }

        let mut cold = BTreeSet::new();
        if rng.next_bool(1, 2) { cold.insert(("g_deliv", "sig_d")); }
        if rng.next_bool(1, 2) { cold.insert(("g_qual", "sig_q")); }
        let mut tickets = BTreeSet::new();
        if rng.next_bool(1, 3) { tickets.insert(("g_deliv", "sig_d")); }
        let last_key = if rng.next_bool(1, 3) { Some(("g_deliv", "sig_d")) } else { None };
        let unres = rng.next_bool(1, 2);
        let tool_fail = rng.next_bool(1, 2);

        let dec = select_budget(&cands, balance, &hist, &cold, &tickets, last_key, unres, tool_fail);

        let w_t = rng.next_bool(4, 5);
        let path_ok = rng.next_bool(4, 5);
        let submit_ok = rng.next_bool(4, 5);
        let term_ok = rng.next_bool(3, 4);
        let out_ok = rng.next_bool(3, 4);
        let ctrl_calls = rng.next_range(3);
        let ctrl_tok = rng.next_range(1200);
        let exec_calls = rng.next_range(12);
        let exec_tok = rng.next_range(5000);

        let mut acc = BTreeSet::new();
        let mut prom = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let res = settle_round(
            balance,
            BudgetVector::new(ctrl_calls, ctrl_tok),
            BudgetVector::new(exec_calls, exec_tok),
            format!("a_{i}"),
            w_t,
            path_ok,
            submit_ok,
            term_ok,
            out_ok,
            format!("p_{i}"),
            &mut acc,
            &mut prom,
            &mut seen,
            format!("att_{i}"),
        );

        let sel_code = match dec.selected_id.as_deref() {
            None => 0,
            Some("c_deliv") => 1,
            Some(_) => 2,
        };
        let line = format!(
            "{}:{}:{}:{}:{}:{}:{}:{}:{}:{}\n",
            i,
            dec.decision as i32,
            dec.route as i32,
            sel_code,
            res.l_t,
            res.o_t,
            i32::from(res.accepted_now),
            i32::from(res.promoted_now),
            res.b_after.calls,
            res.b_after.tokens
        );
        h = fnv1a_64_update(h, line.as_bytes());
    }
    format!("{h:016x}")
}
