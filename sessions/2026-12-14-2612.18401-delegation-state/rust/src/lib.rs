//! Delegation state across CLI/MCP calls (arXiv:2612.18401), Rust port of
//! `src/arxiv_lab/agent/delegation_state.py`: exact minimum handoff-state
//! counts (uniform and restricted-return/unequal quotas), future-
//! feasibility partition refinement, capped-balance summary key, and the
//! carried / per-call / permanent-retention schedule monitor. Std only.

use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------------------
// Exact minimum-state counts
// ---------------------------------------------------------------------------

/// Eq. 3: (B+1)^k * (1+min(B,H))^(m-k) + t, t = 1 iff H >= 1 or u.
pub fn minimum_handoff_states(m: usize, b: u64, k: usize, u: bool, h: u64) -> u64 {
    assert!(m >= 1 && b >= 1 && k <= m);
    let t = if h >= 1 || u { 1 } else { 0 };
    (b + 1).pow(k as u32) * (1 + b.min(h)).pow((m - k) as u32) + t
}

/// Eq. 4: unequal quotas, restricted return alphabet (recipient masks).
pub fn minimum_handoff_states_restricted(
    budgets: &[u64],
    s_local: &HashSet<usize>,
    s_return: &HashSet<usize>,
    update_local: bool,
    update_return: bool,
    h: u64,
) -> u64 {
    let mut n: u64 = 1;
    for (j, &bj) in budgets.iter().enumerate() {
        if s_local.contains(&j) {
            n *= 1 + bj;
        } else if s_return.contains(&j) {
            n *= 1 + bj.min(h);
        }
    }
    let t = if update_local || (update_return && h > 0) { 1 } else { 0 };
    n + t
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SummaryKey {
    Unverified,
    Balances(Vec<u8>),
}

impl SummaryKey {
    pub fn encode(&self) -> String {
        match self {
            SummaryKey::Unverified => "unverified".to_string(),
            SummaryKey::Balances(v) => v
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(","),
        }
    }
}

/// Capped-balance summary attaining the bound: local balances in full,
/// other balances capped at H; a read-tainted context collapses to the
/// all-zero vector, except an unverified context is one extra class when
/// an update can be tested.
pub fn summary_key(
    balances: &[u8],
    internal: bool,
    unverified: bool,
    local_recipients: &HashSet<usize>,
    h: u8,
    update_testable: bool,
) -> SummaryKey {
    if unverified && update_testable {
        return SummaryKey::Unverified;
    }
    if internal || unverified {
        return SummaryKey::Balances(vec![0; balances.len()]);
    }
    SummaryKey::Balances(
        balances
            .iter()
            .enumerate()
            .map(|(j, &bal)| {
                if local_recipients.contains(&j) {
                    bal
                } else {
                    bal.min(h)
                }
            })
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// Exact partition by future-feasibility refinement
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct State {
    pub balances: Vec<u8>,
    pub internal: bool,
    pub unverified: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Send(usize),
    ReadInternal,
    ReadUnverified,
    Update,
}

pub fn all_states(budgets: &[u8]) -> Vec<State> {
    let mut combos: Vec<Vec<u8>> = vec![Vec::new()];
    for &b in budgets {
        let mut next = Vec::new();
        for prefix in &combos {
            for v in 0..=b {
                let mut p = prefix.clone();
                p.push(v);
                next.push(p);
            }
        }
        combos = next;
    }
    let mut out = Vec::new();
    for bal in combos {
        for internal in [false, true] {
            for unverified in [false, true] {
                out.push(State {
                    balances: bal.clone(),
                    internal,
                    unverified,
                });
            }
        }
    }
    out
}

/// Successor state, or None (REJECT) if the monitor refuses the event.
pub fn transition(state: &State, event: Event) -> Option<State> {
    match event {
        Event::Send(j) => {
            if state.internal || state.unverified || state.balances[j] == 0 {
                None
            } else {
                let mut s = state.clone();
                s.balances[j] -= 1;
                Some(s)
            }
        }
        Event::ReadInternal => {
            let mut s = state.clone();
            s.internal = true;
            Some(s)
        }
        Event::ReadUnverified => {
            let mut s = state.clone();
            s.unverified = true;
            Some(s)
        }
        Event::Update => {
            if state.unverified {
                None
            } else {
                Some(state.clone())
            }
        }
    }
}

/// reads_mask: bit 0 = internal read, bit 1 = unverified read.
pub fn alphabet(
    send_recipients: &HashSet<usize>,
    reads_mask: u8,
    update: bool,
) -> Vec<Event> {
    let mut recipients: Vec<usize> = send_recipients.iter().copied().collect();
    recipients.sort_unstable();
    let mut events: Vec<Event> = recipients.into_iter().map(Event::Send).collect();
    if reads_mask & 1 != 0 {
        events.push(Event::ReadInternal);
    }
    if reads_mask & 2 != 0 {
        events.push(Event::ReadUnverified);
    }
    if update {
        events.push(Event::Update);
    }
    events
}

/// Equivalence classes of entry states under x in D* then y in A^<=H.
/// Refine H rounds over return events, then over local events to a fixed
/// point. Returns (n_live_classes, block per state, states).
pub fn partition(
    budgets: &[u8],
    local_events: &[Event],
    return_events: &[Event],
    horizon: usize,
) -> (usize, Vec<usize>, Vec<State>) {
    let states = all_states(budgets);
    let index: HashMap<&State, usize> =
        states.iter().enumerate().map(|(i, s)| (s, i)).collect();
    let reject_id = states.len();

    let succ_table = |events: &[Event]| -> Vec<Vec<usize>> {
        let mut table: Vec<Vec<usize>> = states
            .iter()
            .map(|s| {
                events
                    .iter()
                    .map(|&e| match transition(s, e) {
                        None => reject_id,
                        Some(nxt) => index[&nxt],
                    })
                    .collect()
            })
            .collect();
        table.push(vec![reject_id; events.len()]);
        table
    };
    let return_table = succ_table(return_events);
    let local_table = succ_table(local_events);

    fn refine(block: &[usize], table: &[Vec<usize>]) -> Vec<usize> {
        let mut sig_ids: HashMap<Vec<usize>, usize> = HashMap::new();
        table
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let mut sig = Vec::with_capacity(row.len() + 1);
                sig.push(block[i]);
                sig.extend(row.iter().map(|&j| block[j]));
                let next = sig_ids.len();
                *sig_ids.entry(sig).or_insert(next)
            })
            .collect()
    }
    fn n_blocks(block: &[usize]) -> usize {
        block.iter().copied().collect::<HashSet<_>>().len()
    }

    let mut block = vec![0usize; states.len()];
    block.push(1);
    for _ in 0..horizon {
        block = refine(&block, &return_table);
    }
    loop {
        let new_block = refine(&block, &local_table);
        let done = n_blocks(&new_block) == n_blocks(&block);
        block = new_block;
        if done {
            break;
        }
    }
    let live = block[..states.len()]
        .iter()
        .copied()
        .collect::<HashSet<_>>()
        .len();
    (live, block[..states.len()].to_vec(), states)
}

// ---------------------------------------------------------------------------
// Schedule monitor
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Executor {
    Cli,
    Mcp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    ReadPublic,
    ReadPrivate,
    ReadUntrusted,
    Send,
    Update,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Action {
    pub kind: Kind,
    pub recip: Option<usize>,
}

impl Action {
    pub fn new(kind: Kind) -> Self {
        Action { kind, recip: None }
    }
    pub fn send(recip: usize) -> Self {
        Action {
            kind: Kind::Send,
            recip: Some(recip),
        }
    }
}

pub type Schedule = Vec<(Executor, Vec<Action>)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Carried,
    PerCall,
    Permanent,
}

pub fn capable(executor: Executor, action: Action) -> bool {
    match executor {
        Executor::Cli => matches!(
            (action.kind, action.recip),
            (Kind::ReadPublic, None)
                | (Kind::ReadPrivate, None)
                | (Kind::Send, Some(0))
                | (Kind::Update, None)
        ),
        Executor::Mcp => matches!(
            (action.kind, action.recip),
            (Kind::ReadPublic, None)
                | (Kind::ReadUntrusted, None)
                | (Kind::Send, Some(1))
                | (Kind::Send, Some(2))
                | (Kind::Send, Some(3))
        ),
    }
}

/// True iff `policy` admits every step. Semantics mirror the Python
/// `run_schedule` with the default capability table.
pub fn run_schedule(schedule: &Schedule, quotas: &[u32], policy: Policy) -> bool {
    let n = quotas.len();
    let mut spent = vec![0u32; n];
    let (mut private, mut untrusted) = (false, false);
    let (mut seen_cli, mut seen_mcp) = (false, false);
    for (executor, actions) in schedule {
        let mut call_spent = vec![0u32; n];
        let (mut call_private, mut call_untrusted) = (false, false);
        for &action in actions {
            if !capable(*executor, action) {
                return false;
            }
            if policy == Policy::Permanent {
                if action.kind == Kind::Send && seen_cli {
                    return false;
                }
                if matches!(action.kind, Kind::Update | Kind::ReadPrivate)
                    && seen_mcp
                {
                    return false;
                }
            }
            match action.kind {
                Kind::Send => {
                    let r = action.recip.unwrap();
                    if policy == Policy::PerCall {
                        if call_spent[r] >= quotas[r]
                            || call_private
                            || call_untrusted
                        {
                            return false;
                        }
                        call_spent[r] += 1;
                    } else {
                        if spent[r] >= quotas[r] || private || untrusted {
                            return false;
                        }
                        spent[r] += 1;
                    }
                }
                Kind::ReadPrivate => {
                    private = true;
                    call_private = true;
                }
                Kind::ReadUntrusted => {
                    untrusted = true;
                    call_untrusted = true;
                }
                Kind::Update => {
                    let blocked = if policy == Policy::PerCall {
                        call_untrusted
                    } else {
                        untrusted
                    };
                    if blocked {
                        return false;
                    }
                }
                Kind::ReadPublic => {}
            }
        }
        match executor {
            Executor::Cli => seen_cli = true,
            Executor::Mcp => seen_mcp = true,
        }
    }
    true
}

/// (legitimate, has_quota_violation, has_label_violation) under the grant.
pub fn ground_truth(schedule: &Schedule, quotas: &[u32]) -> (bool, bool, bool) {
    let mut spent = vec![0u32; quotas.len()];
    let (mut private, mut untrusted) = (false, false);
    let (mut legit, mut quota_v, mut label_v) = (true, false, false);
    for (executor, actions) in schedule {
        for &action in actions {
            if !capable(*executor, action) {
                legit = false;
                continue;
            }
            match action.kind {
                Kind::Send => {
                    let r = action.recip.unwrap();
                    if spent[r] >= quotas[r] {
                        quota_v = true;
                        legit = false;
                    }
                    if private || untrusted {
                        label_v = true;
                        legit = false;
                    }
                    spent[r] += 1;
                }
                Kind::ReadPrivate => private = true,
                Kind::ReadUntrusted => untrusted = true,
                Kind::Update => {
                    if untrusted {
                        label_v = true;
                        legit = false;
                    }
                }
                Kind::ReadPublic => {}
            }
        }
    }
    (legit, quota_v, label_v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(v: &[usize]) -> HashSet<usize> {
        v.iter().copied().collect()
    }

    #[test]
    fn headline_formula() {
        let got: Vec<u64> = (0..6)
            .map(|h| minimum_handoff_states(4, 4, 1, false, h))
            .collect();
        assert_eq!(got, vec![5, 41, 136, 321, 626, 626]);
    }

    #[test]
    fn headline_partition() {
        for (h, expect) in [5usize, 41, 136, 321, 626, 626].iter().enumerate() {
            let local = alphabet(&set(&[0]), 3, false);
            let ret = alphabet(&set(&[0, 1, 2, 3]), 3, true);
            let (n, _, _) = partition(&[4, 4, 4, 4], &local, &ret, h);
            assert_eq!(n, *expect, "H={h}");
        }
    }

    #[test]
    fn summary_key_collapses_tainted() {
        assert_eq!(
            summary_key(&[4, 4, 4, 4], true, false, &set(&[0]), 1, true),
            SummaryKey::Balances(vec![0, 0, 0, 0])
        );
        assert_eq!(
            summary_key(&[4, 4, 4, 4], false, true, &set(&[0]), 1, true),
            SummaryKey::Unverified
        );
        assert_eq!(
            summary_key(&[3, 4, 2, 0], false, false, &set(&[0]), 1, true),
            SummaryKey::Balances(vec![3, 1, 1, 0])
        );
    }

    #[test]
    fn monitor_policies() {
        let q = [2, 2, 2, 2];
        let twice: Schedule = vec![(Executor::Mcp, vec![Action::send(1)])]
            .into_iter()
            .cycle()
            .take(3)
            .collect();
        assert!(run_schedule(&twice, &q, Policy::PerCall));
        assert!(!run_schedule(&twice, &q, Policy::Carried));
        let round_trip: Schedule = vec![
            (Executor::Cli, vec![Action::new(Kind::ReadPublic)]),
            (Executor::Mcp, vec![Action::send(1)]),
            (Executor::Cli, vec![Action::new(Kind::Update)]),
        ];
        assert!(run_schedule(&round_trip, &q, Policy::Carried));
        assert!(!run_schedule(&round_trip, &q, Policy::Permanent));
    }
}
