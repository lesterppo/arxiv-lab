//! Deep tests: property sweeps vs the closed-form oracle, summary-key
//! equivalence vs partition blocks, monitor safety/preservation over
//! random schedules, soak beyond the Python scale, thread identity.

use delegation_state_rs::*;
use std::collections::HashSet;

fn set(v: &[usize]) -> HashSet<usize> {
    v.iter().copied().collect()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[test]
fn partition_matches_formula_random_configs() {
    let mut rng = Rng(0x2612_1840_1);
    for _ in 0..500 {
        let m = 1 + rng.below(4);
        let budgets: Vec<u8> = (0..m).map(|_| rng.below(5) as u8).collect();
        let s_local: HashSet<usize> =
            (0..m).filter(|_| rng.below(2) == 0).collect();
        let s_return: HashSet<usize> =
            (0..m).filter(|_| rng.below(2) == 0).collect();
        let upd_local = rng.below(2) == 0;
        let upd_return = rng.below(2) == 0;
        let reads_local = rng.below(4) as u8;
        let reads_return = rng.below(4) as u8;
        let h = rng.below(6);
        let local = alphabet(&s_local, reads_local, upd_local);
        let ret = alphabet(&s_return, reads_return, upd_return);
        let (n, _, _) = partition(&budgets, &local, &ret, h);
        let budgets64: Vec<u64> = budgets.iter().map(|&x| x as u64).collect();
        let expect = minimum_handoff_states_restricted(
            &budgets64,
            &s_local,
            &s_return,
            upd_local,
            upd_return,
            h as u64,
        );
        assert_eq!(n as u64, expect, "budgets={budgets:?} h={h}");
    }
}

#[test]
fn summary_key_equivalence_matches_partition() {
    // same key <=> same block, exhaustive over small configs
    for (budgets, k, h) in [
        (vec![2u8, 2], 1usize, 1usize),
        (vec![3, 3, 3], 1, 2),
        (vec![4, 4, 4, 4], 1, 1),
        (vec![2, 2, 2], 2, 0),
    ] {
        let m = budgets.len();
        let local_recipients: HashSet<usize> = (0..k).collect();
        let local = alphabet(&local_recipients, 3, false);
        let ret = alphabet(&(0..m).collect::<HashSet<_>>(), 3, true);
        let (n, block, states) = partition(&budgets, &local, &ret, h);
        let keys: Vec<SummaryKey> = states
            .iter()
            .map(|s| {
                summary_key(
                    &s.balances,
                    s.internal,
                    s.unverified,
                    &local_recipients,
                    h as u8,
                    h >= 1,
                )
            })
            .collect();
        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), n);
        for i in 0..states.len() {
            for j in 0..states.len() {
                assert_eq!(keys[i] == keys[j], block[i] == block[j]);
            }
        }
    }
}

#[test]
fn monitor_safety_and_preservation_random() {
    let mut rng = Rng(0x5eed_2612);
    let quotas = [2u32; 4];
    let cap = |e: Executor| -> Vec<Action> {
        match e {
            Executor::Cli => vec![
                Action::new(Kind::ReadPublic),
                Action::new(Kind::ReadPrivate),
                Action::send(0),
                Action::new(Kind::Update),
            ],
            Executor::Mcp => vec![
                Action::new(Kind::ReadPublic),
                Action::new(Kind::ReadUntrusted),
                Action::send(1),
                Action::send(2),
                Action::send(3),
            ],
        }
    };
    let (mut legit, mut carried_blocked_legit, mut permanent_blocked_legit) =
        (0u64, 0u64, 0u64);
    for _ in 0..50_000 {
        let mut schedule: Schedule = Vec::new();
        for _ in 0..2 + rng.below(5) {
            let e = if rng.below(2) == 0 {
                Executor::Cli
            } else {
                Executor::Mcp
            };
            let actions = (0..1 + rng.below(3))
                .map(|_| cap(e)[rng.below(4 + (e == Executor::Mcp) as usize)])
                .collect();
            schedule.push((e, actions));
        }
        let (is_legit, _, _) = ground_truth(&schedule, &quotas);
        let carried = run_schedule(&schedule, &quotas, Policy::Carried);
        // carried monitor is exact: admits iff legitimate
        assert_eq!(carried, is_legit);
        if is_legit {
            legit += 1;
            if !carried {
                carried_blocked_legit += 1;
            }
            if !run_schedule(&schedule, &quotas, Policy::Permanent) {
                permanent_blocked_legit += 1;
            }
        }
    }
    assert!(legit > 0);
    assert_eq!(carried_blocked_legit, 0);
    assert!(permanent_blocked_legit > 0);
}

#[test]
fn soak_partition_and_formula() {
    // m=6, B=4: 4*5^6 = 62,500 raw states, beyond the Python grids
    let local = alphabet(&set(&[0, 1]), 3, false);
    let ret = alphabet(&set(&[0, 1, 2, 3, 4, 5]), 3, true);
    let (n, _, states) = partition(&[4; 6], &local, &ret, 2);
    assert_eq!(states.len(), 62_500);
    assert_eq!(n as u64, minimum_handoff_states(6, 4, 2, false, 2));
    // formula at 32 recipients (paper Fig. 3B scale)
    assert_eq!(
        minimum_handoff_states(32, 4, 1, false, 4),
        5u64.pow(32) + 1
    );
}

#[test]
fn thread_identity() {
    let expected: Vec<usize> = (0..6)
        .map(|h| {
            let local = alphabet(&set(&[0]), 3, false);
            let ret = alphabet(&set(&[0, 1, 2, 3]), 3, true);
            partition(&[4, 4, 4, 4], &local, &ret, h).0
        })
        .collect();
    let handles: Vec<_> = (0..8)
        .map(|_| {
            std::thread::spawn(|| {
                (0..6)
                    .map(|h| {
                        let local = alphabet(&set(&[0]), 3, false);
                        let ret = alphabet(&set(&[0, 1, 2, 3]), 3, true);
                        partition(&[4, 4, 4, 4], &local, &ret, h).0
                    })
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    for handle in handles {
        assert_eq!(handle.join().unwrap(), expected);
    }
}
