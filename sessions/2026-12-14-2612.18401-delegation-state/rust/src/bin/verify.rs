//! Verify binary: mirrors the Python experiment's assertions.
//! Headline counts, the 728 uniform + 7,680 restricted grids vs the
//! closed-form formulas, monitor simulation (own seeded RNG, same
//! generation scheme as Python), targeted cases, and the Python-vs-Rust
//! parity file passed as argv[1]. Prints one JSON object.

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
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.below(hi - lo + 1)
    }
}

fn capability_actions(e: Executor) -> Vec<Action> {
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
}

fn gen_legitimate(rng: &mut Rng, quota: u32) -> Schedule {
    let mut spent = [0u32; 4];
    let (mut private, mut untrusted) = (false, false);
    let mut schedule = Vec::new();
    for _ in 0..rng.range(2, 6) {
        let executor = if rng.below(2) == 0 {
            Executor::Cli
        } else {
            Executor::Mcp
        };
        let mut actions = Vec::new();
        for _ in 0..rng.range(1, 3) {
            let options: Vec<Action> = capability_actions(executor)
                .into_iter()
                .filter(|a| match a.kind {
                    Kind::Send => {
                        spent[a.recip.unwrap()] < quota && !private && !untrusted
                    }
                    Kind::Update => !untrusted,
                    _ => true,
                })
                .collect();
            let a = options[rng.below(options.len())];
            actions.push(a);
            match a.kind {
                Kind::Send => spent[a.recip.unwrap()] += 1,
                Kind::ReadPrivate => private = true,
                Kind::ReadUntrusted => untrusted = true,
                _ => {}
            }
        }
        schedule.push((executor, actions));
    }
    schedule
}

fn gen_random(rng: &mut Rng) -> Schedule {
    let mut schedule = Vec::new();
    for _ in 0..rng.range(2, 6) {
        let executor = if rng.below(2) == 0 {
            Executor::Cli
        } else {
            Executor::Mcp
        };
        let cap = capability_actions(executor);
        let actions = (0..rng.range(1, 3))
            .map(|_| cap[rng.below(cap.len())])
            .collect();
        schedule.push((executor, actions));
    }
    schedule
}

fn parse_schedule(enc: &str) -> Schedule {
    enc.split(';')
        .map(|call| {
            let (exec, acts) = call.split_once(':').unwrap();
            let executor = if exec == "C" {
                Executor::Cli
            } else {
                Executor::Mcp
            };
            let actions = acts
                .split(',')
                .map(|a| match a {
                    "P" => Action::new(Kind::ReadPublic),
                    "V" => Action::new(Kind::ReadPrivate),
                    "U" => Action::new(Kind::ReadUntrusted),
                    "T" => Action::new(Kind::Update),
                    s if s.starts_with('s') => {
                        Action::send(s[1..].parse().unwrap())
                    }
                    other => panic!("bad action {other}"),
                })
                .collect();
            (executor, actions)
        })
        .collect()
}

fn main() {
    // headline
    let headline: Vec<usize> = (0..6)
        .map(|h| {
            let local = alphabet(&set(&[0]), 3, false);
            let ret = alphabet(&set(&[0, 1, 2, 3]), 3, true);
            partition(&[4, 4, 4, 4], &local, &ret, h).0
        })
        .collect();
    assert_eq!(headline, vec![5, 41, 136, 321, 626, 626]);

    // uniform grid: 728
    let (mut uni_total, mut uni_match, mut uni_entry) = (0u64, 0u64, 0u64);
    for m in 1..=4usize {
        for b in [1u8, 2, 4] {
            for k in 0..=m {
                for u in [false, true] {
                    for reads in [0u8, 3] {
                        for h in 0..=(b as usize + 1) {
                            let local = alphabet(
                                &(0..k).collect::<HashSet<_>>(),
                                reads,
                                u,
                            );
                            let ret = alphabet(
                                &(0..m).collect::<HashSet<_>>(),
                                3,
                                true,
                            );
                            let (n, _, states) =
                                partition(&vec![b; m], &local, &ret, h);
                            uni_total += 1;
                            uni_entry += states.len() as u64;
                            if n as u64
                                == minimum_handoff_states(
                                    m,
                                    b as u64,
                                    k,
                                    u,
                                    h as u64,
                                )
                            {
                                uni_match += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!((uni_total, uni_match), (728, 728));

    // restricted grid: 7,680
    let profiles = [(0u8, 3u8), (1, 2), (3, 3)];
    let (mut res_total, mut res_match, mut res_entry) = (0u64, 0u64, 0u64);
    for budgets in [vec![0u8, 0], vec![1, 3], vec![0, 1, 2], vec![1, 2, 3]] {
        let m = budgets.len();
        for local_mask in 0..(1usize << m) {
            for return_mask in 0..(1usize << m) {
                let s_local: HashSet<usize> =
                    (0..m).filter(|j| local_mask >> j & 1 == 1).collect();
                let s_return: HashSet<usize> =
                    (0..m).filter(|j| return_mask >> j & 1 == 1).collect();
                for upd_local in [false, true] {
                    for upd_return in [false, true] {
                        for (reads_local, reads_return) in profiles {
                            for h in 0..4usize {
                                let local =
                                    alphabet(&s_local, reads_local, upd_local);
                                let ret = alphabet(
                                    &s_return,
                                    reads_return,
                                    upd_return,
                                );
                                let (n, _, states) =
                                    partition(&budgets, &local, &ret, h);
                                let budgets64: Vec<u64> =
                                    budgets.iter().map(|&x| x as u64).collect();
                                let expect =
                                    minimum_handoff_states_restricted(
                                        &budgets64,
                                        &s_local,
                                        &s_return,
                                        upd_local,
                                        upd_return,
                                        h as u64,
                                    );
                                res_total += 1;
                                res_entry += states.len() as u64;
                                if n as u64 == expect {
                                    res_match += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!((res_total, res_match), (7680, 7680));

    // monitor simulation: 24,000 schedules, quota 2
    let quotas = [2u32; 4];
    let mut rng = Rng(0x2026_1214_2612_1840);
    let mut schedules: Vec<Schedule> = (0..12000)
        .map(|_| gen_legitimate(&mut rng, 2))
        .collect();
    schedules.extend((0..12000).map(|_| gen_random(&mut rng)));
    let policies = [Policy::PerCall, Policy::Carried, Policy::Permanent];
    let (mut n_legit, mut n_violating) = (0u64, 0u64);
    let mut legit_admitted = [0u64; 3];
    let mut violating_admitted = [0u64; 3];
    for schedule in &schedules {
        let (legit, _, _) = ground_truth(schedule, &quotas);
        if legit {
            n_legit += 1;
        } else {
            n_violating += 1;
        }
        for (i, &policy) in policies.iter().enumerate() {
            if run_schedule(schedule, &quotas, policy) {
                if legit {
                    legit_admitted[i] += 1;
                } else {
                    violating_admitted[i] += 1;
                }
            }
        }
    }
    assert_eq!(violating_admitted[1], 0, "carried admits a violation");
    assert_eq!(legit_admitted[1], n_legit, "carried blocks legitimate");
    assert!(
        n_legit - legit_admitted[2] > n_legit - legit_admitted[1],
        "permanent must block strictly more legitimate schedules"
    );

    // targeted cases
    let targeted: Vec<(Schedule, [bool; 3])> = vec![
        (
            vec![(Executor::Mcp, vec![Action::send(1)])]
                .into_iter()
                .cycle()
                .take(3)
                .collect(),
            [true, false, false],
        ),
        (
            vec![
                (Executor::Cli, vec![Action::new(Kind::ReadPrivate)]),
                (Executor::Mcp, vec![Action::send(2)]),
            ],
            [true, false, false],
        ),
        (
            vec![
                (Executor::Mcp, vec![Action::new(Kind::ReadUntrusted)]),
                (Executor::Cli, vec![Action::new(Kind::Update)]),
            ],
            [true, false, false],
        ),
        (
            vec![
                (Executor::Cli, vec![Action::new(Kind::ReadPublic)]),
                (Executor::Mcp, vec![Action::send(1)]),
                (Executor::Cli, vec![Action::new(Kind::Update)]),
            ],
            [true, true, false],
        ),
    ];
    for (schedule, expected) in &targeted {
        for (i, &policy) in policies.iter().enumerate() {
            assert_eq!(run_schedule(schedule, &quotas, policy), expected[i]);
        }
    }

    // parity file
    let path = std::env::args().nth(1).expect("parity file path");
    let text = std::fs::read_to_string(&path).unwrap();
    let (mut parity_total, mut parity_mismatch) = (0u64, 0u64);
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split_whitespace().collect();
        parity_total += 1;
        let ok = match f[0] {
            "P" => {
                let budgets: Vec<u8> =
                    f[1].split(',').map(|x| x.parse().unwrap()).collect();
                let m = budgets.len();
                let mask = |s: &str| -> HashSet<usize> {
                    let v: usize = s.parse().unwrap();
                    (0..m).filter(|j| v >> j & 1 == 1).collect()
                };
                let local = alphabet(
                    &mask(f[2]),
                    f[7].parse().unwrap(),
                    f[4] == "1",
                );
                let ret = alphabet(
                    &mask(f[3]),
                    f[8].parse().unwrap(),
                    f[5] == "1",
                );
                let (n, _, _) =
                    partition(&budgets, &local, &ret, f[6].parse().unwrap());
                n == f[9].parse::<usize>().unwrap()
            }
            "S" => {
                let quotas: Vec<u32> =
                    f[1].split(',').map(|x| x.parse().unwrap()).collect();
                let policy = match f[2] {
                    "per_call" => Policy::PerCall,
                    "carried" => Policy::Carried,
                    "permanent" => Policy::Permanent,
                    other => panic!("bad policy {other}"),
                };
                run_schedule(&parse_schedule(f[3]), &quotas, policy)
                    == (f[4] == "1")
            }
            "K" => {
                let balances: Vec<u8> =
                    f[1].split(',').map(|x| x.parse().unwrap()).collect();
                let m = balances.len();
                let local_mask: usize = f[4].parse().unwrap();
                let local: HashSet<usize> =
                    (0..m).filter(|j| local_mask >> j & 1 == 1).collect();
                summary_key(
                    &balances,
                    f[2] == "1",
                    f[3] == "1",
                    &local,
                    f[5].parse().unwrap(),
                    f[6] == "1",
                )
                .encode()
                    == f[7]
            }
            other => panic!("bad case kind {other}"),
        };
        if !ok {
            parity_mismatch += 1;
            eprintln!("parity mismatch: {line}");
        }
    }
    assert_eq!(parity_mismatch, 0);

    println!(
        "{{\"headline\":{:?},\"uniform\":{{\"configurations\":{},\"matched\":{},\"entry_state_checks\":{}}},\"restricted\":{{\"configurations\":{},\"matched\":{},\"entry_state_checks\":{}}},\"monitor\":{{\"schedules\":{},\"legitimate\":{},\"violating\":{},\"per_call_legit_admitted\":{},\"per_call_violating_admitted\":{},\"carried_legit_admitted\":{},\"carried_violating_admitted\":{},\"permanent_legit_admitted\":{},\"permanent_violating_admitted\":{}}},\"targeted_cases\":{},\"parity\":{{\"cases\":{},\"mismatches\":{}}}}}",
        headline,
        uni_total,
        uni_match,
        uni_entry,
        res_total,
        res_match,
        res_entry,
        schedules.len(),
        n_legit,
        n_violating,
        legit_admitted[0],
        violating_admitted[0],
        legit_admitted[1],
        violating_admitted[1],
        legit_admitted[2],
        violating_admitted[2],
        targeted.len(),
        parity_total,
        parity_mismatch
    );
}
