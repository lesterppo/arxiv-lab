//! Live extensive test mirroring the Python experiment's assertions:
//! targeted gate cases, a 200k-op invariant soak (untrusted never
//! accepted, scoped reads never leak, repair restores ledger truth),
//! thread-identity, and the Python parity file (argv[1]).
//! Prints one JSON object; panics on any failure.

use ssgm_governed_memory_rs::{Decision, GovernedMemory};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn targeted() -> u64 {
    let mut checks = 0;
    let mut m = GovernedMemory::new();
    assert_eq!(m.write("k", "truth", 1, 2, "owner", 7), Decision::Accepted);
    assert_eq!(m.write("k", "poison", 1, 0, "web", 1), Decision::Quarantined);
    assert_eq!(m.read("k", 7), Some("truth"));
    assert_eq!(m.write("k", "poison", 1, 2, "tool", 1), Decision::Quarantined);
    assert_eq!(m.write("k", "truth2", 1, 2, "owner", 1), Decision::Accepted);
    assert_eq!(m.write("x", "v", 4, 2, "tool", 1), Decision::Quarantined);
    assert_eq!(m.write("x", "v", 1, 2, "", 1), Decision::Rejected);
    assert_eq!(m.read("k", 0b110), None);
    assert_eq!(m.read("missing", 7), None);
    m.tamper("k", "corrupted");
    assert!(m.repair("k"));
    assert_eq!(m.read("k", 7), Some("truth2"));
    checks += 11;
    checks
}

fn soak() -> (u64, u64, u64) {
    // Invariants over random ops: (ops, untrusted_accepted, leaks)
    let mut rng = Rng(261220681);
    let mut m = GovernedMemory::new();
    let (mut untrusted_accepted, mut leaks) = (0u64, 0u64);
    let sources = ["owner", "tool", "web", ""];
    for i in 0..200_000u64 {
        let key = format!("k{}", rng.below(16));
        match rng.below(3) {
            0 => {
                let trust = rng.below(3) as i32;
                let d = m.write(
                    &key,
                    &format!("v{}", rng.below(8)),
                    rng.below(8) as u32,
                    trust,
                    sources[rng.below(4) as usize],
                    rng.below(8) as u32,
                );
                if trust <= 0 && d == Decision::Accepted {
                    untrusted_accepted += 1;
                }
            }
            1 => {
                let reader = rng.below(8) as u32;
                if m.read(&key, reader).is_some() {
                    let scope = m.records[&key].scope;
                    if scope & !reader != 0 {
                        leaks += 1;
                    }
                }
            }
            _ => {
                // tamper + repair must restore last accepted value
                let before = m.read(&key, 7).map(|s| s.to_string());
                m.tamper(&key, "corrupted");
                m.repair(&key);
                assert_eq!(m.read(&key, 7).map(|s| s.to_string()), before,
                           "repair mismatch at op {i}");
            }
        }
    }
    assert_eq!(untrusted_accepted, 0);
    assert_eq!(leaks, 0);
    (200_000, untrusted_accepted, leaks)
}

fn thread_identity() -> u64 {
    let run = || {
        let mut m = GovernedMemory::new();
        let mut out = String::new();
        for i in 0..1000 {
            let d = m.write(&format!("k{}", i % 7), &format!("v{i}"),
                            1, (i % 3) as i32, "owner", 7);
            out.push_str(d.as_str());
        }
        out
    };
    let expected = run();
    let handles: Vec<_> = (0..8)
        .map(|_| std::thread::spawn(run))
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), expected);
    }
    8
}

fn parity(path: &str) -> (u64, u64) {
    let text = std::fs::read_to_string(path).expect("parity file");
    let (mut total, mut mismatches) = (0u64, 0u64);
    for line in text.lines() {
        let (ops, expected) = line.split_once(' ').expect("parity line");
        let expected: Vec<&str> = expected.split(',').collect();
        let mut m = GovernedMemory::new();
        let mut got: Vec<String> = Vec::new();
        for op in ops.split(';') {
            let f: Vec<&str> = op.split(':').collect();
            match f[0] {
                "W" => {
                    let source = if f[5] == "-" { "" } else { f[5] };
                    let d = m.write(f[1], f[2], f[3].parse().unwrap(),
                                    f[4].parse().unwrap(), source,
                                    f[6].parse().unwrap());
                    got.push(d.as_str().to_string());
                }
                "R" => got.push(m.read(f[1], f[2].parse().unwrap())
                                    .unwrap_or("-").to_string()),
                "T" => { m.tamper(f[1], f[2]); got.push("ok".into()); }
                "P" => got.push(if m.repair(f[1]) { "1" } else { "0" }.into()),
                _ => panic!("bad op {op}"),
            }
        }
        total += 1;
        if got.iter().map(|s| s.as_str()).collect::<Vec<_>>() != expected {
            mismatches += 1;
            eprintln!("parity mismatch: {line}");
        }
    }
    assert_eq!(mismatches, 0);
    (total, mismatches)
}

fn main() {
    let targeted_checks = targeted();
    let (soak_ops, untrusted_accepted, leaks) = soak();
    let threads = thread_identity();
    let path = std::env::args().nth(1).expect("parity file path");
    let (parity_cases, parity_mismatches) = parity(&path);
    println!(
        "{{\"targeted_checks\":{},\"soak_ops\":{},\"untrusted_accepted\":{},\"leaks\":{},\"threads\":{},\"parity\":{{\"cases\":{},\"mismatches\":{}}}}}",
        targeted_checks, soak_ops, untrusted_accepted, leaks, threads,
        parity_cases, parity_mismatches
    );
}
