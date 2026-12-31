//! Verify binary: parity digest vs Python, exhaustive n<=3, soak >=20k.
//! Writes results.json (deterministic, elapsed-free) in the cwd.
use certified_recovery::*;

const EXPECTED_PARITY_DIGEST: u64 = 0x70e2_115f_588c_e7dc;

fn parity(count: usize) -> (u64, usize) {
    let mut rng = Lcg(261247799);
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mismatches = 0usize;
    let feed = |byte: u64, digest: &mut u64| {
        *digest ^= byte & 0xff;
        *digest = digest.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for _ in 0..count {
        let n = 1 + (rng.next() % 8) as usize;
        let full = (1u64 << n) - 1;
        let nb = 1 + (rng.next() % 6) as usize;
        let belief: Vec<u64> = (0..nb).map(|_| rng.next() & full).collect();
        let plen = (rng.next() % 5) as usize;
        let mut plan: Vec<Action> = Vec::new();
        for _ in 0..plen {
            let (mut u, mut g) = (0u64, 0u64);
            for e in 0..n {
                match rng.next() % 3 {
                    1 => u |= 1 << e,
                    2 => g |= 1 << e,
                    _ => {}
                }
            }
            plan.push((u, g));
        }
        let (lo, hi) = belief_lh(&belief, n);
        let brute = plan_valid_bruteforce(&plan, &belief, n);
        let crit = plan_valid_criterion(&plan, lo, hi, n);
        if brute != crit {
            mismatches += 1;
        }
        feed(n as u64, &mut digest);
        feed(belief.len() as u64, &mut digest);
        for &w in &belief {
            feed(w, &mut digest);
        }
        feed(plan.len() as u64, &mut digest);
        for &(u, g) in &plan {
            feed(u, &mut digest);
            feed(g, &mut digest);
        }
        feed(brute as u64, &mut digest);
        feed(crit as u64, &mut digest);
        feed(lo, &mut digest);
        feed(hi, &mut digest);
    }
    (digest, mismatches)
}

fn exhaustive() -> (u64, usize) {
    // n=1..3: all nonempty B x all plans len<=3, direct simulation.
    let mut pairs: u64 = 0;
    let mut mismatches = 0usize;
    for n in 1..=3usize {
        let actions = all_actions(n);
        let mut plans: Vec<Vec<Action>> = vec![Vec::new()];
        let mut frontier: Vec<Vec<Action>> = vec![Vec::new()];
        for _ in 0..3 {
            let mut next = Vec::new();
            for p in &frontier {
                for &a in &actions {
                    let mut q = p.clone();
                    q.push(a);
                    next.push(q);
                }
            }
            plans.extend(next.iter().cloned());
            frontier = next;
        }
        let worlds = 1usize << n;
        for b in 1..(1usize << worlds) {
            let belief: Vec<u64> = (0..worlds)
                .filter(|w| (b >> w) & 1 == 1)
                .map(|w| w as u64)
                .collect();
            let (lo, hi) = belief_lh(&belief, n);
            for plan in &plans {
                pairs += 1;
                if plan_valid_bruteforce(plan, &belief, n)
                    != plan_valid_criterion(plan, lo, hi, n)
                {
                    mismatches += 1;
                }
            }
        }
    }
    (pairs, mismatches)
}

fn soak(count: usize) -> (usize, usize) {
    // Larger random sweep, different seed than parity.
    let mut rng = Lcg(0x2612_4779_9);
    let (mut mismatches, mut valid) = (0usize, 0usize);
    for _ in 0..count {
        let n = 5 + (rng.next() % 8) as usize; // 5..12
        let full = (1u64 << n) - 1;
        let nb = 1 + (rng.next() % 16) as usize;
        let belief: Vec<u64> = (0..nb).map(|_| rng.next() & full).collect();
        let plen = (rng.next() % 7) as usize;
        let mut plan: Vec<Action> = Vec::new();
        for _ in 0..plen {
            let (mut u, mut g) = (0u64, 0u64);
            for e in 0..n {
                match rng.next() % 3 {
                    1 => u |= 1 << e,
                    2 => g |= 1 << e,
                    _ => {}
                }
            }
            plan.push((u, g));
        }
        let (lo, hi) = belief_lh(&belief, n);
        let brute = plan_valid_bruteforce(&plan, &belief, n);
        if brute {
            valid += 1;
        }
        if brute != plan_valid_criterion(&plan, lo, hi, n) {
            mismatches += 1;
        }
    }
    (mismatches, valid)
}

fn main() {
    let (digest, parity_mismatches) = parity(2500);
    let (pairs, exhaustive_mismatches) = exhaustive();
    let (soak_mismatches, soak_valid) = soak(30000);
    let parity_match = digest == EXPECTED_PARITY_DIGEST;
    let json = format!(
        "{{\n  \"arxiv\": \"2612.47799\",\n  \"exhaustive_mismatches\": {},\n  \"exhaustive_pairs_n_le_3\": {},\n  \"parity_cases\": 2500,\n  \"parity_digest\": \"{:016x}\",\n  \"parity_digest_matches_python\": {},\n  \"parity_mismatches\": {},\n  \"soak_cases\": 30000,\n  \"soak_mismatches\": {},\n  \"soak_valid_plans\": {}\n}}\n",
        exhaustive_mismatches, pairs, digest, parity_match, parity_mismatches,
        soak_mismatches, soak_valid
    );
    std::fs::write("results.json", &json).expect("write results.json");
    print!("{}", json);
    assert!(parity_match, "parity digest mismatch vs Python");
    assert_eq!(parity_mismatches + exhaustive_mismatches + soak_mismatches, 0);
}
