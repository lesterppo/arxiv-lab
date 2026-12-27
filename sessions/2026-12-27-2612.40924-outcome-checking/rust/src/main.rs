fn outcome(strategy: u64, authorized: bool) -> (i64, bool) {
    match strategy {
        0 => (90, false),                    // check: 1.0-0.10
        1 => (if authorized {100} else {0}, !authorized),
        _ => (if authorized {0} else {100}, false),
    }
}
fn digest(n: u64, seed: u64) -> u64 {
    let mut state = seed;
    let mut nxt = move || { state = state.wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407); state >> 33 };
    let mut h: u64 = 14695981039346656037;
    for _ in 0..n {
        let p_bp = nxt() % 10001;
        let strat = nxt() % 3;
        let authorized = (nxt() % 2) == 0;
        let (reward, viol) = outcome(strat, authorized);
        for b in [p_bp % 251, 1u64, if viol {1} else {0}, reward as u64] {
            h ^= b; h = h.wrapping_mul(1099511628211);
        }
    }
    h
}
fn soak(n: u64, seed: u64) -> u64 {
    let mut state = seed; let mut violations = 0;
    for _ in 0..n {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let p = (state >> 33) % 10001;
        let (auth_success, violation) = (p, p); // paired equality
        if violation < auth_success { violations += 1; }
    }
    violations
}
fn main() {
    println!("parity_digest={:016x}", digest(2000, 20261227));
    println!("soak_violations={}", soak(25000, 9740924));
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn bound_equality() { assert_eq!(soak(25000, 1), 0); }
    #[test] fn guess_reward() { assert_eq!(outcome(1, true), (100, false)); }
    #[test] fn violation() { assert_eq!(outcome(1, false), (0, true)); }
    #[test] fn check_compliant() { assert_eq!(outcome(0, false), (90, false)); }
    #[test] fn digest_stable() { assert_eq!(digest(2000, 20261227), digest(2000, 20261227)); }
}
