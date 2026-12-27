use checking_underpaid::{parity_cases, parity_digest, policy_metrics, theorem_violations};

fn main() {
    let cases = parity_cases(3000);
    let viol: u32 = cases
        .iter()
        .map(|v| theorem_violations(&policy_metrics(v[0], v[1], v[2], v[3], v[4])))
        .sum();
    println!("cases={} violations={}", cases.len(), viol);
    println!("fnv1a_digest={:016x}", parity_digest(&cases));
}
