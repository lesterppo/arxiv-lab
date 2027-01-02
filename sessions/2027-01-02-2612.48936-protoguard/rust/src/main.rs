fn main() {
    let n: u64 = std::env::args().nth(1)
        .and_then(|s| s.parse().ok()).unwrap_or(2500);
    println!("parity_cases={} fnv1a_digest={}", n, protoguard::parity_digest(n));
}
