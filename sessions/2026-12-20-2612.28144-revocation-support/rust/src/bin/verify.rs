use revocation_rs::run_sweep;
fn main() {
    let n: u64 = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(2000);
    let (trials, agg) = run_sweep(n, 1);
    println!("{{\"trials\": {}, \"stores\": {{\"writer_only\": {:?}, \"support_set\": {:?}, \"fused_record\": {:?}}}}}",
             trials, agg[0], agg[1], agg[2]);
    assert_eq!(agg[1][0] + agg[1][1], 0, "support-set store must not err");
    assert!(agg[0][0] > 0 && agg[0][1] > 0, "writer-only must err both ways");
    assert!(agg[2][0] > 0 && agg[2][1] == 0, "fused must leak, never lose");
    eprintln!("verify OK n={n}");
}
