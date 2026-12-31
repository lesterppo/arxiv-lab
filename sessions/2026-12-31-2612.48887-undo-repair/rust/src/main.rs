//! Verify/soak: 20,000 histories (same seed/generation as Python),
//! parity digest over first 2,000 cases. Prints counts + digest.
use undo_repair::*;

fn score(returned: &Option<State>, truth: &Option<State>) -> usize {
    // 0 exact, 1 wrong, 2 defer
    match (returned, truth) {
        (None, _) => 2,
        (Some(r), Some(t)) if r == t => 0,
        _ => 1,
    }
}

fn main() {
    let mut rng = Lcg::new(20261231);
    let names = ["final", "intermediate", "unique"];
    let mut counts = [[0u64; 3]; 3];
    let mut parity = String::new();
    for i in 0..20000 {
        let (states, true_ops, withdraw) = gen_history(&mut rng);
        let with_ex = journal(&mut rng, &states, &true_ops, withdraw);
        let start = states[withdraw];
        let truth = truth_replay(&start, &true_ops[withdraw + 1..]);
        let results = [
            undo_final_unanimity(&start, &with_ex),
            undo_intermediate_unanimity(&start, &with_ex),
            undo_unique_operation(&start, &with_ex),
        ];
        for (k, r) in results.iter().enumerate() {
            counts[k][score(r, &truth)] += 1;
        }
        if i < 2000 {
            parity.push_str(&format!(
                "{}|{}|{}|{};",
                enc(&results[0]),
                enc(&results[1]),
                enc(&results[2]),
                enc(&truth)
            ));
        }
    }
    for (k, name) in names.iter().enumerate() {
        println!(
            "{} exact={} wrong={} defer={}",
            name, counts[k][0], counts[k][1], counts[k][2]
        );
    }
    println!("parity_cases=2000 parity_fnv1a64={:016x}", fnv1a64(parity.as_bytes()));
    assert_eq!(counts[0][1], 0, "final-unanimity wrong commitments");
    assert!(counts[0][0] >= 2 * counts[2][0], "gain over unique");
}
