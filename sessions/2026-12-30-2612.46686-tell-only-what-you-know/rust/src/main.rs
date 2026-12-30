//! Verify binary: mirrors the Python sweep's reporter/classifier counts and
//! prints the parity digest for cross-checking against Python.
use tell_only_what_you_know::*;

fn main() {
    // Parity digest (must match Python parity_digest(424242, 3000)).
    println!("parity_digest seed=424242 n=3000 digest={}", parity_digest(424242, 3000));

    // Reporter sweep, same seed/n as Python experiment.py.
    let names = [
        "principled",
        "drop",
        "generic_failure",
        "assert_cancelled",
        "bare_interrupted",
        "cautious_no_warn",
    ];
    let mut rng = Lcg::new(20261230);
    let mut violations = [0u64; N_REPORTERS];
    let mut primary = [[0u64; 3]; N_REPORTERS]; // S, W, CIRC
    let n = 12000usize;
    for _ in 0..n {
        let k = generate_case(&mut rng);
        for reporter in 0..N_REPORTERS {
            let mask = judge(&k, &make_report(reporter, &k));
            if mask != 0 {
                violations[reporter] += 1;
                match primary_label(mask) {
                    LABEL_S => primary[reporter][0] += 1,
                    LABEL_W => primary[reporter][1] += 1,
                    _ => primary[reporter][2] += 1,
                }
            }
        }
    }
    for reporter in 0..N_REPORTERS {
        println!(
            "{} violations={}/{} primary_S={} primary_W={} primary_CIRC={}",
            names[reporter],
            violations[reporter],
            n,
            primary[reporter][0],
            primary[reporter][1],
            primary[reporter][2]
        );
    }
    assert_eq!(violations[REPORTER_PRINCIPLED], 0, "principled must be clean");

    // Independent-seed soak >= 20k: principled violations stay 0.
    let mut rng = Lcg::new(987654321);
    let mut soak_violations = 0u64;
    for _ in 0..25000 {
        let k = generate_case(&mut rng);
        if judge(&k, &make_report(REPORTER_PRINCIPLED, &k)) != 0 {
            soak_violations += 1;
        }
    }
    println!("soak seed=987654321 n=25000 principled_violations={soak_violations}");
    assert_eq!(soak_violations, 0);
    println!("VERIFY OK");
}
