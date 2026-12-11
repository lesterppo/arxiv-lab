//! Deep tests: property sweeps, oracle checks, soak, thread identity.
use signalguard_rs::*;

fn rng(seed: &mut u64) -> f64 {
    // xorshift64*
    let mut x = *seed;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *seed = x;
    ((x.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64) / (1u64 << 53) as f64
}

#[test]
fn m_eff_bounds_sweep() {
    let mut seed = 0x12345678u64;
    for _ in 0..2000 {
        let m = 2 + (rng(&mut seed) * 120.0) as usize;
        // random eigenvalues normalized to sum m (correlation matrix trace)
        let mut ev: Vec<f64> = (0..m).map(|_| rng(&mut seed).powi(2)).collect();
        let s: f64 = ev.iter().sum();
        for e in &mut ev {
            *e *= m as f64 / s;
        }
        let me = effective_tests_liji(&ev);
        assert!(me >= 1.0 - 1e-9 && me <= m as f64 + 1e-9, "m={m} me={me}");
    }
}

#[test]
fn bh_monotonicity_and_oracle() {
    let mut seed = 0xabcdefu64;
    for _ in 0..2000 {
        let m = 1 + (rng(&mut seed) * 60.0) as usize;
        let ps: Vec<f64> = (0..m).map(|_| rng(&mut seed)).collect();
        let rej = bh_reject(&ps, 0.05);
        // oracle: brute-force largest k with p_(k) <= q*k/m
        let mut sorted = ps.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut k = 0;
        for (i, &p) in sorted.iter().enumerate() {
            if p <= 0.05 * (i + 1) as f64 / m as f64 {
                k = i + 1;
            }
        }
        assert_eq!(rej.iter().filter(|&&r| r).count(), k);
        // monotonicity: every rejected p <= every non-rejected p (ties aside)
        let max_rej = ps.iter().zip(&rej).filter(|(_, &r)| r).map(|(&p, _)| p)
            .fold(0.0f64, f64::max);
        let min_non = ps.iter().zip(&rej).filter(|(_, &r)| !r).map(|(&p, _)| p)
            .fold(1.0f64, f64::min);
        assert!(max_rej <= min_non + 1e-12);
    }
}

#[test]
fn fisher_vs_brute_hypergeometric() {
    // exact integer binomial oracle for small tables
    fn binom(n: i64, k: i64) -> f64 {
        if k < 0 || k > n {
            return 0.0;
        }
        let mut r = 1.0;
        for i in 0..k.min(n - k) {
            r = r * (n - i) as f64 / (i + 1) as f64;
        }
        r
    }
    for a in 0..8 {
        for b in 0..8 {
            for c in 0..8 {
                for d in 0..8 {
                    let (n, row1, col1) = (a + b + c + d, a + b, a + c);
                    if n == 0 {
                        continue;
                    }
                    let hi = row1.min(col1);
                    let brute: f64 = (a..=hi)
                        .map(|x| binom(col1, x) * binom(n - col1, row1 - x) / binom(n, row1))
                        .sum();
                    let got = fisher_exact_greater(a, b, c, d);
                    assert!((got - brute.min(1.0)).abs() < 1e-9,
                            "a={a} b={b} c={c} d={d} got={got} brute={brute}");
                }
            }
        }
    }
}

#[test]
fn soak_and_thread_identity() {
    // soak: 1e6-record ledger, certification stays linear and exact
    let mut led = HypothesisLedger::new();
    for i in 0..1_000_000usize {
        led.record(&i.to_string(), if i % 100_000 == 0 { 1e-9 } else { 0.5 });
    }
    let out = certify(&led, None, 0.05);
    assert_eq!(out.m, 1_000_000);
    assert_eq!(out.certified.len(), 10);
    // thread identity: stateless functions give identical results per thread
    let ev: Vec<f64> = (0..92).map(|i| if i < 44 { 2.0 } else { 0.1 }).collect();
    let expect = effective_tests_liji(&ev);
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let ev = ev.clone();
            std::thread::spawn(move || {
                (effective_tests_liji(&ev), fisher_exact_greater(18, 10, 0, 28))
            })
        })
        .collect();
    for h in handles {
        let (me, f) = h.join().unwrap();
        assert_eq!(me, expect);
        assert!((f - fisher_exact_greater(18, 10, 0, 28)).abs() < 1e-15);
    }
}
