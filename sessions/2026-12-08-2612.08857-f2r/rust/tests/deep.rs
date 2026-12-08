//! Deep tests: property sweeps, exhaustive sequences vs an
//! independent oracle, a Monte Carlo soak beyond the Python scale,
//! large-m exact behaviour, and thread identity (stateless code).

use f2r_rs::*;

#[test]
fn property_sweep_random_simplex() {
    let mut rng = SplitMix64::new(0xF2_2026_1208);
    for _ in 0..3000 {
        let (x, y, z) = (rng.uniform(), rng.uniform(), rng.uniform() * 0.9);
        let s = x + y + z;
        let (p, q, r) = (x / s, y / s, z / s);
        let accs: Vec<f64> = (2..=5).map(|m| f2r_exact(p, q, r, m).0).collect();
        let costs: Vec<f64> = (2..=5).map(|m| f2r_exact(p, q, r, m).1).collect();
        for i in 0..3 {
            assert!(costs[i] < costs[i + 1], "cost not increasing in m");
            if p > q + 1e-9 {
                assert!(accs[i] <= accs[i + 1] + 1e-12);
            } else if q > p + 1e-9 {
                assert!(accs[i] >= accs[i + 1] - 1e-12);
            }
        }
        if p > q + 1e-9 {
            assert!(accs[3] > 0.5);
        } else if q > p + 1e-9 {
            assert!(accs[3] < 0.5);
        }
        let mv65 = mv_exact(p, q, r, 65);
        assert!((0.0..=1.0).contains(&mv65));
        // accuracy increasing in p at fixed rival share of the rest
        let p2 = p + (1.0 - p) * 0.5;
        let rest = 1.0 - p2;
        let (q2, r2) = if q + r > 0.0 {
            (rest * q / (q + r), rest * r / (q + r))
        } else {
            (rest, 0.0)
        };
        assert!(f2r_exact(p2, q2, r2, 2).0 >= accs[0] - 1e-12);
    }
}

/// Independent oracle: scan prefixes, recount from scratch each time.
fn oracle_first_to_repeat(seq: &[u32], m: usize) -> (Option<u32>, usize) {
    for end in 1..=seq.len() {
        let a = seq[end - 1];
        if seq[..end].iter().filter(|&&x| x == a).count() >= m {
            return (Some(a), end);
        }
    }
    (None, seq.len())
}

#[test]
fn exhaustive_sequences_vs_oracle() {
    // all sequences over a 3-letter alphabet, length up to 8
    let mut checked = 0usize;
    for len in 0..=8usize {
        let total = 3usize.pow(len as u32);
        for code in 0..total {
            let mut seq = vec![0u32; len];
            let mut c = code;
            for slot in seq.iter_mut() {
                *slot = (c % 3) as u32;
                c /= 3;
            }
            for m in 2..=4 {
                assert_eq!(
                    first_to_repeat(&seq, m),
                    oracle_first_to_repeat(&seq, m),
                    "seq {seq:?} m {m}"
                );
                checked += 1;
            }
            // majority vote oracle: max count, first-encountered tie
            if len > 0 {
                let mut best = seq[0];
                let mut best_count = 0;
                for &a in &seq {
                    let cnt = seq.iter().filter(|&&x| x == a).count();
                    if cnt > best_count {
                        best_count = cnt;
                        best = a;
                    }
                }
                assert_eq!(majority_vote(&seq), Some(best));
            }
        }
    }
    assert_eq!(checked, 3 * (3usize.pow(9) - 1) / 2);
}

#[test]
fn soak_mc_two_million_questions() {
    // 10x the Python MC scale (200k): regime A F2R m=2 accuracy and
    // mean cost must sit within 4 SE of the exact DP values.
    let arch = regime_a();
    let exact = regime_exact(&arch);
    let n_q = 2_000_000usize;
    let mut rng = SplitMix64::new(987_654_321);
    let (mut acc_sum, mut acc_sq, mut cost_sum, mut cost_sq) = (0.0, 0.0, 0.0, 0.0);
    for _ in 0..n_q {
        let u = rng.uniform();
        let mut cum = 0.0;
        let mut idx = arch.len() - 1;
        for (i, &(w, _, _, _)) in arch.iter().enumerate() {
            cum += w;
            if u < cum {
                idx = i;
                break;
            }
        }
        let (_, p, q, _) = arch[idx];
        // stream draws until the m=2 race stops (tail never repeats)
        let mut counts = [0usize; 2];
        let mut used = 0usize;
        let winner = loop {
            used += 1;
            let x = rng.uniform();
            if x < p {
                counts[0] += 1;
                if counts[0] >= 2 {
                    break 0usize;
                }
            } else if x < p + q {
                counts[1] += 1;
                if counts[1] >= 2 {
                    break 1usize;
                }
            }
            assert!(used < 10_000, "race did not stop");
        };
        let s = if winner == 0 { 1.0 } else { 0.0 };
        acc_sum += s;
        acc_sq += s * s;
        cost_sum += used as f64;
        cost_sq += (used * used) as f64;
    }
    let check = |sum: f64, sq: f64, exact_val: f64, what: &str| {
        let mean = sum / n_q as f64;
        let var = (sq / n_q as f64 - mean * mean) * n_q as f64 / (n_q - 1) as f64;
        let se = (var / n_q as f64).sqrt();
        let z = (mean - exact_val).abs() / se;
        assert!(z <= 4.0, "{what}: mc {mean} exact {exact_val} z {z}");
    };
    check(acc_sum, acc_sq, exact.f2r[0].0, "m2 accuracy");
    check(cost_sum, cost_sq, exact.f2r[0].1, "m2 cost");
}

#[test]
fn large_m_exact_concentrates_on_mode() {
    // m=50 race: accuracy -> 1 if p>q, -> 0 if p<q (beyond the
    // Python experiment's m<=5 scale)
    assert!(f2r_exact(0.55, 0.30, 0.15, 50).0 > 0.99);
    assert!(f2r_exact(0.30, 0.55, 0.15, 50).0 < 0.01);
    assert!((f2r_exact(0.4, 0.4, 0.2, 50).0 - 0.5).abs() < 1e-9);
}

#[test]
fn thread_identity() {
    // stateless mechanism: identical exact tables from 8 threads
    let handles: Vec<_> = (0..8)
        .map(|_| {
            std::thread::spawn(|| {
                let mut out = Vec::new();
                for arch in [regime_a(), regime_b(), regime_c(), regime_d()] {
                    let e = regime_exact(&arch);
                    out.push(e.pass_at_1.to_bits());
                    out.push(e.mv3.to_bits());
                    out.push(e.mv65.to_bits());
                    for (acc, cost) in e.f2r {
                        out.push(acc.to_bits());
                        out.push(cost.to_bits());
                    }
                }
                out
            })
        })
        .collect();
    let results: Vec<Vec<u64>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for r in &results[1..] {
        assert_eq!(&results[0], r);
    }
}
