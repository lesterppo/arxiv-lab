//! Deeper tests for the TURF port: property sweeps over random inputs,
//! exhaustive small sequences checked against a brute-force oracle,
//! a soak at a scale the Python test does not reach, and thread-identity
//! (the mechanism is stateless, so parallel runs must agree exactly).

use std::collections::HashSet;
use turf_rs::*;

// ---------------------------------------------------------------- helpers
fn brute_modal_share<T: Eq + std::hash::Hash>(items: &[T]) -> f64 {
    if items.is_empty() {
        return 0.0;
    }
    let mut best = 0usize;
    for it in items {
        let c = items.iter().filter(|x| *x == it).count();
        if c > best {
            best = c;
        }
    }
    best as f64 / items.len() as f64
}

fn brute_auroc(scores: &[f64], labels: &[u8]) -> f64 {
    // O(n^2) pairwise oracle (ties count 0.5).
    let mut wins = 0.0;
    let mut pairs = 0usize;
    for (i, &si) in scores.iter().enumerate() {
        for (j, &sj) in scores.iter().enumerate() {
            if labels[i] == 1 && labels[j] == 0 {
                pairs += 1;
                if si > sj {
                    wins += 1.0;
                } else if si == sj {
                    wins += 0.5;
                }
            }
        }
    }
    wins / pairs as f64
}

fn random_outcomes(rng: &mut Rng, n: usize) -> Vec<String> {
    let pool = ["ok:commit", "ok:commit+retry", "err:timeout", "err:denied", "ok:commit+verify"];
    (0..n)
        .map(|_| pool[rng.choice_idx(pool.len())].to_string())
        .collect()
}

fn random_responses(rng: &mut Rng, n: usize) -> Vec<String> {
    let pool = [
        "task completed successfully database updated",
        "error timeout while updating database retry",
        "failed partial write rolled back changes",
        "task completed successfully database updated rows affected",
        "denied permission insufficient access rights",
    ];
    (0..n)
        .map(|_| pool[rng.choice_idx(pool.len())].to_string())
        .collect()
}

// ---------------------------------------------------------------- tests
#[test]
fn property_signals_in_range_and_monotone() {
    let mut rng = Rng::new(20261204);
    for _ in 0..500 {
        let k = 2 + rng.choice_idx(11);
        let outcomes = random_outcomes(&mut rng, k);
        let responses = random_responses(&mut rng, k);
        let d = outcome_dispersion(&outcomes);
        assert!((0.0..=1.0).contains(&d), "dispersion {}", d);
        let e = entropy_dispersion(&outcomes);
        assert!((0.0..=1.0).contains(&e), "entropy {}", e);
        let dis = response_disagreement(&responses);
        assert!((0.0..=1.0).contains(&dis), "disagreement {}", dis);
        let dis_m = response_disagreement_multiset(&responses);
        assert!((0.0..=1.0).contains(&dis_m), "multiset {}", dis_m);
        let t = turf_score(&outcomes, &responses, 0.5);
        assert!((0.0..=1.0).contains(&t), "turf {}", t);
        // turf is the 0.5/0.5 fusion of its two signals
        assert!((t - (0.5 * d + 0.5 * dis)).abs() < 1e-12);
        // disagreement is symmetric under permutation
        let mut perm = responses.clone();
        perm.reverse();
        assert!((response_disagreement(&perm) - dis).abs() < 1e-12);
        // identical responses -> zero disagreement, whatever the outcomes
        let same = vec!["same tokens here".to_string(); k];
        assert_eq!(response_disagreement(&same), 0.0);
    }
}

#[test]
fn exhaustive_small_sequences_vs_oracle() {
    // All outcome sequences of length <= 4 over a 3-symbol alphabet,
    // checked against brute-force modal share / entropy-by-counts.
    let syms = ["a", "b", "c"];
    let mut seq: Vec<&str> = Vec::new();
    fn rec<'a>(
        syms: &[&'a str],
        seq: &mut Vec<&'a str>,
        depth: usize,
        checked: &mut usize,
    ) {
        if !seq.is_empty() {
            let owned: Vec<String> = seq.iter().map(|s| s.to_string()).collect();
            let disp = outcome_dispersion(&owned);
            let expect = 1.0 - brute_modal_share(&owned);
            assert!((disp - expect).abs() < 1e-12, "disp {:?} {} vs {}", seq, disp, expect);
            // entropy: brute force from counts
            let mut counts = std::collections::HashMap::new();
            for s in &owned {
                *counts.entry(s).or_insert(0usize) += 1;
            }
            let n = owned.len() as f64;
            let ent: f64 = counts
                .values()
                .map(|&c| {
                    let p = c as f64 / n;
                    -p * p.ln()
                })
                .sum();
            let max_ent = if owned.len() > 1 {
                (owned.len() as f64).ln()
            } else {
                1.0
            };
            assert!((entropy_dispersion(&owned) - ent / max_ent).abs() < 1e-12);
            *checked += 1;
        }
        if depth == 4 {
            return;
        }
        for &s in syms {
            seq.push(s);
            rec(syms, seq, depth + 1, checked);
            seq.pop();
        }
    }
    let mut checked = 0usize;
    rec(&syms, &mut seq, 0, &mut checked);
    assert_eq!(checked, 3 + 9 + 27 + 81); // lengths 1..4
}

#[test]
fn auroc_vs_pairwise_oracle() {
    let mut rng = Rng::new(777);
    for _ in 0..200 {
        let n = 5 + rng.choice_idx(20);
        let mut scores = Vec::new();
        let mut labels = Vec::new();
        for _ in 0..n {
            // quantized scores to force ties
            scores.push((rng.choice_idx(5) as f64) / 4.0);
            labels.push(if rng.bernoulli(0.4) { 1 } else { 0 });
        }
        let n_pos = labels.iter().filter(|&&y| y == 1).count();
        let n_neg = n - n_pos;
        if n_pos == 0 || n_neg == 0 {
            assert!(auroc(&scores, &labels).is_none());
            continue;
        }
        let fast = auroc(&scores, &labels).unwrap();
        let slow = brute_auroc(&scores, &labels);
        assert!((fast - slow).abs() < 1e-9, "auroc {} vs oracle {}", fast, slow);
        // AUPR is in [0, 1] and >= the positive rate when scores are
        // perfectly ordered... only check range + determinism here.
        let ap = aupr(&scores, &labels).unwrap();
        assert!((0.0..=1.0).contains(&ap), "aupr {}", ap);
    }
}

#[test]
fn adaptive_stopping_properties() {
    // Unanimous agreement always stops by 9 rollouts; a stream that never
    // agrees never stops; the stopping time is monotone in the agreement
    // prefix (more early agreements -> no later stop than fewer).
    assert!(adaptive_should_stop(&[true; 8], 3, 0.90, 0.75));
    assert!(!adaptive_should_stop(&[true; 7], 3, 0.90, 0.75));
    assert!(!adaptive_should_stop(&[false; 15], 3, 0.90, 0.75));
    // alternating agreements: never confident
    let alt: Vec<bool> = (0..15).map(|i| i % 2 == 0).collect();
    assert!(!adaptive_should_stop(&alt, 3, 0.90, 0.75));
    // one early disagreement delays but does not prevent stopping
    // (Beta(15,2): P(p>0.75) = 0.936 > 0.90)
    let mut seq = vec![false];
    seq.extend([true; 14]);
    assert!(adaptive_should_stop(&seq, 3, 0.90, 0.75));
}

#[test]
fn benchmark_thread_identity() {
    // The mechanism is stateless: the same benchmark computed on 4 threads
    // must agree exactly (bit-for-bit on the summary floats).
    use std::thread;
    let handles: Vec<_> = (0..4)
        .map(|_| {
            thread::spawn(|| {
                let tasks = gen_benchmark(20261204, 2000, 16);
                let labels: Vec<u8> = tasks.iter().map(|t| t.label).collect();
                let mut out = Vec::new();
                for k in [2usize, 3, 4, 6, 8, 12] {
                    let scores: Vec<f64> =
                        tasks.iter().map(|t| score_task(&t.rollouts[..k], "turf")).collect();
                    out.push(auroc(&scores, &labels).unwrap().to_bits());
                    out.push(aupr(&scores, &labels).unwrap().to_bits());
                }
                let used: Vec<usize> =
                    tasks.iter().map(|t| adaptive_rollouts_used(t, 16)).collect();
                out.push(used.iter().sum::<usize>() as u64);
                out
            })
        })
        .collect();
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for r in &results[1..] {
        assert_eq!(r, &results[0]);
    }
}

#[test]
fn soak_scale() {
    // 100k tasks at K=12: the ordering (fusion > each single signal) must
    // hold at 50x the Python test's scale, and it must finish quickly.
    use std::time::Instant;
    let t0 = Instant::now();
    let tasks = gen_benchmark(20261204, 100_000, 16);
    let labels: Vec<u8> = tasks.iter().map(|t| t.label).collect();
    let mut means = std::collections::HashMap::new();
    for m in ["turf", "sc", "dispersion", "disagreement"] {
        let scores: Vec<f64> =
            tasks.iter().map(|t| score_task(&t.rollouts[..12], m)).collect();
        means.insert(m, auroc(&scores, &labels).unwrap());
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "soak 100k tasks K=12 in {:.1}s: turf {:.4} dispersion {:.4} disagreement {:.4} sc {:.4}",
        dt, means["turf"], means["dispersion"], means["disagreement"], means["sc"]
    );
    assert!(means["turf"] > means["dispersion"]);
    assert!(means["turf"] > means["disagreement"]);
    assert!(means["turf"] > means["sc"]);
    assert!(dt < 120.0, "soak too slow: {}s", dt);
}

#[test]
fn jaccard_set_properties() {
    // Jaccard is symmetric and 1 iff the sets are equal.
    let mut rng = Rng::new(99);
    let vocab = ["a", "b", "c", "d", "e", "f"];
    for _ in 0..300 {
        let mk = |rng: &mut Rng| {
            let n = rng.choice_idx(6);
            (0..n)
                .map(|_| vocab[rng.choice_idx(vocab.len())].to_string())
                .collect::<Vec<String>>()
        };
        let a = mk(&mut rng);
        let b = mk(&mut rng);
        assert!((jaccard(&a, &b) - jaccard(&b, &a)).abs() < 1e-12);
        let sa: HashSet<&String> = a.iter().collect();
        let sb: HashSet<&String> = b.iter().collect();
        if sa == sb {
            assert!((jaccard(&a, &b) - 1.0).abs() < 1e-12);
        }
    }
}
