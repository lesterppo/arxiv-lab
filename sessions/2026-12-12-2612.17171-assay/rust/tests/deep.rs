//! Deep tests: brute-force oracles, property sweeps, soak, thread identity.
use assay_rs::{naive_keep, selection_metrics, sign_test_p, PairedSprt, PrefixTree};
use std::collections::HashMap;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn f64(&mut self) -> f64 {
        (self.next() % 1_000_000) as f64 / 1_000_000.0
    }
    fn range(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn divergence_vs_brute_force_oracle() {
    let mut rng = Lcg(20261212);
    for _ in 0..2000 {
        let n = 5 + rng.range(60) as usize;
        let len = 3 + rng.range(8) as usize;
        let depth = rng.range((len + 1) as u64) as usize;
        let min_count = 1 + rng.range(4);
        let p = [0.3, 0.5, 0.7][rng.range(3) as usize];
        let mut tree = PrefixTree::new();
        let mut oracle: HashMap<Vec<u8>, (u64, u64)> = HashMap::new();
        for _ in 0..n {
            let traj: Vec<u8> = (0..len).map(|_| (rng.f64() < p) as u8).collect();
            let success = rng.f64() < 0.5;
            tree.add(&traj, success);
            let e = oracle.entry(traj[..depth].to_vec()).or_insert((0, 0));
            e.0 += 1;
            if success {
                e.1 += 1;
            }
        }
        let mut want: Vec<(Vec<u8>, u64, u64)> = oracle
            .into_iter()
            .filter(|(_, (n, s))| *n >= min_count && *s > 0 && *s < *n)
            .map(|(pfx, (n, s))| (pfx, n, s))
            .collect();
        want.sort();
        assert_eq!(tree.divergence_nodes(depth, min_count), want);
        assert_eq!(tree.n_trajectories, n as u64);
    }
}

#[test]
fn sprt_llr_identity_and_boundary_sweep() {
    let mut rng = Lcg(987654321);
    for _ in 0..5000 {
        let alpha = 0.01 + 0.2 * rng.f64();
        let beta = 0.01 + 0.3 * rng.f64();
        let theta1 = 0.55 + 0.4 * rng.f64();
        let pw = 0.3 * rng.f64();
        let pl = 0.3 * rng.f64();
        let m = rng.range(200) as usize;
        let pairs: Vec<(bool, bool)> = (0..m)
            .map(|_| {
                let r = rng.f64();
                if r < pw {
                    (true, false)
                } else if r < pw + pl {
                    (false, true)
                } else if rng.f64() < 0.5 {
                    (true, true)
                } else {
                    (false, false)
                }
            })
            .collect();
        let mut s = PairedSprt::new(alpha, beta, theta1);
        let (keep, used) = s.run(&pairs);
        // LLR is exactly wins*log(2*theta1) + losses*log(2*(1-theta1))
        let want = s.wins as f64 * (2.0 * theta1).ln()
            + s.losses as f64 * (2.0 * (1.0 - theta1)).ln();
        assert!((s.llr - want).abs() < 1e-9, "{} vs {}", s.llr, want);
        assert_eq!(used, s.pairs());
        assert!(used as usize <= m);
        if keep {
            assert!(s.llr >= s.accept_bound);
        }
        if s.decision == Some(false) {
            assert!(s.llr <= s.reject_bound);
        }
        // ties inserted anywhere before the decision do not change it:
        // replay with every pair duplicated as a tie first
        let mut s2 = PairedSprt::new(alpha, beta, theta1);
        let mut with_ties = Vec::new();
        for &(w, wo) in &pairs {
            with_ties.push((true, true));
            with_ties.push((w, wo));
        }
        let (keep2, _) = s2.run(&with_ties);
        assert_eq!(keep, keep2);
        assert_eq!(s2.wins, s.wins);
        assert_eq!(s2.losses, s.losses);
    }
}

#[test]
fn sprt_false_accept_rate_bounded() {
    // Under H0 (win share 0.5 among discordant), accept rate ~<= alpha-ish.
    let mut rng = Lcg(424242);
    let trials = 4000;
    let mut accepts = 0;
    for _ in 0..trials {
        let mut s = PairedSprt::new(0.10, 0.15, 0.75);
        let pairs: Vec<(bool, bool)> = (0..200)
            .map(|_| {
                let r = rng.f64();
                if r < 0.1 {
                    (true, false)
                } else if r < 0.2 {
                    (false, true)
                } else {
                    (true, true)
                }
            })
            .collect();
        if s.run(&pairs).0 {
            accepts += 1;
        }
    }
    let rate = accepts as f64 / trials as f64;
    assert!(rate < 0.16, "false accept rate {rate}");
}

#[test]
fn sign_test_vs_pascal_oracle_and_monotonicity() {
    // Pascal triangle exact binomial coefficients in f64 (exact < 2^53)
    let mut comb = vec![vec![1.0f64; 61]; 61];
    for n in 1..=60 {
        for k in 1..n {
            comb[n][k] = comb[n - 1][k - 1] + comb[n - 1][k];
        }
    }
    for n in 0..=60u64 {
        let mut prev = 2.0;
        for wins in 0..=n {
            let p = sign_test_p(wins, n - wins);
            let want: f64 = (wins..=n).map(|k| comb[n as usize][k as usize]).sum::<f64>()
                / 2f64.powi(n as i32);
            assert!((p - want).abs() < 1e-9, "n={n} wins={wins} {p} {want}");
            assert!(p <= prev + 1e-12, "monotonicity n={n} wins={wins}");
            prev = p;
        }
    }
}

#[test]
fn metrics_and_naive_properties() {
    let mut rng = Lcg(13579);
    for _ in 0..2000 {
        let n = rng.range(80) as usize;
        let kept: Vec<bool> = (0..n).map(|_| rng.f64() < 0.4).collect();
        let ben: Vec<bool> = (0..n).map(|_| rng.f64() < 0.35).collect();
        let m = selection_metrics(&kept, &ben);
        assert_eq!(m.tp + m.fp + m.fn_ + m.tn, n as u64);
        for v in [m.precision, m.recall, m.f1, m.true_keep_rate, m.false_keep_rate] {
            assert!((0.0..=1.0).contains(&v));
        }
        // keeping everything: false-keep = 1 if any non-beneficial exists
        let all = selection_metrics(&vec![true; n], &ben);
        if ben.iter().any(|b| !b) {
            assert_eq!(all.false_keep_rate, 1.0);
        }
        // naive z antisymmetry under swapping arms
        let (r0, r1) = (rng.f64(), rng.f64());
        let (_, z) = naive_keep(r0, 100, r1, 100, 1.645);
        let (_, z_rev) = naive_keep(r1, 100, r0, 100, 1.645);
        assert!((z + z_rev).abs() < 1e-9);
    }
}

#[test]
fn soak_and_thread_identity() {
    // soak: 200k trajectories + 1e6 SPRT pairs, larger than the Python test
    let mut rng = Lcg(777);
    let mut tree = PrefixTree::new();
    for _ in 0..200_000 {
        let traj: Vec<u8> = (0..10).map(|_| (rng.f64() < 0.55) as u8).collect();
        let success = traj.iter().sum::<u8>() >= 7;
        tree.add(&traj, success);
    }
    assert_eq!(tree.n_trajectories, 200_000);
    assert_eq!(tree.node_counts(&[]), (200_000, tree.node_counts(&[]).1));
    let div = tree.divergence_nodes(3, 3);
    assert!(!div.is_empty());
    let mut s = PairedSprt::new(0.10, 0.15, 0.75);
    for i in 0..1_000_000 {
        s.update(i % 3 == 0, i % 3 == 1); // win, loss, tie cycle after decision: sticky
    }
    assert!(s.decision.is_some());

    // thread identity for stateless functions
    let reference: Vec<(u64, u64)> = (0..64).map(|i| (i, 64 - i)).collect();
    let expected: Vec<f64> = reference.iter().map(|&(w, l)| sign_test_p(w, l)).collect();
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let reference = reference.clone();
            std::thread::spawn(move || {
                reference.iter().map(|&(w, l)| sign_test_p(w, l)).collect::<Vec<f64>>()
            })
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), expected);
    }
}
