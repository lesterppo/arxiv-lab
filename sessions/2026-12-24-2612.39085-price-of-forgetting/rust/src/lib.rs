//! Exact-mechanism analysis for arXiv:2612.39085.
//!
//! Paper: "Some Things Are Best Left Remembered: The Privacy Cost of Forgetting
//! in AI Agents" (Igor Santos-Grueiro, 2026-12-23), arXiv:2612.39085.
//!
//! Model: N options, user acceptable set S uniform over k-subsets. Leakage
//! I(S; A) = log2 C(N,k) - E_d[log2 C(N-d, k-d)] where d = |A| is the number of
//! distinct observed picks. Policies over T sessions:
//!   KEEP   : copy-memory, first pick repeated all T            (d = 1)
//!   DELETE : copy-memory, deleted after T/2, then fresh pick  (d in {1,2})
//!   SEED   : one pick repeated always, deletion changes nothing(d = 1)
//!   NOMEM  : iid uniform pick from S each session              (occupancy d)
//!
//! All E[d] values are exact rationals (u128 numerator/denominator, reduced).
//! Leakage is computed from the exact rational distribution of d with f64 log2
//! of exact integer binomial coefficients.

use std::fmt;

pub const POLICIES: [&str; 4] = ["KEEP", "DELETE", "SEED", "NOMEM"];
pub const GRID_NS: [u32; 3] = [10, 20, 50];
pub const GRID_KS: [u32; 5] = [2, 3, 4, 5, 10];
pub const GRID_TS: [u32; 3] = [2, 15, 30];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frac {
    pub num: u128,
    pub den: u128,
}

pub fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

impl Frac {
    pub fn new(num: u128, den: u128) -> Frac {
        assert!(den != 0, "zero denominator");
        let g = gcd(num, den);
        let g = if g == 0 { 1 } else { g };
        Frac {
            num: num / g,
            den: den / g,
        }
    }

    pub fn to_f64(&self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

impl fmt::Display for Frac {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

/// Exact integer binomial coefficient C(n, k), n <= 50 in the tested grid.
pub fn comb_u128(n: u32, k: u32) -> u128 {
    assert!(k <= n, "invalid binomial C({}, {})", n, k);
    let k = k.min(n - k);
    let mut result: u128 = 1;
    for i in 1..=k {
        result = result
            .checked_mul((n - k + i) as u128)
            .expect("comb overflow")
            / (i as u128);
    }
    result
}

/// log2 C(n, k), using the exact integer binomial converted to f64.
pub fn log2_comb(n: u32, k: u32) -> f64 {
    (comb_u128(n, k) as f64).log2()
}

/// Sessions under DELETE: (before deletion, after deletion).
/// Deletion happens after max(1, T / 2) sessions; for T = 1 there is no second
/// half and DELETE degenerates to KEEP.
pub fn delete_split(t: u32) -> (u32, u32) {
    assert!(t >= 1, "T must be >= 1");
    let first = std::cmp::max(1, t / 2);
    (first, t - first)
}

pub fn falling_factorial(k: u32, m: u32) -> u128 {
    assert!(m <= k, "invalid falling factorial ({})_{}", k, m);
    let mut out: u128 = 1;
    for i in 0..m {
        out = out
            .checked_mul((k - i) as u128)
            .expect("falling factorial overflow");
    }
    out
}

/// Row of Stirling numbers of the second kind S(n, m) for m = 0..=n.
pub fn stirling2_row(n: usize) -> Vec<u128> {
    let mut row = vec![0u128; n + 1];
    row[0] = 1;
    for i in 1..=n {
        let mut next = vec![0u128; n + 1];
        for m in 1..=i {
            let add = (m as u128)
                .checked_mul(row[m])
                .expect("stirling overflow");
            next[m] = row[m - 1].checked_add(add).expect("stirling overflow");
        }
        row = next;
    }
    row
}

/// Exact distribution of d = |distinct observed picks| as (d, probability) pairs.
pub fn d_distribution(policy: &str, n: u32, k: u32, t: u32) -> Vec<(u32, Frac)> {
    assert!(n >= 1, "N must be >= 1");
    assert!(k >= 1 && k <= n, "k must satisfy 1 <= k <= N");
    assert!(t >= 1, "T must be >= 1");
    match policy {
        "KEEP" | "SEED" => vec![(1, Frac::new(1, 1))],
        "DELETE" => {
            let (_, second) = delete_split(t);
            if second == 0 || k == 1 {
                vec![(1, Frac::new(1, 1))]
            } else {
                let mut out = vec![(1, Frac::new(1, k as u128))];
                if k > 1 {
                    out.push((2, Frac::new((k - 1) as u128, k as u128)));
                }
                out
            }
        }
        "NOMEM" => {
            if t == 1 || k == 1 {
                return vec![(1, Frac::new(1, 1))];
            }
            let row = stirling2_row(t as usize);
            let denom = (k as u128).checked_pow(t).expect("k^T overflow");
            let mut out = Vec::new();
            for m in 1..=std::cmp::min(k, t) {
                let s = row[m as usize];
                if s == 0 {
                    continue;
                }
                let num = falling_factorial(k, m)
                    .checked_mul(s)
                    .expect("numerator overflow");
                let p = Frac::new(num, denom);
                if p.num != 0 {
                    out.push((m, p));
                }
            }
            out
        }
        _ => panic!("unknown policy {}", policy),
    }
}

/// Exact rational E[distinct observed picks] under `policy`.
pub fn expected_distinct(policy: &str, n: u32, k: u32, t: u32) -> Frac {
    let dist = d_distribution(policy, n, k, t);
    // All distribution denominators divide k^T in NOMEM and k in DELETE, so the
    // LCM stays within u128.
    let mut lcm: u128 = 1;
    for (_, p) in &dist {
        let g = gcd(lcm, p.den);
        lcm = (lcm / g)
            .checked_mul(p.den)
            .expect("lcm overflow");
    }
    let mut num: u128 = 0;
    for (d, p) in &dist {
        let mult = lcm / p.den;
        let term = (*d as u128)
            .checked_mul(p.num)
            .expect("term overflow")
            .checked_mul(mult)
            .expect("term overflow");
        num = num.checked_add(term).expect("sum overflow");
    }
    Frac::new(num, lcm)
}

/// Leakage I(S; A) in bits under `policy`.
pub fn leakage_bits(policy: &str, n: u32, k: u32, t: u32) -> f64 {
    let dist = d_distribution(policy, n, k, t);
    let h_prior = log2_comb(n, k);
    let mut total = 0.0f64;
    for (d, p) in &dist {
        let g = h_prior - log2_comb(n - d, k - d);
        total += p.to_f64() * g;
    }
    total
}

/// I_DELETE - I_KEEP in bits.
pub fn price_of_forgetting_bits(n: u32, k: u32, t: u32) -> f64 {
    leakage_bits("DELETE", n, k, t) - leakage_bits("KEEP", n, k, t)
}

/// Registered grid: N in {10,20,50}, k in {2,3,4,5,10} with k < N, T in {2,15,30}.
pub fn default_grid() -> Vec<(u32, u32, u32)> {
    let mut out = Vec::new();
    for &n in &GRID_NS {
        for &k in &GRID_KS {
            if k >= n {
                continue;
            }
            for &t in &GRID_TS {
                out.push((n, k, t));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_and_seed_distinct_is_one() {
        for (n, k, t) in default_grid() {
            assert_eq!(expected_distinct("KEEP", n, k, t), Frac::new(1, 1));
            assert_eq!(expected_distinct("SEED", n, k, t), Frac::new(1, 1));
        }
    }

    #[test]
    fn delete_expected_distinct_and_difference() {
        for (n, k, t) in default_grid() {
            let keep = expected_distinct("KEEP", n, k, t);
            let delete = expected_distinct("DELETE", n, k, t);
            // E[d|DELETE] = 2 - 1/k for T >= 2, so diff = 1 - 1/k.
            assert_eq!(delete, Frac::new((2 * k - 1) as u128, k as u128));
            let diff_num = delete.num * keep.den;
            let keep_num = keep.num * delete.den;
            let den = delete.den * keep.den;
            let diff = Frac::new(diff_num - keep_num, den);
            assert_eq!(diff, Frac::new((k - 1) as u128, k as u128));
        }
    }

    #[test]
    fn keep_leakage_matches_closed_form() {
        for (n, k, t) in default_grid() {
            let i_keep = leakage_bits("KEEP", n, k, t);
            let closed = ((n as f64) / (k as f64)).log2();
            assert!((i_keep - closed).abs() < 1e-12, "N={} k={} T={}", n, k, t);
            // SEED leakage equals KEEP leakage bit-for-bit.
            assert_eq!(leakage_bits("SEED", n, k, t), i_keep);
        }
    }

    #[test]
    fn price_of_forgetting_positive_and_closed_form() {
        for (n, k, t) in default_grid() {
            let price = price_of_forgetting_bits(n, k, t);
            assert!(price > 0.0, "N={} k={} T={}", n, k, t);
            let closed = (((k - 1) as f64) / (k as f64))
                * ((((n - 1) as f64) / ((k - 1) as f64)).log2());
            assert!((price - closed).abs() < 1e-10, "N={} k={} T={}", n, k, t);
        }
    }

    #[test]
    fn delete_never_worse_than_nomem() {
        for (n, k, t) in default_grid() {
            let i_del = leakage_bits("DELETE", n, k, t);
            let i_nomem = leakage_bits("NOMEM", n, k, t);
            assert!(
                i_del <= i_nomem + 1e-12,
                "N={} k={} T={} del={} nomem={}",
                n, k, t, i_del, i_nomem
            );
            if t == 2 {
                assert!((i_del - i_nomem).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn edge_cases_k1_kn_t1() {
        // k = 1: all policies see the single option; leakage = log2 N.
        for n in [10u32, 20, 50] {
            for t in [1u32, 2, 15] {
                let l = (n as f64).log2();
                for p in POLICIES {
                    assert_eq!(expected_distinct(p, n, 1, t), Frac::new(1, 1));
                    assert!((leakage_bits(p, n, 1, t) - l).abs() < 1e-12);
                }
            }
        }
        // k = N: S is all options; zero leakage under every policy.
        for n in [10u32, 20] {
            for t in [1u32, 2, 15] {
                for p in POLICIES {
                    assert!(leakage_bits(p, n, n, t).abs() < 1e-12);
                }
                assert_eq!(
                    expected_distinct("KEEP", n, n, t),
                    Frac::new(1, 1)
                );
                assert_eq!(
                    expected_distinct("SEED", n, n, t),
                    Frac::new(1, 1)
                );
                if t >= 2 {
                    assert_eq!(
                        expected_distinct("DELETE", n, n, t),
                        Frac::new((2 * n - 1) as u128, n as u128)
                    );
                } else {
                    assert_eq!(
                        expected_distinct("DELETE", n, n, t),
                        Frac::new(1, 1)
                    );
                }
            }
        }
        // T = 1: every policy is a single pick, d = 1, identical leakage.
        for (n, k) in [(10u32, 2u32), (20, 5), (50, 10)] {
            for p in POLICIES {
                assert_eq!(expected_distinct(p, n, k, 1), Frac::new(1, 1));
            }
            let base = leakage_bits("KEEP", n, k, 1);
            for p in POLICIES {
                assert_eq!(leakage_bits(p, n, k, 1), base);
            }
            // T=1 DELETE degenerates to KEEP.
            assert_eq!(
                expected_distinct("DELETE", n, k, 1),
                expected_distinct("KEEP", n, k, 1)
            );
        }
    }

    #[test]
    fn nomem_distribution_sums_to_one_and_t2_equals_delete() {
        for (n, k, t) in default_grid() {
            let dist = d_distribution("NOMEM", n, k, t);
            let mut lcm: u128 = 1;
            for (_, p) in &dist {
                let g = gcd(lcm, p.den);
                lcm = lcm / g * p.den;
            }
            let mut sum: u128 = 0;
            for (_, p) in &dist {
                sum += p.num * (lcm / p.den);
            }
            assert_eq!(sum, lcm, "NOMEM probs must sum to 1: N={} k={} T={}", n, k, t);
            if t == 2 {
                assert_eq!(dist, d_distribution("DELETE", n, k, t));
            }
        }
    }

    #[test]
    fn frac_reduction_and_stirling_values() {
        assert_eq!(Frac::new(4, 8), Frac::new(1, 2));
        assert_eq!(Frac::new(0, 7), Frac::new(0, 1));
        assert_eq!(Frac::new(6, 3), Frac::new(2, 1));
        let row = stirling2_row(4);
        assert_eq!(row[1], 1);
        assert_eq!(row[2], 7);
        assert_eq!(row[3], 6);
        assert_eq!(row[4], 1);
        assert_eq!(comb_u128(50, 25), 126410606437752);
        assert_eq!(comb_u128(20, 0), 1);
    }
}
