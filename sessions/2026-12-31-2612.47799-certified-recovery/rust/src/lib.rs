//! Certified recovery after partial batch execution (arXiv:2612.47799).
//! Rust port of the session Python mechanism: fixed write-plan validity
//! over a belief set B depends on B solely through (L(B), H(B)).
//! Effects are bits 0..n-1; an action is (u_mask, g_mask), disjoint.

pub type Action = (u64, u64); // (U mask, G mask)

pub fn simulate(plan: &[Action], world: u64, n: usize) -> (Vec<u32>, bool) {
    let mut counts: Vec<u32> = (0..n).map(|e| ((world >> e) & 1) as u32).collect();
    let mut prefix_ok = counts.iter().all(|&c| c <= 1);
    for &(u, g) in plan {
        assert_eq!(u & g, 0, "U and G target sets must be disjoint");
        for e in 0..n {
            if (u >> e) & 1 == 1 {
                counts[e] += 1;
            } else if (g >> e) & 1 == 1 && counts[e] < 1 {
                counts[e] = 1;
            }
        }
        if counts.iter().any(|&c| c > 1) {
            prefix_ok = false;
        }
    }
    (counts, prefix_ok)
}

pub fn plan_valid_world(plan: &[Action], world: u64, n: usize) -> bool {
    let (counts, prefix_ok) = simulate(plan, world, n);
    prefix_ok && counts.iter().all(|&c| c == 1)
}

pub fn plan_valid_bruteforce(plan: &[Action], belief: &[u64], n: usize) -> bool {
    assert!(!belief.is_empty(), "belief set must be nonempty");
    belief.iter().all(|&w| plan_valid_world(plan, w, n))
}

pub fn belief_lh(belief: &[u64], n: usize) -> (u64, u64) {
    assert!(!belief.is_empty(), "belief set must be nonempty");
    let full = if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
    let (mut lo, mut hi) = (full, 0u64);
    for &w in belief {
        lo &= w;
        hi |= w;
    }
    (lo, hi)
}

pub fn projection(plan: &[Action], e: usize) -> String {
    let bit = 1u64 << e;
    let mut out = String::new();
    for &(u, g) in plan {
        if u & bit != 0 {
            out.push('U');
        } else if g & bit != 0 {
            out.push('G');
        }
    }
    out
}

fn proj_ok(proj: &str, in_l: bool, in_h: bool) -> bool {
    if proj.is_empty() {
        in_l
    } else if proj.bytes().all(|b| b == b'G') {
        true
    } else if proj.starts_with('U') && proj[1..].bytes().all(|b| b == b'G') {
        !in_h
    } else {
        false
    }
}

pub fn plan_valid_criterion(plan: &[Action], lo: u64, hi: u64, n: usize) -> bool {
    assert_eq!(lo & !hi, 0, "require L subset of H");
    (0..n).all(|e| {
        proj_ok(
            &projection(plan, e),
            (lo >> e) & 1 == 1,
            (hi >> e) & 1 == 1,
        )
    })
}

pub fn all_actions(n: usize) -> Vec<Action> {
    let mut actions = Vec::new();
    for code in 0..3usize.pow(n as u32) {
        let (mut u, mut g, mut c) = (0u64, 0u64, code);
        for e in 0..n {
            match c % 3 {
                1 => u |= 1 << e,
                2 => g |= 1 << e,
                _ => {}
            }
            c /= 3;
        }
        actions.push((u, g));
    }
    actions
}

/// Corollary 1 solver: BFS over (L, H); admissible iff U(a) & H == 0.
pub fn solve_lh(catalog: &[Action], lo: u64, hi: u64, n: usize) -> Option<Vec<usize>> {
    let full = (1u64 << n) - 1;
    if lo == full {
        return Some(Vec::new());
    }
    let mut seen = std::collections::HashSet::new();
    seen.insert((lo, hi));
    let mut frontier = vec![(lo, hi, Vec::new())];
    while !frontier.is_empty() {
        let mut next = Vec::new();
        for (cur_lo, cur_hi, path) in frontier {
            for (i, &(u, g)) in catalog.iter().enumerate() {
                if u & cur_hi != 0 {
                    continue;
                }
                let (new_lo, new_hi) = (cur_lo | u | g, cur_hi | u | g);
                if new_lo == cur_lo && new_hi == cur_hi {
                    continue;
                }
                let mut new_path = path.clone();
                new_path.push(i);
                if new_lo == full {
                    return Some(new_path);
                }
                if seen.insert((new_lo, new_hi)) {
                    next.push((new_lo, new_hi, new_path));
                }
            }
        }
        frontier = next;
    }
    None
}

/// Shared LCG with the Python experiment (parity case generation).
pub struct Lcg(pub u64);
impl Lcg {
    pub fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}
