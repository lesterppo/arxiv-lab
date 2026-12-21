//! Budgeted evidence planning for threshold decisions over aggregates.
//! Rust port of `src/arxiv_lab/agent/decision_certificate.py`
//! (arXiv:2612.31172). No deliberate divergences: same LCG, same
//! scenario generation order, same greedy ratio score (f64), same
//! DP (Eq. 7) and outer allocation.

pub const INF: i64 = 1_000_000_000;

#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub s: i64,
    pub lows: Vec<i64>,
    pub highs: Vec<i64>,
}

pub fn m_bound(s: i64, d: &[i64], h: usize) -> i64 {
    let mut ds: Vec<i64> = d.to_vec();
    ds.sort_by(|a, b| b.cmp(a));
    let mut best = s;
    let mut tail: i64 = ds.iter().sum();
    for j in 0..h {
        if j > 0 {
            tail -= ds[j - 1];
        }
        let cand = tail / (h - j) as i64;
        if cand < best {
            best = cand;
        }
    }
    best
}

pub fn group_bounds(s: i64, lows: &[i64], highs: &[i64], k: usize) -> (i64, i64) {
    let m = lows.len();
    let upper = m_bound(s, highs, k);
    let comp: Vec<i64> = lows.iter().map(|lo| s - lo).collect();
    let lower = s - m_bound(s, &comp, m - k + 1);
    (lower, upper)
}

pub fn total_bounds(groups: &[Group], k: usize) -> (i64, i64) {
    let mut lo = 0;
    let mut hi = 0;
    for g in groups {
        let (a, b) = group_bounds(g.s, &g.lows, &g.highs, k);
        lo += a;
        hi += b;
    }
    (lo, hi)
}

fn best_score_dp(s: i64, d: &[i64], dhat: &[i64], h: usize, budget: usize) -> Vec<i64> {
    let mut cur = vec![vec![INF; budget + 1]; h];
    cur[0][0] = 0;
    for t in 0..d.len() {
        let mut nd = vec![vec![INF; budget + 1]; h];
        for j in 0..h {
            for r in 0..=budget {
                let c = cur[j][r];
                if c >= INF {
                    continue;
                }
                if c + d[t] < nd[j][r] {
                    nd[j][r] = c + d[t];
                }
                if j + 1 < h && c < nd[j + 1][r] {
                    nd[j + 1][r] = c;
                }
                if r + 1 <= budget && c + dhat[t] < nd[j][r + 1] {
                    nd[j][r + 1] = c + dhat[t];
                }
            }
        }
        cur = nd;
    }
    let mut out = Vec::new();
    for b in 0..=budget {
        let mut best = s;
        for j in 0..h {
            for r in 0..=b {
                if cur[j][r] < INF {
                    let cand = cur[j][r] / (h - j) as i64;
                    if cand < best {
                        best = cand;
                    }
                }
            }
        }
        out.push(best);
    }
    out
}

pub fn optimistic_bounds(groups: &[Group], k: usize, budget: usize) -> (i64, i64) {
    let mut pos_scores: Vec<Vec<i64>> = Vec::new();
    let mut neg_scores: Vec<Vec<i64>> = Vec::new();
    for g in groups {
        let m = g.lows.len();
        let d: Vec<i64> = g.lows.iter().map(|lo| g.s - lo).collect();
        let dhat: Vec<i64> = g.highs.iter().map(|hi| g.s - hi).collect();
        let failed = best_score_dp(g.s, &d, &dhat, m - k + 1, budget);
        pos_scores.push(failed.iter().map(|f| g.s - f).collect());
        neg_scores.push(best_score_dp(g.s, &g.highs, &g.lows, k, budget));
    }
    let mut best_lo = vec![-INF; budget + 1];
    best_lo[0] = 0;
    let mut best_hi = vec![INF; budget + 1];
    best_hi[0] = 0;
    for gi in 0..groups.len() {
        let mut nlo = vec![-INF; budget + 1];
        let mut nhi = vec![INF; budget + 1];
        for used in 0..=budget {
            for b in 0..=(budget - used) {
                if best_lo[used] > -INF {
                    let v = best_lo[used] + pos_scores[gi][b];
                    if v > nlo[used + b] {
                        nlo[used + b] = v;
                    }
                }
                if best_hi[used] < INF {
                    let v = best_hi[used] + neg_scores[gi][b];
                    if v < nhi[used + b] {
                        nhi[used + b] = v;
                    }
                }
            }
        }
        best_lo = nlo;
        best_hi = nhi;
    }
    (
        *best_lo.iter().max().unwrap(),
        *best_hi.iter().min().unwrap(),
    )
}

pub fn verdict_of(lower: i64, upper: i64, tau: i64) -> Option<&'static str> {
    if lower >= tau {
        Some("met")
    } else if upper < tau {
        Some("below")
    } else {
        None
    }
}

pub fn reachable(groups: &[Group], k: usize, tau: i64, budget: usize) -> bool {
    let (lo, hi) = optimistic_bounds(groups, k, budget);
    lo >= tau || hi < tau
}

pub struct Lcg {
    pub state: u64,
}

impl Lcg {
    pub fn new(seed: u64) -> Self {
        Lcg { state: seed }
    }
    pub fn next(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state >> 33
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[derive(Clone, Debug)]
pub struct Scenario {
    pub groups: Vec<Group>,
    pub true_counts: Vec<Vec<i64>>,
    pub true_matches: i64,
    pub k: usize,
    pub tau: i64,
    pub n: i64,
}

pub fn gen_scenario(rng: &mut Lcg) -> Scenario {
    let p = 2 + rng.below(4) as usize;
    let m = 2 + rng.below(2) as usize;
    let k = m;
    let mut groups = Vec::new();
    let mut true_counts = Vec::new();
    let mut true_matches: i64 = 0;
    let mut n: i64 = 0;
    for _ in 0..p {
        let s = 5 + rng.below(8) as i64;
        let density = 350 + rng.below(350);
        let mut cols = vec![0i64; m];
        for _row in 0..s {
            let mut flags = 0usize;
            for i in 0..m {
                if rng.below(1000) < density {
                    cols[i] += 1;
                    flags += 1;
                }
            }
            if flags >= k {
                true_matches += 1;
            }
        }
        n += s;
        let mut lows = Vec::new();
        let mut highs = Vec::new();
        for i in 0..m {
            let lo = cols[i] - rng.below(2) as i64;
            let hi = cols[i] + rng.below(2) as i64;
            lows.push(lo.max(0));
            highs.push(hi.min(s));
        }
        groups.push(Group { s, lows, highs });
        true_counts.push(cols);
    }
    let tau = (true_matches + rng.below(9) as i64 - 4).max(1).min(n);
    Scenario {
        groups,
        true_counts,
        true_matches,
        k,
        tau,
        n,
    }
}

pub fn run_greedy(scn: &Scenario, budget: usize, use_stopping: bool) -> (&'static str, usize) {
    let mut groups = scn.groups.clone();
    let k = scn.k;
    let tau = scn.tau;
    let mut queried: Vec<(usize, usize)> = Vec::new();
    let mut used = 0usize;
    loop {
        let (lo, hi) = total_bounds(&groups, k);
        if let Some(v) = verdict_of(lo, hi, tau) {
            return (v, used);
        }
        let remaining = budget as i64 - used as i64;
        if remaining <= 0 {
            return ("abstain", used);
        }
        if use_stopping && !reachable(&groups, k, tau, remaining as usize) {
            return ("abstain", used);
        }
        let mut best_cell: Option<(usize, usize)> = None;
        let mut best_score = -1.0f64;
        for gi in 0..groups.len() {
            for i in 0..groups[gi].lows.len() {
                if queried.contains(&(gi, i)) || groups[gi].lows[i] == groups[gi].highs[i] {
                    continue;
                }
                let saved = groups[gi].lows[i];
                groups[gi].lows[i] = groups[gi].highs[i];
                let (lo2, _) = total_bounds(&groups, k);
                groups[gi].lows[i] = saved;
                let gain = lo2 - lo;
                let saved_h = groups[gi].highs[i];
                groups[gi].highs[i] = groups[gi].lows[i];
                let (_, hi2) = total_bounds(&groups, k);
                groups[gi].highs[i] = saved_h;
                let drop = hi - hi2;
                let score = (gain as f64 / (tau - lo).max(1) as f64)
                    .max(drop as f64 / (hi - tau + 1).max(1) as f64);
                if score > best_score {
                    best_score = score;
                    best_cell = Some((gi, i));
                }
            }
        }
        let (gi, i) = match best_cell {
            None => return ("abstain", used),
            Some(c) => c,
        };
        queried.push((gi, i));
        let c = scn.true_counts[gi][i];
        groups[gi].lows[i] = c;
        groups[gi].highs[i] = c;
        used += 1;
    }
}
