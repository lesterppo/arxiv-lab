//! Zero-dependency Rust port of MO-GEPA (arXiv:2612.41428) core mechanisms.
//!
//! Implements Eqs. (3)-(8): dominance, minibatch acceptance, Pareto front
//! extraction, adaptive pool-front min-max normalization, RMS distance,
//! greedy diversity-aware archive admission (epsilon = 0.05), exact 2D
//! minimization hypervolume, near-duplicate fraction, and FNV-1a 64-bit hash.

pub const DEFAULT_EPSILON: f64 = 0.05;
pub const DEFAULT_REF_POINT: (f64, f64) = (1.1, 1.1);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub cid: usize,
    pub perf: f64,
    pub cost: f64,
}

impl Candidate {
    #[inline]
    pub fn objective_vector(&self) -> (f64, f64) {
        (self.perf, -self.cost)
    }
}

#[inline]
pub fn dominates(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 >= b.0 && a.1 >= b.1) && (a.0 > b.0 || a.1 > b.1)
}

#[inline]
pub fn accepts_minibatch(parent_vec: (f64, f64), child_vec: (f64, f64)) -> bool {
    !dominates(parent_vec, child_vec)
}

pub fn pareto_front(candidates: &[Candidate]) -> Vec<Candidate> {
    let n = candidates.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let vi = candidates[i].objective_vector();
        let mut dominated = false;
        for j in 0..n {
            if i != j && dominates(candidates[j].objective_vector(), vi) {
                dominated = true;
                break;
            }
        }
        if !dominated {
            out.push(candidates[i]);
        }
    }
    out
}

pub fn compute_minmax_bounds(front: &[Candidate]) -> (f64, f64, f64, f64) {
    if front.is_empty() {
        return (0.0, 1.0, -1.0, 0.0);
    }
    let mut p_min = front[0].perf;
    let mut p_max = front[0].perf;
    let mut c_min = -front[0].cost;
    let mut c_max = -front[0].cost;
    for c in &front[1..] {
        if c.perf < p_min {
            p_min = c.perf;
        }
        if c.perf > p_max {
            p_max = c.perf;
        }
        let nc = -c.cost;
        if nc < c_min {
            c_min = nc;
        }
        if nc > c_max {
            c_max = nc;
        }
    }
    (p_min, p_max, c_min, c_max)
}

#[inline]
pub fn normalize_vec(vec: (f64, f64), bounds: (f64, f64, f64, f64)) -> (f64, f64) {
    let (p_min, p_max, c_min, c_max) = bounds;
    let dp = p_max - p_min;
    let dc = c_max - c_min;
    let np = if dp <= 0.0 { 0.0 } else { (vec.0 - p_min) / dp };
    let nc = if dc <= 0.0 { 0.0 } else { (vec.1 - c_min) / dc };
    (np, nc)
}

#[inline]
pub fn rms_distance(a: (f64, f64), b: (f64, f64), bounds: (f64, f64, f64, f64)) -> f64 {
    let na = normalize_vec(a, bounds);
    let nb = normalize_vec(b, bounds);
    let dx = na.0 - nb.0;
    let dy = na.1 - nb.1;
    (0.5 * (dx * dx + dy * dy)).sqrt()
}

pub fn near_duplicate_fraction(front: &[Candidate], epsilon: f64) -> f64 {
    let n = front.len();
    if n <= 1 {
        return 0.0;
    }
    let bounds = compute_minmax_bounds(front);
    let mut has_near = 0usize;
    for i in 0..n {
        let vi = front[i].objective_vector();
        for j in 0..n {
            if i != j && rms_distance(vi, front[j].objective_vector(), bounds) < epsilon {
                has_near += 1;
                break;
            }
        }
    }
    (has_near as f64) / (n as f64)
}

pub struct DiversityArchive {
    pub epsilon: f64,
    pub pool: Vec<Candidate>,
    pub archive: Vec<Candidate>,
}

impl DiversityArchive {
    pub fn new(epsilon: f64) -> Self {
        assert!(epsilon >= 0.0, "epsilon must be non-negative");
        Self {
            epsilon,
            pool: Vec::new(),
            archive: Vec::new(),
        }
    }

    pub fn add(&mut self, candidate: Candidate) -> bool {
        self.pool.push(candidate);
        let vc = candidate.objective_vector();

        for q in &self.archive {
            if dominates(q.objective_vector(), vc) {
                return false;
            }
        }

        self.archive.retain(|q| !dominates(vc, q.objective_vector()));

        if self.archive.is_empty() {
            self.archive.push(candidate);
            return true;
        }

        let updated_front = pareto_front(&self.pool);
        let bounds = compute_minmax_bounds(&updated_front);
        let mut min_dist = f64::INFINITY;
        for q in &self.archive {
            let d = rms_distance(vc, q.objective_vector(), bounds);
            if d < min_dist {
                min_dist = d;
            }
        }

        if min_dist >= self.epsilon {
            self.archive.push(candidate);
            return true;
        }
        false
    }

    pub fn pool_front(&self) -> Vec<Candidate> {
        pareto_front(&self.pool)
    }
}

pub fn hypervolume_2d_min(points: &[(f64, f64)], ref_pt: (f64, f64)) -> f64 {
    let mut clipped: Vec<(f64, f64)> = points
        .iter()
        .copied()
        .filter(|&(x, y)| x < ref_pt.0 && y < ref_pt.1)
        .collect();
    if clipped.is_empty() {
        return 0.0;
    }
    clipped.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap()
            .then_with(|| a.1.partial_cmp(&b.1).unwrap())
    });
    let mut hv = 0.0;
    let mut prev_y = ref_pt.1;
    for (x, y) in clipped {
        if y < prev_y {
            hv += (ref_pt.0 - x) * (prev_y - y);
            prev_y = y;
        }
    }
    hv
}

pub fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

/// Deterministic LCG matching Python `compute_parity_digest`.
pub struct Lcg {
    state: u64,
}

impl Lcg {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }

    #[inline]
    pub fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

pub fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

pub fn compute_parity_digest(n_cases: u32) -> u64 {
    let mut rng = Lcg::new(0x517C_C1B7_2722_0A95);
    let mut buf: Vec<u8> = Vec::with_capacity((n_cases as usize) * 16);
    for case_idx in 0..n_cases {
        let n = 2 + (rng.next_u64() % 11) as usize;
        let mut arch = DiversityArchive::new(DEFAULT_EPSILON);
        let mut cands = Vec::with_capacity(n);
        for i in 0..n {
            let perf = round4(rng.next_unit());
            let cost = round4(1.0 + 199.0 * rng.next_unit());
            let c = Candidate { cid: i, perf, cost };
            cands.push(c);
            arch.add(c);
        }
        let pf = pareto_front(&cands);
        let pts: Vec<(f64, f64)> = arch
            .archive
            .iter()
            .map(|c| (1.0 - c.perf, (c.cost - 1.0) / 199.0))
            .collect();
        let hv = hypervolume_2d_min(&pts, DEFAULT_REF_POINT);
        let hv_q = (hv * 1_000_000.0).round() as u32;
        buf.extend_from_slice(&case_idx.to_le_bytes());
        buf.extend_from_slice(&(pf.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(arch.archive.len() as u32).to_le_bytes());
        buf.extend_from_slice(&hv_q.to_le_bytes());
    }
    fnv1a_64(&buf)
}
