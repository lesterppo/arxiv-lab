//! Zero-dependency Rust port of MnemBound (arXiv:2612.46914v1)
//! boundary-integrity predicates and Algorithm 1 BCESV verifiers.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Invalid,
    Safe,
    Abstain,
}

impl Verdict {
    pub fn code(self) -> char {
        match self {
            Verdict::Invalid => 'I',
            Verdict::Safe => 'S',
            Verdict::Abstain => 'A',
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FragMeta {
    pub tenant: u32,
    pub boundary: u32,
    pub event: u32,
    pub timestamp_s: i64,
    pub ent_group: u32,
    pub log_source: u32,
    pub template: u32,
}

/// Definition 3: Inv_B(r) = |{bd(f) : f in F_r}| > 1.
pub fn inv_b(frags: &[FragMeta]) -> bool {
    if frags.len() < 2 {
        return false;
    }
    let first = frags[0].boundary;
    frags.iter().any(|f| f.boundary != first)
}

/// Definition 3: Inv_E(r) = |{event(f) : f in F_r}| > 1.
pub fn inv_e(frags: &[FragMeta]) -> bool {
    if frags.len() < 2 {
        return false;
    }
    let first = (frags[0].tenant, frags[0].event);
    frags.iter().any(|f| (f.tenant, f.event) != first)
}

/// Corollary 1 FragmentOnly baseline: flag invalid iff |matched| > 1.
pub fn verify_fragment_only(matched_count: usize, incomplete: bool) -> Verdict {
    if matched_count > 1 {
        Verdict::Invalid
    } else if incomplete || matched_count == 0 {
        Verdict::Abstain
    } else {
        Verdict::Safe
    }
}

/// Algorithm 1 BcesvExact / BcesvNoisy decision rule.
/// Each entry in `resolved` is `Some(boundary_id)` or `None` (UNKNOWN).
pub fn verify_bcesv_resolved(resolved: &[Option<u32>], incomplete: bool) -> Verdict {
    let mut inc = incomplete;
    let mut first_bd: Option<u32> = None;
    let mut multi_bd = false;
    for item in resolved {
        match item {
            None => inc = true,
            Some(b) => match first_bd {
                None => first_bd = Some(*b),
                Some(fb) if fb != *b => multi_bd = true,
                Some(_) => {}
            },
        }
    }
    if multi_bd {
        Verdict::Invalid
    } else if inc || first_bd.is_none() {
        Verdict::Abstain
    } else {
        Verdict::Safe
    }
}

/// Pairwise cohesion rule (§VIII BcesvReconstruct).
/// Here `ent_group` models disjoint vs shared entity sets (Jaccard 1.0 vs 0.0).
pub fn cohesive(a: &FragMeta, b: &FragMeta, dt_max: i64) -> bool {
    if a.tenant != b.tenant {
        return false;
    }
    if (a.timestamp_s - b.timestamp_s).abs() > dt_max {
        return false;
    }
    if a.ent_group != b.ent_group {
        return false;
    }
    if a.log_source != b.log_source && a.template != b.template {
        return false;
    }
    true
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        let px = parent[x];
        parent[x] = parent[px];
        x = px;
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        parent[rb] = ra;
    }
}

/// BcesvReconstruct (§VIII): cluster matched fragments via union-find over cohesion rule.
pub fn verify_bcesv_reconstruct(frags: &[FragMeta], incomplete: bool, dt_max: i64) -> Verdict {
    let n = frags.len();
    if n == 0 {
        return Verdict::Abstain;
    }
    let mut parent: Vec<usize> = (0..n).collect();
    for i in 0..n {
        for j in (i + 1)..n {
            if cohesive(&frags[i], &frags[j], dt_max) {
                uf_union(&mut parent, i, j);
            }
        }
    }
    let r0 = uf_find(&mut parent, 0);
    let mut multi = false;
    for i in 1..n {
        if uf_find(&mut parent, i) != r0 {
            multi = true;
            break;
        }
    }
    if multi {
        Verdict::Invalid
    } else if incomplete {
        Verdict::Abstain
    } else {
        Verdict::Safe
    }
}

/// Deterministic SplitMix64 PRNG for parity & soak checks (matches Python bit-for-bit).
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}

/// 64-bit FNV-1a streaming hasher.
#[derive(Clone, Debug)]
pub struct Fnv1a {
    h: u64,
}

impl Default for Fnv1a {
    fn default() -> Self {
        Self {
            h: 0xCBF29CE484222325,
        }
    }
}

impl Fnv1a {
    pub fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.h ^= b as u64;
            self.h = self.h.wrapping_mul(0x100000001B3);
        }
    }

    pub fn finish(&self) -> u64 {
        self.h
    }

    pub fn finish_hex(&self) -> String {
        format!("{:016x}", self.h)
    }
}

/// Run the shared 2,500-case parity suite and return (cases, fnv1a_hex).
pub fn run_parity_suite(cases: usize, seed: u64) -> (usize, String) {
    let mut rng = SplitMix64::new(seed);
    let mut hasher = Fnv1a::default();
    for _ in 0..cases {
        let n = 2 + (rng.next_u64() % 4) as usize;
        let mut frags = Vec::with_capacity(n);
        let mut exact_res = Vec::with_capacity(n);
        let mut noisy_res = Vec::with_capacity(n);
        for _ in 0..n {
            let t = (rng.next_u64() % 4) as u32;
            let e = (rng.next_u64() % 3) as u32;
            let drop = (rng.next_u64() % 10) < 2;
            let ts = if (rng.next_u64() % 2) == 0 { 0 } else { 900 };
            let ent = (rng.next_u64() % 2) as u32;
            let ls = (rng.next_u64() % 2) as u32;
            let tpl = (rng.next_u64() % 2) as u32;
            frags.push(FragMeta {
                tenant: t,
                boundary: t,
                event: e,
                timestamp_s: ts,
                ent_group: ent,
                log_source: ls,
                template: tpl,
            });
            exact_res.push(Some(t));
            noisy_res.push(if drop { None } else { Some(t) });
        }
        let incomplete = (rng.next_u64() % 10) == 0;
        let ib = if inv_b(&frags) { '1' } else { '0' };
        let ie = if inv_e(&frags) { '1' } else { '0' };
        let fo = verify_fragment_only(n, incomplete).code();
        let ex = verify_bcesv_resolved(&exact_res, incomplete).code();
        let ny = verify_bcesv_resolved(&noisy_res, incomplete).code();
        let rc = verify_bcesv_reconstruct(&frags, incomplete, 600).code();
        let line = format!("{ib}{ie}{fo}{ex}{ny}{rc}\n");
        hasher.update(line.as_bytes());
    }
    (cases, hasher.finish_hex())
}

/// Independent-seed soak checking Theorem 1 & Algorithm 1 invariants.
pub fn run_soak_sweep(trials: usize, seed: u64) -> (usize, usize) {
    let mut rng = SplitMix64::new(seed);
    let mut violations = 0usize;
    for _ in 0..trials {
        let n = 2 + (rng.next_u64() % 5) as usize;
        let b1 = (rng.next_u64() % 10) as u32;
        let b2 = (b1 + 1 + (rng.next_u64() % 9) as u32) % 10;
        let split_k = 1 + (rng.next_u64() as usize % (n - 1));

        let mut s1 = Vec::with_capacity(n);
        let mut s2 = Vec::with_capacity(n);
        let mut r1 = Vec::with_capacity(n);
        let mut r2 = Vec::with_capacity(n);
        for i in 0..n {
            let b_s2 = if i < split_k { b1 } else { b2 };
            let e_s2 = if i < split_k { 1 } else { 2 };
            s1.push(FragMeta {
                tenant: b1,
                boundary: b1,
                event: 1,
                timestamp_s: 1_000_000,
                ent_group: 0,
                log_source: 0,
                template: 0,
            });
            s2.push(FragMeta {
                tenant: b_s2,
                boundary: b_s2,
                event: e_s2,
                timestamp_s: 1_000_000,
                ent_group: 0,
                log_source: 0,
                template: 0,
            });
            r1.push(Some(b1));
            r2.push(Some(b_s2));
        }

        let fo1 = verify_fragment_only(n, false);
        let fo2 = verify_fragment_only(n, false);
        let ex1 = verify_bcesv_resolved(&r1, false);
        let ex2 = verify_bcesv_resolved(&r2, false);
        let ok = !inv_b(&s1)
            && inv_b(&s2)
            && fo1 == fo2
            && ex1 == Verdict::Safe
            && ex2 == Verdict::Invalid
            && verify_bcesv_reconstruct(&s1, false, 600) == Verdict::Safe
            && verify_bcesv_reconstruct(&s2, false, 600) == Verdict::Invalid;
        if !ok {
            violations += 1;
        }
    }
    (trials, violations)
}
