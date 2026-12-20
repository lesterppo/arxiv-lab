//! Claim-level support sets for source revocation (arXiv:2612.28144).
//! Rust port of src/arxiv_lab/memory/revocation.py; no divergences.
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StoreKind { WriterOnly, SupportSet, FusedRecord }

#[derive(Default, Clone)]
pub struct Store {
    pub support: BTreeMap<usize, BTreeSet<usize>>, // claim -> sources
    pub records: BTreeMap<usize, (usize, Vec<usize>)>, // id -> (writer, claims)
    pub kind: Option<StoreKind>,
}
impl Store {
    pub fn new(kind: StoreKind) -> Self { Store { kind: Some(kind), ..Default::default() } }
    pub fn add_claim(&mut self, claim: usize, sources: &[usize]) {
        self.support.entry(claim).or_default().extend(sources.iter().copied());
    }
    pub fn add_record(&mut self, id: usize, writer: usize, claims: Vec<usize>) {
        self.records.insert(id, (writer, claims));
    }
    pub fn revoke(&mut self, source: usize) {
        match self.kind {
            Some(StoreKind::WriterOnly) => self.records.retain(|_, (w, _)| *w != source),
            _ => { for s in self.support.values_mut() { s.remove(&source); } }
        }
    }
    pub fn visible_claims(&self) -> BTreeSet<usize> {
        let mut out = BTreeSet::new();
        for (_, claims) in self.records.values() {
            match self.kind {
                Some(StoreKind::WriterOnly) => out.extend(claims.iter().copied()),
                Some(StoreKind::SupportSet) => {
                    for c in claims {
                        if self.support.get(c).map_or(false, |s| !s.is_empty()) { out.insert(*c); }
                    }
                }
                _ => {
                    if claims.iter().any(|c| self.support.get(c).map_or(false, |s| !s.is_empty())) {
                        out.extend(claims.iter().copied());
                    }
                }
            }
        }
        out
    }
}

/// (over_retained, over_redacted, revoked_only, should_survive)
pub fn revocation_errors(visible: &BTreeSet<usize>,
                         support: &BTreeMap<usize, BTreeSet<usize>>,
                         revoked: usize) -> (usize, usize, usize, usize) {
    let (mut ret, mut red, mut n_ro, mut n_ss) = (0, 0, 0, 0);
    for (claim, srcs) in support {
        if srcs.len() == 1 && srcs.contains(&revoked) {
            n_ro += 1; if visible.contains(claim) { ret += 1; }
        }
        if srcs.iter().any(|s| *s != revoked) {
            n_ss += 1; if !visible.contains(claim) { red += 1; }
        }
    }
    (ret, red, n_ro, n_ss)
}

pub struct Lcg(pub u64);
impl Lcg {
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 = 6364136223846793005u64.wrapping_mul(self.0)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

/// Identical scenario stream to parity.py `run_sweep`.
/// Returns (trials, [[ret, red, n_ro, n_ss]; 3]) in store order
/// writer_only, support_set, fused_record.
pub fn run_sweep(n_scenarios: u64, seed0: u64) -> (u64, [[u64; 4]; 3]) {
    let kinds = [StoreKind::WriterOnly, StoreKind::SupportSet, StoreKind::FusedRecord];
    let mut agg = [[0u64; 4]; 3];
    let mut trials = 0u64;
    for i in 0..n_scenarios {
        let mut rng = Lcg(seed0 + i);
        let n_src = 2 + rng.below(5) as usize;
        let n_claims = 10 + rng.below(51) as usize;
        let mut support: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for c in 0..n_claims {
            let mask = 1 + rng.below((1u64 << n_src) - 1);
            support.insert(c, (0..n_src).filter(|s| mask >> s & 1 == 1).collect());
        }
        let mut order: Vec<usize> = (0..n_claims).collect();
        for j in (1..n_claims).rev() {
            let k = rng.below((j + 1) as u64) as usize;
            order.swap(j, k);
        }
        let mut records = Vec::new();
        let mut idx = 0;
        while idx < n_claims {
            let size = 1 + rng.below(6) as usize;
            let chunk: Vec<usize> = order[idx..(idx + size).min(n_claims)].to_vec();
            idx += size;
            let writers: BTreeSet<usize> =
                chunk.iter().flat_map(|c| support[c].iter().copied()).collect();
            let writers: Vec<usize> = writers.into_iter().collect();
            let w = writers[rng.below(writers.len() as u64) as usize];
            records.push((w, chunk));
        }
        for revoked in 0..n_src {
            if !support.values().any(|s| s.contains(&revoked)) { continue; }
            trials += 1;
            for (ai, kind) in kinds.iter().enumerate() {
                let mut store = Store::new(*kind);
                for (claim, srcs) in &support {
                    store.add_claim(*claim, &srcs.iter().copied().collect::<Vec<_>>());
                }
                for (rid, (w, cs)) in records.iter().enumerate() {
                    store.add_record(rid, *w, cs.clone());
                }
                store.revoke(revoked);
                let (ret, red, n_ro, n_ss) =
                    revocation_errors(&store.visible_claims(), &support, revoked);
                agg[ai][0] += ret as u64; agg[ai][1] += red as u64;
                agg[ai][2] += n_ro as u64; agg[ai][3] += n_ss as u64;
            }
        }
    }
    (trials, agg)
}
