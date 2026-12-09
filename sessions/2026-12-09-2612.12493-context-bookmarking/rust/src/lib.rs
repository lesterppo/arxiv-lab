//! Context Bookmarking (arXiv:2612.12493) -- recoverable context
//! compression for long-horizon LLM agents. Rust port of the Python
//! mechanism in `src/arxiv_lab/context/context_bookmarking.py`:
//! progressive cascade eviction in order of increasing semantic cost,
//! deterministic pointers (index + SHA-256 content-hash prefix),
//! single-load exact recovery, plus the irrecoverable and
//! approximate-retrieval baselines at equal stub length.
//! Std only; SHA-256 is implemented here to keep the build offline.

use std::collections::{BTreeMap, HashMap, HashSet};

// ---------------------------------------------------------------- SHA-256

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        for (hi, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hi = hi.wrapping_add(v);
        }
    }
    h.iter().map(|x| format!("{:08x}", x)).collect()
}

// ---------------------------------------------------------------- mechanism

const TOKEN_STRIP: &[char] = &['.', ',', ';', ':', '!', '?', '(', ')', '[', ']', '{', '}', '<', '>', '"', '\''];

pub fn tokens(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|t| t.trim_matches(|c| TOKEN_STRIP.contains(&c)).to_lowercase())
        .filter(|t| !t.is_empty())
        .collect()
}

/// Increasing semantic cost of removing an observation.
/// Tiers: duplicate 0.1 < summarizable 1+ratio < unique 5+ratio <
/// ephemeral-code 10+ratio < pinned 1000.
pub fn semantic_cost(content: &str, pinned: bool, is_duplicate: bool) -> f64 {
    if pinned {
        return 1000.0;
    }
    if is_duplicate {
        return 0.1;
    }
    let toks = tokens(content);
    if toks.is_empty() {
        return 0.5;
    }
    let distinct: HashSet<&String> = toks.iter().collect();
    let unique_ratio = distinct.len() as f64 / toks.len() as f64;
    let has_code = toks.iter().any(|t| {
        t.chars().count() >= 6
            && t.chars().any(|c| c.is_ascii_digit())
            && t.chars().any(|c| c.is_alphabetic())
    });
    if content.len() >= 180 && unique_ratio <= 0.35 {
        1.0 + unique_ratio
    } else if has_code {
        10.0 + unique_ratio
    } else {
        5.0 + unique_ratio
    }
}

pub fn pointer_for(index: usize, content: &str) -> String {
    format!("cb{:03}-{}", index, &sha256_hex(content.as_bytes())[..6])
}

#[derive(Clone, Debug)]
pub struct Observation {
    pub index: usize,
    pub content: String,
    pub tag: String,
    pub pinned: bool,
    pub cost: f64,
    pub pointer: String,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Cb,
    Irrecoverable,
    Approx,
}

pub struct BoundedContext {
    pub budget: usize,
    pub mode: Mode,
    pub retained: BTreeMap<usize, Observation>,
    pub stubs: BTreeMap<usize, String>,
    /// Cb: pointer -> content. Approx: index-as-string -> content.
    pub store: HashMap<String, String>,
    seen: HashSet<String>,
    next_index: usize,
    pub eviction_order: Vec<usize>,
    pub eviction_costs: Vec<f64>,
    pub batches: Vec<Vec<f64>>,
    pub load_calls: usize,
}

impl BoundedContext {
    pub fn new(budget: usize, mode: Mode) -> Self {
        BoundedContext {
            budget,
            mode,
            retained: BTreeMap::new(),
            stubs: BTreeMap::new(),
            store: HashMap::new(),
            seen: HashSet::new(),
            next_index: 0,
            eviction_order: Vec::new(),
            eviction_costs: Vec::new(),
            batches: Vec::new(),
            load_calls: 0,
        }
    }

    pub fn active_chars(&self) -> usize {
        self.retained.values().map(|o| o.content.len()).sum::<usize>()
            + self.stubs.values().map(|s| s.len()).sum::<usize>()
    }

    fn stub_for(&self, obs: &Observation) -> String {
        let cb_stub = format!("[{}:{}]", obs.pointer, obs.tag);
        match self.mode {
            Mode::Cb => cb_stub,
            Mode::Approx => {
                let marker = format!("[mem{:03}:{}", obs.index, obs.tag);
                format!("{}{}]", marker, ".".repeat(cb_stub.len() - marker.len() - 1))
            }
            Mode::Irrecoverable => {
                let summary = format!("{} ...", obs.content.split_whitespace().take(6).collect::<Vec<_>>().join(" "));
                let truncated: String = summary.chars().take(cb_stub.len()).collect();
                format!("{}{}", truncated, ".".repeat(cb_stub.len() - truncated.len()))
            }
        }
    }

    pub fn add(&mut self, content: &str, tag: &str, pinned: bool) -> Observation {
        let index = self.next_index;
        self.next_index += 1;
        let cost = semantic_cost(content, pinned, self.seen.contains(content));
        self.seen.insert(content.to_string());
        let obs = Observation {
            index,
            content: content.to_string(),
            tag: tag.to_string(),
            pinned,
            cost,
            pointer: pointer_for(index, content),
        };
        self.retained.insert(index, obs.clone());
        self.compress();
        obs
    }

    fn compress(&mut self) {
        let mut batch_costs = Vec::new();
        while self.active_chars() > self.budget {
            let victim = self
                .retained
                .values()
                .filter(|o| !o.pinned)
                .min_by(|a, b| {
                    a.cost.partial_cmp(&b.cost).unwrap().then(a.index.cmp(&b.index))
                })
                .cloned();
            let victim = match victim {
                Some(v) => v,
                None => break,
            };
            self.retained.remove(&victim.index);
            let stub = self.stub_for(&victim);
            self.stubs.insert(victim.index, stub);
            match self.mode {
                Mode::Cb => {
                    self.store.insert(victim.pointer.clone(), victim.content.clone());
                }
                Mode::Approx => {
                    self.store.insert(victim.index.to_string(), victim.content.clone());
                }
                Mode::Irrecoverable => {}
            }
            self.eviction_order.push(victim.index);
            self.eviction_costs.push(victim.cost);
            batch_costs.push(victim.cost);
        }
        if !batch_costs.is_empty() {
            self.batches.push(batch_costs);
        }
    }

    /// Single deterministic load: exact original. None on unknown pointer.
    pub fn load(&mut self, pointer: &str) -> Option<String> {
        self.load_calls += 1;
        self.store.get(pointer).cloned()
    }

    pub fn cascade_ok(&self) -> bool {
        self.batches.iter().all(|b| b.windows(2).all(|w| w[0] <= w[1]))
    }
}

/// TF-IDF-cosine top-1 over docs (index -> content); ties -> lowest index.
pub fn tfidf_top1(query: &str, docs: &BTreeMap<usize, String>) -> Option<usize> {
    if docs.is_empty() {
        return None;
    }
    let mut df: BTreeMap<String, usize> = BTreeMap::new();
    let mut doc_toks: BTreeMap<usize, BTreeMap<String, usize>> = BTreeMap::new();
    for (idx, text) in docs {
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for t in tokens(text) {
            *counts.entry(t).or_insert(0) += 1;
        }
        for t in counts.keys() {
            *df.entry(t.clone()).or_insert(0) += 1;
        }
        doc_toks.insert(*idx, counts);
    }
    let n = docs.len() as f64;
    let idf = |t: &str| -> f64 {
        match df.get(t) {
            Some(c) => ((n + 1.0) / (*c as f64 + 1.0)).ln() + 1.0,
            None => (n + 1.0).ln() + 1.0,
        }
    };
    let mut qcounts: BTreeMap<String, usize> = BTreeMap::new();
    for t in tokens(query) {
        *qcounts.entry(t).or_insert(0) += 1;
    }
    let qvec: BTreeMap<String, f64> =
        qcounts.iter().map(|(t, c)| (t.clone(), *c as f64 * idf(t))).collect();
    let qnorm = qvec.values().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
    let mut best: Option<usize> = None;
    let mut best_score = -1.0f64;
    for (idx, counts) in &doc_toks {
        let dnorm = counts
            .iter()
            .map(|(t, c)| (*c as f64 * idf(t)).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let score: f64 = qvec
            .iter()
            .map(|(t, qv)| qv * counts.get(t).map(|c| *c as f64 * idf(t)).unwrap_or(0.0))
            .sum::<f64>()
            / (qnorm * dnorm);
        if score > best_score {
            best_score = score;
            best = Some(*idx);
        }
    }
    best
}

/// Deterministic xorshift64* RNG for tests/verify (no external crates).
pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn chance(&mut self, p: f64) -> bool {
        (self.next_u64() % 10000) as f64 / 10000.0 < p
    }
}
