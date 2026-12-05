//! LongMemOS deterministic memory — Rust port of
//! `src/arxiv_lab/memory/longmemos.py` (arXiv:2612.04831).
//! Std only. SplitMix64 RNG and identical world generation, so benchmark
//! counts reproduce the Python version exactly (parity sweep in tests).

use std::collections::{HashMap, HashSet};

// ------------------------------------------------------------------- RNG
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn randbelow(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

// ----------------------------------------------------------------- SHA-256
const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
        0x1f83d9ab, 0x5be0cd19,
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
            w[i] = u32::from_be_bytes([
                chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|x| format!("{:08x}", x)).collect()
}

// ------------------------------------------------------------------- store
pub fn split_utf8_chunks(text: &str, max_bytes: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut cur_bytes = 0usize;
    for ch in text.chars() {
        let b = ch.len_utf8();
        if cur_bytes + b > max_bytes && !cur.is_empty() {
            chunks.push(std::mem::take(&mut cur));
            cur_bytes = 0;
        }
        cur.push(ch);
        cur_bytes += b;
    }
    if !cur.is_empty() || chunks.is_empty() {
        chunks.push(cur);
    }
    chunks
}

pub struct AppendOnlyStore {
    pub records: Vec<(usize, String, String)>,
    prev_hash: String,
}

impl Default for AppendOnlyStore {
    fn default() -> Self {
        Self::new()
    }
}

impl AppendOnlyStore {
    pub fn new() -> Self {
        AppendOnlyStore { records: Vec::new(), prev_hash: "0".repeat(64) }
    }
    pub fn append(&mut self, text: &str) -> usize {
        let seq = self.records.len();
        let h = sha256_hex(format!("{}|{}|{}", self.prev_hash, seq, text).as_bytes());
        self.records.push((seq, text.to_string(), h.clone()));
        self.prev_hash = h;
        seq
    }
    pub fn verify(&self) -> bool {
        let mut prev = "0".repeat(64);
        for (seq, text, h) in &self.records {
            let expect = sha256_hex(format!("{}|{}|{}", prev, seq, text).as_bytes());
            if &expect != h {
                return false;
            }
            prev = h.clone();
        }
        true
    }
}

// ------------------------------------------------------- deterministic extract
/// Manual equivalent of the Python regex patterns (std has no regex).
pub fn extract_fact(text: &str) -> Option<(String, String, String)> {
    let body = text.strip_suffix('.')?;
    // "Update: {e}'s {a} is now {v}"
    if let Some(rest) = body.strip_prefix("Update: ") {
        return parse_possessive(rest, " is now ");
    }
    // "Note that {e} changed {a} to {v}"
    if let Some(rest) = body.strip_prefix("Note that ") {
        let (e, rest) = rest.split_once(" changed ")?;
        let (a, v) = rest.split_once(" to ")?;
        return valid(e, a, v);
    }
    // "{e} told me their {a} is {v}"
    if let Some((e, rest)) = body.split_once(" told me their ") {
        let (a, v) = rest.split_once(" is ")?;
        return valid(e, a, v);
    }
    // "{e}'s {a} is {v}" / "{e}'s {a} is now {v}"
    if let Some(f) = parse_possessive(body, " is now ") {
        return Some(f);
    }
    parse_possessive(body, " is ")
}

fn parse_possessive(s: &str, sep: &str) -> Option<(String, String, String)> {
    let (e, rest) = s.split_once("'s ")?;
    let (a, v) = rest.split_once(sep)?;
    valid(e, a, v)
}

fn valid(e: &str, a: &str, v: &str) -> Option<(String, String, String)> {
    let ok = |s: &str| {
        !s.is_empty()
            && s.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-')
    };
    if ok(e) && ok(a) && ok(v) {
        Some((e.to_string(), a.to_string(), v.to_string()))
    } else {
        None
    }
}

// ------------------------------------------------------------------- memory
pub struct LongMemOS {
    pub store: AppendOnlyStore,
    pub chains: HashMap<(String, String), Vec<(usize, String)>>,
    pub entity_keys: HashMap<String, HashSet<String>>,
}

impl Default for LongMemOS {
    fn default() -> Self {
        Self::new()
    }
}

impl LongMemOS {
    pub fn new() -> Self {
        LongMemOS {
            store: AppendOnlyStore::new(),
            chains: HashMap::new(),
            entity_keys: HashMap::new(),
        }
    }
    pub fn write(&mut self, text: &str) -> usize {
        let seq = self.store.append(text);
        if let Some((e, a, v)) = extract_fact(text) {
            self.chains.entry((e.clone(), a.clone())).or_default().push((seq, v));
            self.entity_keys.entry(e).or_default().insert(a);
        }
        seq
    }
    pub fn current(&self, entity: &str, attr: &str) -> Option<String> {
        self.chains
            .get(&(entity.to_string(), attr.to_string()))
            .and_then(|c| c.last().map(|(_, v)| v.clone()))
    }
    pub fn previous(&self, entity: &str, attr: &str) -> Option<String> {
        let chain = self.chains.get(&(entity.to_string(), attr.to_string()))?;
        let cur = &chain.last()?.1;
        chain[..chain.len() - 1]
            .iter()
            .rev()
            .find(|(_, v)| v != cur)
            .map(|(_, v)| v.clone())
    }
    pub fn retrieve_lexical(&self, query: &str, k: usize) -> Vec<(usize, String)> {
        let q: HashSet<String> =
            query.to_lowercase().split_whitespace().map(|s| s.to_string()).collect();
        let mut scored: Vec<(i64, usize, String)> = Vec::new();
        for (seq, text, _) in &self.store.records {
            let toks: HashSet<String> = text
                .to_lowercase()
                .replace('.', " ")
                .split_whitespace()
                .map(|s| s.to_string())
                .collect();
            let overlap = q.intersection(&toks).count();
            if overlap > 0 {
                scored.push((-(overlap as i64), *seq, text.clone()));
            }
        }
        scored.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        scored.into_iter().take(k).map(|(_, s, t)| (s, t)).collect()
    }
    pub fn graph_neighbors(&self, entity: &str) -> Vec<(String, Option<String>)> {
        let mut attrs: Vec<String> = self
            .entity_keys
            .get(entity)
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_default();
        attrs.sort();
        attrs.into_iter().map(|a| {
            let v = self.current(entity, &a);
            (a, v)
        }).collect()
    }
}

// ---------------------------------------------------------------- baselines
pub struct LexicalRAG {
    pub turns: Vec<String>,
    pub mode_topk: bool,
    pub k: usize,
    cache: HashMap<(String, String), Vec<String>>,
}

impl LexicalRAG {
    pub fn new(mode_topk: bool, k: usize) -> Self {
        LexicalRAG { turns: Vec::new(), mode_topk, k, cache: HashMap::new() }
    }
    pub fn write(&mut self, text: &str) {
        self.turns.push(text.to_string());
    }
    fn ranked_facts(&mut self, entity: &str, attr: &str) -> Vec<String> {
        let key = (entity.to_string(), attr.to_string());
        if let Some(v) = self.cache.get(&key) {
            return v.clone();
        }
        let q: HashSet<String> =
            [entity.to_lowercase(), attr.to_lowercase()].into_iter().collect();
        let mut scored: Vec<(i64, usize, String)> = Vec::new();
        for (seq, text) in self.turns.iter().enumerate() {
            let toks: HashSet<String> = text
                .to_lowercase()
                .replace('.', " ")
                .split_whitespace()
                .map(|s| s.to_string())
                .collect();
            let overlap = q.intersection(&toks).count();
            if overlap > 0 {
                scored.push((-(overlap as i64), seq, text.clone()));
            }
        }
        scored.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut facts = Vec::new();
        for (_, _, text) in &scored {
            if let Some((e, a, v)) = extract_fact(text) {
                if e == entity && a == attr {
                    facts.push(v);
                }
            }
        }
        self.cache.insert(key, facts.clone());
        facts
    }
    pub fn current(&mut self, entity: &str, attr: &str) -> Option<String> {
        let facts = self.ranked_facts(entity, attr);
        if facts.is_empty() {
            return None;
        }
        if !self.mode_topk {
            return Some(facts[0].clone());
        }
        let top = &facts[..facts.len().min(self.k)];
        let mut best: Option<String> = None;
        let mut best_n = 0usize;
        for v in top {
            let n = top.iter().filter(|x| *x == v).count();
            if n > best_n {
                best_n = n;
                best = Some(v.clone());
            }
        }
        best
    }
    pub fn previous(&mut self, _e: &str, _a: &str) -> Option<String> {
        None
    }
}

pub struct RollingSummary {
    pub capacity: usize,
    pub eps: f64,
    rng: SplitMix64,
    pub facts: Vec<((String, String), String)>, // insertion ordered
    pub model_calls: u64,
}

impl RollingSummary {
    pub fn new(capacity: usize, eps: f64, rng: SplitMix64) -> Self {
        RollingSummary { capacity, eps, rng, facts: Vec::new(), model_calls: 0 }
    }
    pub fn write(&mut self, text: &str) {
        self.model_calls += 1;
        let fact = match extract_fact(text) {
            Some(f) => f,
            None => return,
        };
        if self.rng.random() < self.eps {
            return;
        }
        let key = (fact.0, fact.1);
        if let Some(slot) = self.facts.iter_mut().find(|(k, _)| *k == key) {
            slot.1 = fact.2;
            return;
        }
        if self.facts.len() >= self.capacity && !self.facts.is_empty() {
            self.facts.remove(0);
        }
        self.facts.push((key, fact.2));
    }
    pub fn current(&self, entity: &str, attr: &str) -> Option<String> {
        self.facts
            .iter()
            .find(|(k, _)| k.0 == entity && k.1 == attr)
            .map(|(_, v)| v.clone())
    }
    pub fn previous(&self, _e: &str, _a: &str) -> Option<String> {
        None
    }
}

pub struct TruncatedContext {
    pub window: usize,
    pub turns: Vec<String>,
    cached: Option<LongMemOS>,
}

impl TruncatedContext {
    pub fn new(window: usize) -> Self {
        TruncatedContext { window, turns: Vec::new(), cached: None }
    }
    pub fn write(&mut self, text: &str) {
        self.turns.push(text.to_string());
    }
    fn visible(&mut self) -> &LongMemOS {
        if self.cached.is_none() {
            let mut mem = LongMemOS::new();
            let start = self.turns.len().saturating_sub(self.window);
            for text in &self.turns[start..] {
                mem.write(text);
            }
            self.cached = Some(mem);
        }
        self.cached.as_ref().unwrap()
    }
    pub fn current(&mut self, e: &str, a: &str) -> Option<String> {
        self.visible().current(e, a)
    }
    pub fn previous(&mut self, e: &str, a: &str) -> Option<String> {
        self.visible().previous(e, a)
    }
}

// ------------------------------------------------------------------- world
pub const ENTITIES: [&str; 12] = [
    "Ana", "Ben", "Cora", "Dan", "Eli", "Fay", "Gil", "Hana", "Ivan", "June",
    "Kurt", "Lena",
];
/// ATTR_NAMES sorted (Python: sorted(ATTRS.keys())), values aligned.
pub const ATTRS: [(&str, [&str; 8]); 8] = [
    ("bank", ["North", "Union", "Metro", "Harbor", "Summit", "Pioneer", "Civic", "Atlas"]),
    ("city", ["Oslo", "Perth", "Quito", "Riga", "Suva", "Turin", "Umea", "Vigo"]),
    ("dentist", ["Lee", "Park", "Ng", "Shaw", "Reyes", "Khan", "Frost", "Bose"]),
    ("employer", ["Acme", "Bolt", "Cinder", "Drift", "Ember", "Fable", "Grove", "Harbor"]),
    ("gym", ["Pulse", "Forge", "Atlas", "Vertex", "Summit", "Core", "Flex", "Iron"]),
    ("landlord", ["Smith", "Jones", "Brown", "Taylor", "Wilson", "Davis", "Evans", "Thomas"]),
    ("pharmacy", ["Care", "Medi", "Vita", "Nova", "Pure", "Heal", "Plus", "Well"]),
    ("school", ["Elm", "Oak", "Pine", "Cedar", "Maple", "Birch", "Ash", "Willow"]),
];

pub fn gen_history(
    rng: &mut SplitMix64,
    turns: usize,
    unseen_prob: f64,
) -> (Vec<String>, HashMap<(String, String), Vec<String>>) {
    let mut texts = Vec::new();
    let mut current: HashMap<(String, String), String> = HashMap::new();
    let mut history: HashMap<(String, String), Vec<String>> = HashMap::new();
    for _ in 0..turns {
        let entity = ENTITIES[rng.randbelow(12) as usize];
        let (attr, values) = ATTRS[rng.randbelow(8) as usize];
        let key = (entity.to_string(), attr.to_string());
        if rng.random() < 0.55 {
            let value: String = if current.contains_key(&key) && rng.random() >= 0.45 {
                current[&key].clone()
            } else {
                let mut v = values[rng.randbelow(8) as usize].to_string();
                if current.get(&key) == Some(&v) {
                    let idx = values.iter().position(|x| *x == v).unwrap();
                    v = values[(idx + 1) % 8].to_string();
                }
                v
            };
            if rng.random() < unseen_prob {
                texts.push(format!("FYI {} -- {}: {}.", entity, attr, value));
            } else {
                let t = rng.randbelow(4);
                texts.push(match t {
                    0 => format!("{}'s {} is {}.", entity, attr, value),
                    1 => format!("Update: {}'s {} is now {}.", entity, attr, value),
                    2 => format!("Note that {} changed {} to {}.", entity, attr, value),
                    _ => format!("{} told me their {} is {}.", entity, attr, value),
                });
            }
            match history.get_mut(&key) {
                None => {
                    history.insert(key.clone(), vec![value.clone()]);
                }
                Some(h) => {
                    if h.last() != Some(&value) {
                        h.push(value.clone());
                    }
                }
            }
            current.insert(key, value);
        } else {
            let t = rng.randbelow(3);
            texts.push(match t {
                0 => format!("{} talked about {} stuff today.", entity, attr),
                1 => format!("We discussed {} options with {}.", attr, entity),
                _ => format!("{} mentioned the {} topic again.", entity, attr),
            });
        }
    }
    (texts, history)
}

#[derive(Default, Clone, Debug, PartialEq)]
pub struct Counts {
    pub cur_ok: u64,
    pub cur_n: u64,
    pub upd_ok: u64,
    pub upd_n: u64,
    pub prev_ok: u64,
    pub prev_n: u64,
    pub abstain_ok: u64,
    pub abstain_n: u64,
    pub stale: u64,
}

impl Counts {
    pub fn current_acc(&self) -> f64 { self.cur_ok as f64 / self.cur_n.max(1) as f64 }
    pub fn updated_acc(&self) -> f64 { self.upd_ok as f64 / self.upd_n.max(1) as f64 }
    pub fn previous_acc(&self) -> f64 { self.prev_ok as f64 / self.prev_n.max(1) as f64 }
    pub fn stale_rate(&self) -> f64 { self.stale as f64 / self.upd_n.max(1) as f64 }
}

pub struct Benchmark {
    pub systems: Vec<(String, Counts)>,
    pub total_turns: u64,
}

pub fn run_benchmark(
    users: u64,
    turns: usize,
    seed: u64,
    summary_eps: f64,
    summary_capacity: usize,
    unseen_prob: f64,
) -> Benchmark {
    let names = ["longmemos", "rag_top1", "rag_top5_majority",
                 "rolling_summary", "truncated40"];
    let mut agg: Vec<Counts> = vec![Counts::default(); 5];
    let mut total_turns = 0u64;
    for u in 0..users {
        let mut rng = SplitMix64::new(seed + u);
        let (texts, history) = gen_history(&mut rng, turns, unseen_prob);
        total_turns += texts.len() as u64;
        let mut lm = LongMemOS::new();
        let mut rag1 = LexicalRAG::new(false, 5);
        let mut rag5 = LexicalRAG::new(true, 5);
        let mut summ = RollingSummary::new(
            summary_capacity, summary_eps, SplitMix64::new(seed * 7 + u));
        let mut trunc = TruncatedContext::new(40);
        for text in &texts {
            lm.write(text);
            rag1.write(text);
            rag5.write(text);
            summ.write(text);
            trunc.write(text);
        }
        for entity in ENTITIES {
            for (attr, _) in ATTRS {
                let key = (entity.to_string(), attr.to_string());
                if let Some(hist) = history.get(&key) {
                    let truth_cur = hist.last().unwrap().clone();
                    let updated = hist.len() >= 2;
                    let truth_prev =
                        if updated { Some(hist[hist.len() - 2].clone()) } else { None };
                    let gots: [Option<String>; 5] = [
                        lm.current(entity, attr),
                        rag1.current(entity, attr),
                        rag5.current(entity, attr),
                        summ.current(entity, attr),
                        trunc.current(entity, attr),
                    ];
                    let prevs: [Option<String>; 5] = [
                        lm.previous(entity, attr),
                        rag1.previous(entity, attr),
                        rag5.previous(entity, attr),
                        summ.previous(entity, attr),
                        trunc.previous(entity, attr),
                    ];
                    for i in 0..5 {
                        let a = &mut agg[i];
                        a.cur_n += 1;
                        a.cur_ok += (gots[i].as_deref() == Some(truth_cur.as_str())) as u64;
                        if updated {
                            a.upd_n += 1;
                            a.upd_ok +=
                                (gots[i].as_deref() == Some(truth_cur.as_str())) as u64;
                            let is_stale = gots[i].as_deref() != Some(truth_cur.as_str())
                                && gots[i].as_ref()
                                    .map(|g| hist[..hist.len() - 1].contains(g))
                                    .unwrap_or(false);
                            a.stale += is_stale as u64;
                            a.prev_n += 1;
                            a.prev_ok += (prevs[i] == truth_prev) as u64;
                        }
                    }
                } else {
                    let gots: [Option<String>; 5] = [
                        lm.current(entity, attr),
                        rag1.current(entity, attr),
                        rag5.current(entity, attr),
                        summ.current(entity, attr),
                        trunc.current(entity, attr),
                    ];
                    for i in 0..5 {
                        agg[i].abstain_n += 1;
                        agg[i].abstain_ok += gots[i].is_none() as u64;
                    }
                }
            }
        }
    }
    Benchmark {
        systems: names.iter().map(|s| s.to_string()).zip(agg).collect(),
        total_turns,
    }
}
