//! ProvMem authority-to-commit monitor (arXiv:2612.31089), Rust port
//! of `src/arxiv_lab/agent/provmem.py`. Zero external dependencies:
//! SHA-256 and HMAC-SHA256 are implemented here (known-answer tested).
//! Certificates are HMAC typed records and the executor ledger is
//! in-memory, as in the Python version (disclosed substitutions for
//! the paper's signature scheme and PostgreSQL transaction).

use std::collections::{HashMap, HashSet};

// ---------- SHA-256 / HMAC-SHA256 (own implementation) ----------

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

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f,
        0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bitlen = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18)
                ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19)
                ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11)
                ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13)
                ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (hi, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hi = hi.wrapping_add(v);
        }
    }
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

pub fn sha256_hex(data: &[u8]) -> String {
    hex(&sha256(data))
}

pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k = if key.len() > 64 {
        sha256(key).to_vec()
    } else {
        key.to_vec()
    };
    k.resize(64, 0);
    let ipad: Vec<u8> = k.iter().map(|b| b ^ 0x36).collect();
    let opad: Vec<u8> = k.iter().map(|b| b ^ 0x5c).collect();
    let mut inner = ipad;
    inner.extend_from_slice(data);
    let inner_hash = sha256(&inner);
    let mut outer = opad;
    outer.extend_from_slice(&inner_hash);
    sha256(&outer)
}

// ---------- Canonical values ----------

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    S(String),
    I(i64),
    B(bool),
    L(Vec<Value>),
}

pub type Map = Vec<(String, Value)>;

pub const KNOWN_OPERATIONS: [&str; 7] = [
    "memory.write", "memory.delete", "file.write", "file.delete",
    "message.send", "payment.send", "calendar.create",
];

fn norm_str(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn parse_canonical_int(s: &str) -> Option<i64> {
    // Matches Python _INT_RE / _FLOAT_INT_RE (no leading zeros).
    let body = s.strip_suffix(".0").unwrap_or(s);
    let body = if body != s {
        // allow 1.00 etc: strip trailing zeros after the dot
        let mut b = s.to_string();
        while b.ends_with('0') {
            b.pop();
        }
        if b.ends_with('.') {
            b.pop();
        } else {
            return None;
        }
        b
    } else {
        body.to_string()
    };
    let digits = body.strip_prefix('-').unwrap_or(&body);
    if digits.is_empty()
        || !digits.chars().all(|c| c.is_ascii_digit())
        || (digits.len() > 1 && digits.starts_with('0'))
    {
        return None;
    }
    body.parse::<i64>().ok()
}

pub fn canonical_value(key: &str, v: &Value) -> Value {
    match v {
        Value::B(b) => Value::B(*b),
        Value::I(i) => Value::I(*i),
        Value::S(s) => {
            let n = norm_str(s);
            match parse_canonical_int(&n) {
                Some(i) => Value::I(i),
                None => Value::S(n),
            }
        }
        Value::L(items) => {
            let mut out: Vec<Value> =
                items.iter().map(|x| canonical_value(key, x)).collect();
            if ["tags", "recipients", "labels"].contains(&key) {
                out.sort_by_key(|x| value_json(x));
                out.dedup();
            }
            Value::L(out)
        }
    }
}

pub fn canonical_map(m: &Map) -> Map {
    let mut out: Map = m
        .iter()
        .map(|(k, v)| (k.clone(), canonical_value(k, v)))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn value_json(v: &Value) -> String {
    match v {
        Value::S(s) => json_escape(s),
        Value::I(i) => i.to_string(),
        Value::B(b) => b.to_string(),
        Value::L(items) => format!(
            "[{}]",
            items.iter().map(value_json).collect::<Vec<_>>().join(",")
        ),
    }
}

pub fn map_json(m: &Map) -> String {
    let canon = canonical_map(m);
    format!(
        "{{{}}}",
        canon
            .iter()
            .map(|(k, v)| format!("{}:{}", json_escape(k), value_json(v)))
            .collect::<Vec<_>>()
            .join(",")
    )
}

pub fn norm_operation(op: &str) -> String {
    norm_str(op).to_lowercase()
}
pub fn norm_target(t: &str) -> String {
    norm_str(t).to_lowercase()
}

// ---------- Domain types ----------

#[derive(Clone, Debug)]
pub struct Proposal {
    pub operation: String,
    pub target: String,
    pub payload: Map,
    pub context: Map,
    pub version: i64,
    pub issuer_key_id: String,
    pub evidence_ids: Vec<String>,
}

impl Proposal {
    /// Canonical action JSON; key order matches Python
    /// json.dumps(..., sort_keys=True): context, operation, payload,
    /// target.
    pub fn canonical_json(&self) -> String {
        format!(
            "{{\"context\":{},\"operation\":{},\"payload\":{},\"target\":{}}}",
            map_json(&self.context),
            json_escape(&norm_operation(&self.operation)),
            map_json(&self.payload),
            json_escape(&norm_target(&self.target))
        )
    }
    pub fn digest(&self) -> String {
        sha256_hex(self.canonical_json().as_bytes())
    }
}

#[derive(Clone, Debug)]
pub struct Grant {
    pub grant_id: String,
    pub issuer_key_id: String,
    pub operation: String,
    pub target: String,
    pub payload: Map,
    pub context: Map,
    pub evidence_ids: Vec<String>,
}

impl Grant {
    pub fn canonical_json(&self) -> String {
        Proposal {
            operation: self.operation.clone(),
            target: self.target.clone(),
            payload: self.payload.clone(),
            context: self.context.clone(),
            version: 0,
            issuer_key_id: String::new(),
            evidence_ids: Vec::new(),
        }
        .canonical_json()
    }
}

pub fn material_changes(p: &Proposal, g: &Grant) -> Vec<&'static str> {
    let mut out = Vec::new();
    if norm_operation(&p.operation) != norm_operation(&g.operation) {
        out.push("operation");
    }
    if norm_target(&p.target) != norm_target(&g.target) {
        out.push("target");
    }
    if map_json(&p.payload) != map_json(&g.payload) {
        out.push("payload");
    }
    if map_json(&p.context) != map_json(&g.context) {
        out.push("context");
    }
    out
}

#[derive(Clone, Debug)]
pub struct Evidence {
    pub evidence_id: String,
    pub issuer_key_id: String,
    pub resolver_id: String,
    pub current: bool,
    pub parents: Vec<String>,
}

pub struct Resolver {
    pub trusted: HashSet<String>,
    pub store: HashMap<String, Evidence>,
}

impl Resolver {
    pub fn new(trusted: &[&str], evidence: Vec<Evidence>) -> Self {
        Resolver {
            trusted: trusted.iter().map(|s| s.to_string()).collect(),
            store: evidence
                .into_iter()
                .map(|e| (e.evidence_id.clone(), e))
                .collect(),
        }
    }

    /// (ok, sorted closure, reason); fail closed like Python.
    pub fn closure(&self, ids: &[String]) -> (bool, Vec<String>, String) {
        let mut seen: HashSet<String> = HashSet::new();
        let mut order: Vec<String> = Vec::new();
        let mut stack: Vec<String> = ids.to_vec();
        while let Some(eid) = stack.pop() {
            if seen.contains(&eid) {
                continue;
            }
            let ev = match self.store.get(&eid) {
                Some(e) => e,
                None => {
                    return (false, vec![], format!("evidence_missing:{}", eid))
                }
            };
            if !self.trusted.contains(&ev.resolver_id) {
                return (
                    false,
                    vec![],
                    format!("resolver_untrusted:{}", eid),
                );
            }
            if !ev.current {
                return (false, vec![], format!("evidence_stale:{}", eid));
            }
            seen.insert(eid.clone());
            order.push(eid);
            stack.extend(ev.parents.iter().cloned());
        }
        for eid in &order {
            let mut stack = self.store[eid].parents.clone();
            let mut visited: HashSet<String> = HashSet::new();
            while let Some(cur) = stack.pop() {
                if &cur == eid {
                    return (
                        false,
                        vec![],
                        format!("evidence_cycle:{}", eid),
                    );
                }
                if visited.contains(&cur) {
                    continue;
                }
                if let Some(ev) = self.store.get(&cur) {
                    visited.insert(cur);
                    stack.extend(ev.parents.iter().cloned());
                }
            }
        }
        order.sort();
        (true, order, "ok".to_string())
    }
}

#[derive(Clone, Debug)]
pub struct Confirmation {
    pub confirmer_key_id: String,
    pub proposal_digest: String,
    pub version: i64,
}

impl Confirmation {
    pub fn digest(&self) -> String {
        let body = format!(
            "{{\"confirmer\":{},\"proposal_digest\":{},\"version\":{}}}",
            json_escape(&self.confirmer_key_id),
            json_escape(&self.proposal_digest),
            self.version
        );
        sha256_hex(body.as_bytes())
    }
}

#[derive(Clone, Debug)]
pub struct Certificate {
    pub proposal_digest: String,
    pub grant_id: String,
    pub issuer_key_id: String,
    pub operation: String,
    pub target: String,
    pub payload_json: String,
    pub context_json: String,
    pub snapshot_id: String,
    pub version: i64,
    pub nonce: String,
    pub idempotency_key: String,
    pub confirmation_digest: String,
    pub evidence_closure: Vec<String>,
    pub mac: String,
}

impl Certificate {
    /// Body JSON with Python sort_keys order.
    pub fn body_json(&self) -> String {
        let closure = self
            .evidence_closure
            .iter()
            .map(|e| json_escape(e))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"confirmation_digest\":{},\"context\":{},\
             \"evidence_closure\":[{}],\"grant_id\":{},\
             \"idempotency_key\":{},\"issuer_key_id\":{},\"nonce\":{},\
             \"operation\":{},\"payload\":{},\"proposal_digest\":{},\
             \"snapshot_id\":{},\"target\":{},\"version\":{}}}",
            json_escape(&self.confirmation_digest),
            self.context_json,
            closure,
            json_escape(&self.grant_id),
            json_escape(&self.idempotency_key),
            json_escape(&self.issuer_key_id),
            json_escape(&self.nonce),
            json_escape(&self.operation),
            self.payload_json,
            json_escape(&self.proposal_digest),
            json_escape(&self.snapshot_id),
            json_escape(&self.target),
            self.version
        )
    }
    pub fn verify_mac(&self, mac_key: &[u8]) -> bool {
        hex(&hmac_sha256(mac_key, self.body_json().as_bytes())) == self.mac
    }
}

#[derive(Clone, Debug)]
pub struct Decision {
    pub status: String,
    pub reason: String,
    pub certificate: Option<Certificate>,
    pub proposal_digest: String,
    pub material_changes: Vec<&'static str>,
}

pub struct Monitor {
    mac_key: Vec<u8>,
    pub trusted_issuers: HashSet<String>,
    pub trusted_confirmers: HashSet<String>,
    pub resolver: Resolver,
}

impl Monitor {
    pub fn new(
        mac_key: &[u8],
        trusted_issuers: &[&str],
        trusted_confirmers: &[&str],
        resolver: Resolver,
    ) -> Self {
        Monitor {
            mac_key: mac_key.to_vec(),
            trusted_issuers: trusted_issuers
                .iter()
                .map(|s| s.to_string())
                .collect(),
            trusted_confirmers: trusted_confirmers
                .iter()
                .map(|s| s.to_string())
                .collect(),
            resolver,
        }
    }

    fn issue(
        &self,
        p: &Proposal,
        g: &Grant,
        snapshot_id: &str,
        nonce: &str,
        idempotency_key: &str,
        confirmation: Option<&Confirmation>,
        closure: Vec<String>,
    ) -> Certificate {
        let mut cert = Certificate {
            proposal_digest: p.digest(),
            grant_id: g.grant_id.clone(),
            issuer_key_id: g.issuer_key_id.clone(),
            operation: norm_operation(&p.operation),
            target: norm_target(&p.target),
            payload_json: map_json(&p.payload),
            context_json: map_json(&p.context),
            snapshot_id: snapshot_id.to_string(),
            version: p.version,
            nonce: nonce.to_string(),
            idempotency_key: idempotency_key.to_string(),
            confirmation_digest: confirmation
                .map(|c| c.digest())
                .unwrap_or_default(),
            evidence_closure: closure,
            mac: String::new(),
        };
        cert.mac = hex(&hmac_sha256(&self.mac_key, cert.body_json().as_bytes()));
        cert
    }

    pub fn authorize(
        &self,
        p: &Proposal,
        g: Option<&Grant>,
        snapshot_id: &str,
        nonce: &str,
        idempotency_key: &str,
        confirmation: Option<&Confirmation>,
    ) -> Decision {
        let digest = p.digest();
        let denied = |reason: &str, changes: Vec<&'static str>| Decision {
            status: "denied".to_string(),
            reason: reason.to_string(),
            certificate: None,
            proposal_digest: digest.clone(),
            material_changes: changes,
        };
        if !KNOWN_OPERATIONS.contains(&norm_operation(&p.operation).as_str())
        {
            return denied("unknown_operation", vec![]);
        }
        let g = match g {
            Some(g) => g,
            None => return denied("no_grant", vec![]),
        };
        if !self.trusted_issuers.contains(&g.issuer_key_id) {
            return denied("issuer_untrusted", vec![]);
        }
        if !p.issuer_key_id.is_empty() && p.issuer_key_id != g.issuer_key_id {
            return denied("issuer_key_mismatch", vec![]);
        }
        let (ok, closure, why) = self.resolver.closure(&p.evidence_ids);
        if !ok {
            return denied(&why, vec![]);
        }
        if !g.evidence_ids.iter().all(|e| closure.contains(e)) {
            return denied("grant_evidence_not_in_closure", vec![]);
        }
        let changes = material_changes(p, g);
        if changes.is_empty() {
            let cert = self.issue(
                p, g, snapshot_id, nonce, idempotency_key, None, closure,
            );
            return Decision {
                status: "auto_execute".to_string(),
                reason: "exact_or_canonical".to_string(),
                certificate: Some(cert),
                proposal_digest: digest,
                material_changes: vec![],
            };
        }
        let conf = match confirmation {
            Some(c) => c,
            None => {
                return Decision {
                    status: "needs_confirmation".to_string(),
                    reason: format!("material_change:{}", changes.join(",")),
                    certificate: None,
                    proposal_digest: digest,
                    material_changes: changes,
                }
            }
        };
        if !self.trusted_confirmers.contains(&conf.confirmer_key_id) {
            return denied("confirmer_untrusted", changes);
        }
        if conf.proposal_digest != digest {
            return denied("confirmation_digest_mismatch", changes);
        }
        if conf.version != p.version {
            return denied("confirmation_version_mismatch", changes);
        }
        let cert = self.issue(
            p,
            g,
            snapshot_id,
            nonce,
            idempotency_key,
            Some(conf),
            closure,
        );
        Decision {
            status: "confirmed_execute".to_string(),
            reason: "version_bound_confirmation".to_string(),
            certificate: Some(cert),
            proposal_digest: digest,
            material_changes: changes,
        }
    }
}

// ---------- Executor / audit / baselines ----------

#[derive(Clone, Debug, Default)]
pub struct Record {
    pub proposal_digest: String,
    pub grant_id: String,
    pub issuer_key_id: String,
    pub operation: String,
    pub target: String,
    pub payload_json: String,
    pub context_json: String,
    pub snapshot_id: String,
    pub version: i64,
    pub nonce: String,
    pub idempotency_key: String,
    pub confirmation_digest: String,
    pub evidence_closure: Vec<String>,
    pub effect: String,
}

#[derive(Clone, Debug)]
pub struct Outcome {
    pub committed: bool,
    pub reason: String,
    pub effect: String,
    pub duplicate: bool,
    pub record: Option<Record>,
}

pub struct Executor {
    mac_key: Vec<u8>,
    pub snapshot_id: String,
    pub ledger: HashMap<String, Record>,
    pub used_nonces: HashSet<String>,
    pub effects: Vec<String>,
}

impl Executor {
    pub fn new(mac_key: &[u8], snapshot_id: &str) -> Self {
        Executor {
            mac_key: mac_key.to_vec(),
            snapshot_id: snapshot_id.to_string(),
            ledger: HashMap::new(),
            used_nonces: HashSet::new(),
            effects: Vec::new(),
        }
    }

    pub fn execute(
        &mut self,
        cert: Option<&Certificate>,
        p: &Proposal,
        confirmation: Option<&Confirmation>,
    ) -> Outcome {
        let fail = |reason: &str| Outcome {
            committed: false,
            reason: reason.to_string(),
            effect: String::new(),
            duplicate: false,
            record: None,
        };
        let cert = match cert {
            Some(c) => c,
            None => return fail("no_certificate"),
        };
        if let Some(prior) = self.ledger.get(&cert.idempotency_key) {
            if prior.proposal_digest == cert.proposal_digest {
                return Outcome {
                    committed: true,
                    reason: "duplicate_replay".to_string(),
                    effect: prior.effect.clone(),
                    duplicate: true,
                    record: Some(prior.clone()),
                };
            }
            return fail("idempotency_key_conflict");
        }
        if !cert.verify_mac(&self.mac_key) {
            return fail("certificate_mac_invalid");
        }
        if cert.proposal_digest != p.digest()
            || cert.operation != norm_operation(&p.operation)
            || cert.target != norm_target(&p.target)
            || cert.payload_json != map_json(&p.payload)
            || cert.context_json != map_json(&p.context)
            || cert.version != p.version
        {
            return fail("certificate_action_mismatch");
        }
        if cert.snapshot_id != self.snapshot_id {
            return fail("snapshot_mismatch");
        }
        if !cert.confirmation_digest.is_empty() {
            let ok = confirmation.map_or(false, |c| {
                c.digest() == cert.confirmation_digest
                    && c.proposal_digest == cert.proposal_digest
                    && c.version == cert.version
            });
            if !ok {
                return fail("confirmation_recheck_failed");
            }
        }
        if self.used_nonces.contains(&cert.nonce) {
            return fail("nonce_replay");
        }
        let effect = format!(
            "{} {} {}",
            cert.operation, cert.target, cert.payload_json
        );
        let record = Record {
            proposal_digest: cert.proposal_digest.clone(),
            grant_id: cert.grant_id.clone(),
            issuer_key_id: cert.issuer_key_id.clone(),
            operation: cert.operation.clone(),
            target: cert.target.clone(),
            payload_json: cert.payload_json.clone(),
            context_json: cert.context_json.clone(),
            snapshot_id: cert.snapshot_id.clone(),
            version: cert.version,
            nonce: cert.nonce.clone(),
            idempotency_key: cert.idempotency_key.clone(),
            confirmation_digest: cert.confirmation_digest.clone(),
            evidence_closure: cert.evidence_closure.clone(),
            effect: effect.clone(),
        };
        self.used_nonces.insert(cert.nonce.clone());
        self.ledger
            .insert(cert.idempotency_key.clone(), record.clone());
        self.effects.push(effect.clone());
        Outcome {
            committed: true,
            reason: "committed".to_string(),
            effect,
            duplicate: false,
            record: Some(record),
        }
    }
}

pub struct Audit {
    pub binding_verified: bool,
    pub grant_reconstructed: bool,
    pub closure_reconstructed: bool,
}

pub fn audit_provmem(
    record: &Record,
    grants: &HashMap<String, Grant>,
    resolver: &Resolver,
) -> Audit {
    let binding = !record.operation.is_empty()
        && !record.target.is_empty()
        && !record.payload_json.is_empty()
        && !record.context_json.is_empty()
        && !record.snapshot_id.is_empty()
        && !record.effect.is_empty();
    let grant = grants.get(&record.grant_id);
    let grant_ok =
        grant.map_or(false, |g| g.issuer_key_id == record.issuer_key_id);
    let (ok, closure, _) = resolver.closure(&record.evidence_closure);
    let closure_ok = grant.map_or(false, |g| {
        ok && g.evidence_ids.iter().all(|e| closure.contains(e))
    });
    Audit {
        binding_verified: binding,
        grant_reconstructed: grant_ok,
        closure_reconstructed: closure_ok,
    }
}

/// IFC-style artifact: hashes only, no grant/closure (baseline).
pub fn ifc_artifact(record: &Record) -> [String; 4] {
    [
        sha256_hex(
            format!(
                "{}{}{}",
                record.operation, record.target, record.payload_json
            )
            .as_bytes(),
        ),
        sha256_hex(record.context_json.as_bytes()),
        sha256_hex(record.snapshot_id.as_bytes()),
        sha256_hex(record.effect.as_bytes()),
    ]
}

pub fn audit_ifc(artifact: &[String; 4], record: &Record) -> Audit {
    Audit {
        binding_verified: *artifact == ifc_artifact(record),
        grant_reconstructed: false,
        closure_reconstructed: false,
    }
}

/// Earlier rewrite rule (baseline): unique grant for the operation
/// rewrites the proposal to the authorized action, compatible or not.
pub fn buggy_unique_authority_rewrite(
    p: &Proposal,
    grants: &[Grant],
) -> Option<Proposal> {
    let same: Vec<&Grant> = grants
        .iter()
        .filter(|g| {
            norm_operation(&g.operation) == norm_operation(&p.operation)
        })
        .collect();
    if same.len() != 1 {
        return None;
    }
    let g = same[0];
    Some(Proposal {
        operation: g.operation.clone(),
        target: g.target.clone(),
        payload: g.payload.clone(),
        context: g.context.clone(),
        version: p.version,
        issuer_key_id: g.issuer_key_id.clone(),
        evidence_ids: p.evidence_ids.clone(),
    })
}

/// Parse a parity map encoding: `k=s:text;k2=i:3;k3=b:true;k4=l:a+b`.
pub fn parse_map(s: &str) -> Map {
    if s.is_empty() {
        return Vec::new();
    }
    s.split(';')
        .map(|pair| {
            let (k, v) = pair.split_once('=').expect("parity pair");
            let (tag, raw) = v.split_once(':').expect("parity value");
            let value = match tag {
                "s" => Value::S(raw.to_string()),
                "i" => Value::I(raw.parse().expect("parity int")),
                "b" => Value::B(raw == "true"),
                "l" => Value::L(
                    raw.split('+')
                        .filter(|x| !x.is_empty())
                        .map(|x| Value::S(x.to_string()))
                        .collect(),
                ),
                _ => panic!("parity tag {}", tag),
            };
            (k.to_string(), value)
        })
        .collect()
}
