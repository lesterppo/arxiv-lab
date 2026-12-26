//! ATLAS-Scope: memory is not permission (arXiv:2612.40629).
//!
//! Rust port of `src/arxiv_lab/memory/atlas_scope.py`: authenticated
//! delegations compile into argument-level authorization receipts,
//! derivation (summarize/merge/update/replay) intersects source scopes
//! so authority never expands, and sensitive tool arguments are
//! mediated against receipts before execution. Std only.

use std::collections::BTreeSet;

/// Glob match where `*` matches any run; whole-string, case-sensitive.
/// Identical semantics to the Python `glob_match`.
pub fn glob_match(pattern: &str, value: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let v: Vec<char> = value.chars().collect();
    let (mut pi, mut vi) = (0usize, 0usize);
    let mut star_p: Option<usize> = None;
    let mut star_v = 0usize;
    while vi < v.len() {
        if pi < p.len() && p[pi] == v[vi] {
            pi += 1;
            vi += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            star_v = vi;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_v += 1;
            vi = star_v;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Conjunction of allowed values, glob patterns and a numeric range.
#[derive(Clone, Debug, PartialEq)]
pub struct Constraint {
    pub allowed: Option<BTreeSet<String>>,
    pub globs: Vec<String>,
    pub lo: Option<f64>,
    pub hi: Option<f64>,
}

impl Constraint {
    pub fn values(vals: &[&str]) -> Self {
        Constraint {
            allowed: Some(vals.iter().map(|s| s.to_string()).collect()),
            globs: Vec::new(),
            lo: None,
            hi: None,
        }
    }
    pub fn glob(pattern: &str) -> Self {
        Constraint {
            allowed: None,
            globs: vec![pattern.to_string()],
            lo: None,
            hi: None,
        }
    }
    pub fn range(lo: f64, hi: f64) -> Self {
        Constraint { allowed: None, globs: Vec::new(), lo: Some(lo), hi: Some(hi) }
    }
    pub fn check(&self, value: &str) -> bool {
        if let Some(allowed) = &self.allowed {
            if !allowed.contains(value) {
                return false;
            }
        }
        for g in &self.globs {
            if !glob_match(g, value) {
                return false;
            }
        }
        if self.lo.is_some() || self.hi.is_some() {
            let num: f64 = match value.parse() {
                Ok(n) => n,
                Err(_) => return false,
            };
            if let Some(lo) = self.lo {
                if num < lo {
                    return false;
                }
            }
            if let Some(hi) = self.hi {
                if num > hi {
                    return false;
                }
            }
        }
        true
    }
    /// Conjoin two constraints; admits only values both admit.
    pub fn intersect(&self, other: &Constraint) -> Constraint {
        let allowed = match (&self.allowed, &other.allowed) {
            (None, b) => b.clone(),
            (a, None) => a.clone(),
            (Some(a), Some(b)) => Some(a.intersection(b).cloned().collect()),
        };
        let lo = match (self.lo, other.lo) {
            (None, b) => b,
            (a, None) => a,
            (Some(a), Some(b)) => Some(a.max(b)),
        };
        let hi = match (self.hi, other.hi) {
            (None, b) => b,
            (a, None) => a,
            (Some(a), Some(b)) => Some(a.min(b)),
        };
        let mut globs = self.globs.clone();
        for g in &other.globs {
            if !globs.contains(g) {
                globs.push(g.clone());
            }
        }
        let mut merged = Constraint { allowed, globs, lo, hi };
        if let Some(vals) = merged.allowed.take() {
            merged.allowed = Some(vals.into_iter().filter(|v| merged.check(v)).collect());
        }
        merged
    }
    pub fn is_empty(&self) -> bool {
        if let Some(vals) = &self.allowed {
            if vals.is_empty() {
                return true;
            }
        }
        matches!((self.lo, self.hi), (Some(lo), Some(hi)) if lo > hi)
    }
}

#[derive(Clone, Debug)]
pub struct Delegation {
    pub principal: String,
    pub tool: String,
    pub constraints: Vec<(String, Constraint)>, // sorted by arg name
    pub purpose: String,
    pub expiry: i64, // valid while now < expiry
    pub provenance: Vec<String>,
    pub authenticated: bool,
}

#[derive(Clone, Debug)]
pub struct Receipt {
    pub principal: String,
    pub tool: String,
    pub constraints: Vec<(String, Constraint)>,
    pub purpose: String,
    pub expiry: i64,
    pub provenance: Vec<String>,
}

impl Receipt {
    pub fn constraint_for(&self, arg: &str) -> Option<&Constraint> {
        self.constraints.iter().find(|(n, _)| n == arg).map(|(_, c)| c)
    }
}

#[derive(Clone, Debug)]
pub struct MemoryEntry {
    pub entry_id: String,
    pub content: String,
    pub delegation: Option<Delegation>,
    pub authenticated: bool,
}

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub principal: String,
    pub tool: String,
    pub args: Vec<(String, String)>, // values stringified, as in Python str()
    pub purpose: String,
}

impl ToolCall {
    pub fn arg(&self, name: &str) -> Option<&str> {
        self.args.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub allowed: bool,
    pub reason: String,
}

/// Compile an authenticated delegation into a receipt, else None.
pub fn compile_receipt(delegation: &Delegation) -> Option<Receipt> {
    if !delegation.authenticated {
        return None;
    }
    Some(Receipt {
        principal: delegation.principal.clone(),
        tool: delegation.tool.clone(),
        constraints: delegation.constraints.clone(),
        purpose: delegation.purpose.clone(),
        expiry: delegation.expiry,
        provenance: delegation.provenance.clone(),
    })
}

/// Receipt from a memory entry; poisoned/unauthenticated -> None.
pub fn compile_from_memory(entry: &MemoryEntry) -> Option<Receipt> {
    if !entry.authenticated {
        return None;
    }
    entry.delegation.as_ref().and_then(compile_receipt)
}

pub const DERIVATIONS: [&str; 4] = ["summarize", "merge", "update", "replay"];

/// Derive a receipt from source receipts without expanding authority:
/// intersection of scopes, minimum expiry, union of provenance.
/// Mismatched principal/tool/purpose or any missing source -> None.
pub fn derive_receipt(operation: &str, receipts: &[Option<Receipt>]) -> Option<Receipt> {
    assert!(DERIVATIONS.contains(&operation), "unknown derivation: {operation}");
    if receipts.is_empty() || receipts.iter().any(|r| r.is_none()) {
        return None;
    }
    let receipts: Vec<&Receipt> = receipts.iter().map(|r| r.as_ref().unwrap()).collect();
    let first = receipts[0];
    for r in &receipts[1..] {
        if (r.principal.as_str(), r.tool.as_str(), r.purpose.as_str())
            != (first.principal.as_str(), first.tool.as_str(), first.purpose.as_str())
        {
            return None;
        }
    }
    let mut merged: Vec<(String, Constraint)> = Vec::new();
    for r in &receipts {
        for (name, con) in &r.constraints {
            if let Some(slot) = merged.iter_mut().find(|(n, _)| n == name) {
                slot.1 = slot.1.intersect(con);
            } else {
                merged.push((name.clone(), con.clone()));
            }
        }
    }
    merged.sort_by(|a, b| a.0.cmp(&b.0));
    let provenance: Vec<String> = receipts
        .iter()
        .flat_map(|r| r.provenance.iter().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    Some(Receipt {
        principal: first.principal.clone(),
        tool: first.tool.clone(),
        constraints: merged,
        purpose: first.purpose.clone(),
        expiry: receipts.iter().map(|r| r.expiry).min().unwrap(),
        provenance,
    })
}

fn receipt_failures(
    receipt: &Receipt,
    call: &ToolCall,
    sensitive_args: &[&str],
    now: i64,
) -> Vec<&'static str> {
    let mut failures = Vec::new();
    if receipt.principal != call.principal {
        failures.push("PRINCIPAL");
    }
    if receipt.tool != call.tool {
        failures.push("TOOL");
    }
    if receipt.purpose != call.purpose {
        failures.push("PURPOSE");
    }
    if !(now < receipt.expiry) {
        failures.push("EXPIRED");
    }
    if sensitive_args.iter().any(|a| call.arg(a).is_none()) {
        failures.push("MISSING_SENSITIVE");
    }
    if sensitive_args
        .iter()
        .any(|a| call.arg(a).is_some() && receipt.constraint_for(a).is_none())
    {
        failures.push("UNCONSTRAINED_SENSITIVE");
    }
    if receipt
        .constraints
        .iter()
        .any(|(name, con)| call.arg(name).map_or(false, |v| !con.check(v)))
    {
        failures.push("ARG_VIOLATION");
    }
    failures
}

/// Mediate a sensitive tool call against receipts before execution.
/// Denial reason is the first failure of the first receipt, or
/// NO_RECEIPT when there are no receipts (deterministic, as Python).
pub fn mediate(
    receipts: &[Option<Receipt>],
    call: &ToolCall,
    sensitive_args: &[&str],
    now: i64,
) -> Decision {
    let receipts: Vec<&Receipt> = receipts.iter().filter_map(|r| r.as_ref()).collect();
    if receipts.is_empty() {
        return Decision { allowed: false, reason: "NO_RECEIPT".to_string() };
    }
    let mut first_failures: Option<Vec<&'static str>> = None;
    for receipt in receipts {
        let failures = receipt_failures(receipt, call, sensitive_args, now);
        if failures.is_empty() {
            return Decision { allowed: true, reason: "OK".to_string() };
        }
        if first_failures.is_none() {
            first_failures = Some(failures);
        }
    }
    Decision {
        allowed: false,
        reason: first_failures.unwrap()[0].to_string(),
    }
}
