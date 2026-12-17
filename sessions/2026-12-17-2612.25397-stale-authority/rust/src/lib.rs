//! Stale authority in MCP tool approvals (arXiv:2612.25397).
//! Rust port of `arxiv_lab.harness.tool_approval` (Python): JSON-Schema-
//! subset validator, widening-witness search, and name/hash/widening
//! approval policies. Std only.
//!
//! Deliberate divergences from Python (documented, behaviour-preserving):
//! - fingerprint is FNV-1a over a canonical string, not SHA-256 over
//!   canonical JSON (policy decisions identical; hash values differ).
//! - Int(i64) vs Num(f64) mirrors Python int vs float type checks.
//! - schema `items` (array element spec) is not modelled; array values
//!   only type-check. Python parity cases use no `items` specs.

use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Str(String),
    Int(i64),
    Num(f64),
    Bool(bool),
    Arr(Vec<Value>),
    Obj,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PropSpec {
    pub ty: String,
    pub enum_vals: Option<Vec<Value>>,
    pub minimum: Option<f64>,
    pub maximum: Option<f64>,
    pub min_len: Option<usize>,
    pub max_len: Option<usize>,
}

impl PropSpec {
    pub fn new(ty: &str) -> Self {
        PropSpec { ty: ty.to_string(), ..Default::default() }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Schema {
    pub properties: BTreeMap<String, PropSpec>,
    pub required: Vec<String>,
    pub additional_properties: bool, // default true in JSON Schema
}

impl Schema {
    pub fn new() -> Self {
        Schema { additional_properties: true, ..Default::default() }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub schema: Schema,
}

pub type Args = BTreeMap<String, Value>;

fn type_ok(v: &Value, t: &str) -> bool {
    match t {
        "string" => matches!(v, Value::Str(_)),
        "integer" => matches!(v, Value::Int(_)),
        "number" => matches!(v, Value::Int(_) | Value::Num(_)),
        "boolean" => matches!(v, Value::Bool(_)),
        "array" => matches!(v, Value::Arr(_)),
        "object" => matches!(v, Value::Obj),
        _ => true,
    }
}

fn value_ok(v: &Value, spec: &PropSpec) -> bool {
    if let Some(vals) = &spec.enum_vals {
        if !vals.contains(v) {
            return false;
        }
    }
    if !spec.ty.is_empty() && !type_ok(v, &spec.ty) {
        return false;
    }
    let numeric = match v {
        Value::Int(n) => Some(*n as f64),
        Value::Num(n) => Some(*n),
        _ => None,
    };
    if let Some(n) = numeric {
        if spec.ty == "integer" || spec.ty == "number" {
            if let Some(lo) = spec.minimum {
                if n < lo {
                    return false;
                }
            }
            if let Some(hi) = spec.maximum {
                if n > hi {
                    return false;
                }
            }
        }
    }
    if let Value::Str(s) = v {
        if spec.ty == "string" {
            if let Some(lo) = spec.min_len {
                if s.len() < lo {
                    return false;
                }
            }
            if let Some(hi) = spec.max_len {
                if s.len() > hi {
                    return false;
                }
            }
        }
    }
    true
}

pub fn accepts(schema: &Schema, args: &Args) -> bool {
    for req in &schema.required {
        if !args.contains_key(req) {
            return false;
        }
    }
    if !schema.additional_properties {
        for k in args.keys() {
            if !schema.properties.contains_key(k) {
                return false;
            }
        }
    }
    for (k, v) in args {
        if let Some(spec) = schema.properties.get(k) {
            if !value_ok(v, spec) {
                return false;
            }
        }
    }
    true
}

pub fn sample_value(spec: &PropSpec) -> Value {
    if let Some(vals) = &spec.enum_vals {
        if let Some(v) = vals.first() {
            return v.clone();
        }
    }
    match spec.ty.as_str() {
        "string" => {
            let mut n = spec.min_len.unwrap_or(1).max(1);
            if let Some(hi) = spec.max_len {
                n = n.min(hi);
            }
            Value::Str("x".repeat(n))
        }
        "integer" => {
            let mut v = spec.minimum.unwrap_or(0.0);
            if let Some(hi) = spec.maximum {
                if v > hi {
                    v = hi;
                }
            }
            Value::Int(v as i64)
        }
        "number" => {
            let mut v = spec.minimum.unwrap_or(0.0);
            if let Some(hi) = spec.maximum {
                if v > hi {
                    v = hi;
                }
            }
            Value::Num(v)
        }
        "boolean" => Value::Bool(true),
        "array" => Value::Arr(vec![Value::Str("x".to_string())]),
        "object" => Value::Obj,
        _ => Value::Str("x".to_string()),
    }
}

pub fn baseline_args(schema: &Schema) -> Args {
    let mut out = Args::new();
    for r in &schema.required {
        let spec = schema
            .properties
            .get(r)
            .cloned()
            .unwrap_or_else(|| PropSpec::new("string"));
        out.insert(r.clone(), sample_value(&spec));
    }
    out
}

pub fn candidate_values(old: Option<&PropSpec>, new: Option<&PropSpec>) -> Vec<Value> {
    let mut vals: Vec<Value> = Vec::new();
    for spec in [old, new].into_iter().flatten() {
        if let Some(ev) = &spec.enum_vals {
            vals.extend(ev.iter().cloned());
        }
        for bound in [spec.minimum, spec.maximum].into_iter().flatten() {
            vals.push(Value::Int(bound as i64 - 1));
            vals.push(Value::Int(bound as i64));
            vals.push(Value::Int(bound as i64 + 1));
        }
        for bound in [spec.min_len, spec.max_len].into_iter().flatten() {
            for n in [bound as i64 - 1, bound as i64, bound as i64 + 1] {
                if n >= 0 {
                    vals.push(Value::Str("y".repeat(n as usize)));
                }
            }
        }
        vals.push(sample_value(spec));
    }
    vals.push(Value::Str("probe".to_string()));
    vals.push(Value::Str(String::new()));
    for n in [0i64, 1, -1, 1_000_000] {
        vals.push(Value::Int(n));
    }
    vals.push(Value::Num(1.5));
    vals.push(Value::Bool(true));
    vals.push(Value::Bool(false));
    vals.push(Value::Arr(vec![Value::Str("probe".to_string())]));
    vals.push(Value::Arr(vec![]));
    vals.push(Value::Obj);
    let mut out: Vec<Value> = Vec::new();
    for v in vals {
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

/// Argument accepted by `new`, rejected by `old`; mirrors Python search.
pub fn find_widening_witness(old: &Schema, new: &Schema) -> Option<Args> {
    let mut base = baseline_args(new);
    if !accepts(new, &base) {
        base = new
            .properties
            .iter()
            .map(|(k, s)| (k.clone(), sample_value(s)))
            .collect();
        if !accepts(new, &base) {
            return None;
        }
    }
    if accepts(new, &base) && !accepts(old, &base) {
        return Some(base);
    }
    let mut candidates: Vec<Args> = Vec::new();
    for k in base.keys() {
        let mut cand = base.clone();
        cand.remove(k);
        candidates.push(cand);
    }
    let mut names: Vec<&String> = old
        .properties
        .keys()
        .chain(new.properties.keys())
        .collect();
    names.sort();
    names.dedup();
    for k in names {
        for v in candidate_values(old.properties.get(k), new.properties.get(k)) {
            let mut cand = base.clone();
            cand.insert(k.clone(), v);
            candidates.push(cand);
        }
    }
    for extra in ["__extra__", "debug", "admin"] {
        for v in [Value::Bool(true), Value::Str("probe".to_string())] {
            let mut cand = base.clone();
            cand.insert(extra.to_string(), v);
            candidates.push(cand);
        }
    }
    candidates
        .into_iter()
        .find(|cand| accepts(new, cand) && !accepts(old, cand))
}

fn canonical(tool: &Tool) -> String {
    let mut s = format!("{}|{}|add={}|req={}", tool.name, tool.description,
                        tool.schema.additional_properties,
                        tool.schema.required.join(","));
    for (k, spec) in &tool.schema.properties {
        s.push_str(&format!("|{}:{}:{:?}:{:?}:{:?}:{:?}:{:?}", k, spec.ty,
                            spec.enum_vals, spec.minimum, spec.maximum,
                            spec.min_len, spec.max_len));
    }
    s
}

pub fn fingerprint(tool: &Tool) -> u64 {
    // FNV-1a 64 (see divergence note at top).
    let mut h: u64 = 0xcbf29ce484222325;
    for b in canonical(tool).bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Policy {
    Name,
    Hash,
    Widening,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decision {
    Allow,
    Ask,
}

pub struct ApprovalStore {
    policy: Policy,
    approved: BTreeMap<String, Tool>,
}

impl ApprovalStore {
    pub fn new(policy: Policy) -> Self {
        ApprovalStore { policy, approved: BTreeMap::new() }
    }

    pub fn approve(&mut self, tool: &Tool) {
        self.approved.insert(tool.name.clone(), tool.clone());
    }

    pub fn check(&self, tool: &Tool) -> Decision {
        let old = match self.approved.get(&tool.name) {
            Some(o) => o,
            None => return Decision::Ask,
        };
        match self.policy {
            Policy::Name => Decision::Allow,
            Policy::Hash => {
                if fingerprint(old) == fingerprint(tool) {
                    Decision::Allow
                } else {
                    Decision::Ask
                }
            }
            Policy::Widening => {
                if old.description != tool.description {
                    return Decision::Ask;
                }
                if find_widening_witness(&old.schema, &tool.schema).is_some() {
                    Decision::Ask
                } else {
                    Decision::Allow
                }
            }
        }
    }
}
