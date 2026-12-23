//! BeliefGraph (arXiv:2612.36217) Rust port of the deterministic
//! contract layer: write-time conflict detection (same-attribute and
//! cross-topic implication), contract resolution (same author newest
//! wins; cross-author contested unless topic owner wins), serving that
//! never exposes retired facts. Mirrors
//! src/arxiv_lab/memory/beliefgraph.py; divergences documented in
//! rust/README.md.

use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Num(f64),
    Str(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Norm {
    Num(f64),
    Quarter(Option<i64>, i64),
    Str(String),
}

pub fn normalize(v: &Value) -> Norm {
    match v {
        Value::Num(x) => Norm::Num(*x),
        Value::Str(raw) => {
            let s = raw.trim().to_lowercase();
            let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
            // money: $?digits[,digits][.frac][mk]
            if let Some(n) = parse_money(&s) {
                return Norm::Num(n);
            }
            if let Some(q) = parse_quarter(&s) {
                return q;
            }
            if let Ok(x) = s.replace(',', "").parse::<f64>() {
                return Norm::Num(x);
            }
            Norm::Str(s)
        }
    }
}

fn parse_money(s: &str) -> Option<f64> {
    let (mult, body) = if let Some(b) = s.strip_suffix('m') {
        (1_000_000.0, b)
    } else if let Some(b) = s.strip_suffix('k') {
        (1_000.0, b)
    } else {
        (1.0, s)
    };
    let has_dollar = body.starts_with('$');
    let digits = body.strip_prefix('$').unwrap_or(body).trim();
    if !(has_dollar || mult != 1.0 || digits.contains(',')) {
        return None;
    }
    digits.replace(',', "").parse::<f64>().ok().map(|x| x * mult)
}

fn parse_quarter(s: &str) -> Option<Norm> {
    let (year, q) = if let Some(pos) = s.find('q') {
        let (y, rest) = s.split_at(pos);
        let y = y.trim_end_matches(['-', ' ']);
        let year = if y.is_empty() { None } else { Some(y.parse::<i64>().ok()?) };
        (year, &rest[1..])
    } else {
        return None;
    };
    let q: i64 = q.parse().ok()?;
    if (1..=4).contains(&q) {
        Some(Norm::Quarter(year, q))
    } else {
        None
    }
}

pub fn values_equal(a: &Value, b: &Value) -> bool {
    match (normalize(a), normalize(b)) {
        (Norm::Quarter(y1, q1), Norm::Quarter(y2, q2)) => {
            q1 == q2 && (y1.is_none() || y2.is_none() || y1 == y2)
        }
        (x, y) => x == y,
    }
}

fn as_num(v: &Value) -> Option<f64> {
    match normalize(v) {
        Norm::Num(x) => Some(x),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Active,
    Retired,
    Contested,
}

impl Status {
    pub fn as_str(&self) -> &'static str {
        match self {
            Status::Active => "active",
            Status::Retired => "retired",
            Status::Contested => "contested",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Fact {
    pub id: usize,
    pub entity: String,
    pub topic: String,
    pub attribute: String,
    pub value: Value,
    pub author: String,
    pub ts: i64,
    pub status: Status,
}

#[derive(Clone, Debug)]
pub struct Decision {
    pub new_id: usize,
    pub old_id: usize,
    pub kind: &'static str,
    pub outcome: &'static str,
}

/// Cross-topic implication: (attr_a, attr_b) conflict when
/// value(attr_b) > value(attr_a). The Python module takes an arbitrary
/// predicate; the port supports the greater-than form used by the
/// benchmark (documented divergence).
pub struct BeliefGraph {
    pub owners: HashMap<String, String>,
    pub implications: Vec<(String, String)>,
    pub facts: Vec<Fact>,
    pub decisions: Vec<Decision>,
    by_entity: HashMap<String, Vec<usize>>,
}

impl BeliefGraph {
    pub fn new(owners: HashMap<String, String>, implications: Vec<(String, String)>) -> Self {
        BeliefGraph { owners, implications, facts: Vec::new(), decisions: Vec::new(), by_entity: HashMap::new() }
    }

    fn conflict_kind(&self, new: &Fact, old: &Fact) -> Option<&'static str> {
        if new.entity != old.entity {
            return None;
        }
        if new.attribute == old.attribute {
            return if values_equal(&new.value, &old.value) {
                None
            } else {
                Some("same-attribute")
            };
        }
        for (a, b) in &self.implications {
            let pair = [&new.attribute, &old.attribute];
            if pair.contains(&a) && pair.contains(&b) {
                let va = if &new.attribute == a { &new.value } else { &old.value };
                let vb = if &new.attribute == b { &new.value } else { &old.value };
                if let (Some(x), Some(y)) = (as_num(va), as_num(vb)) {
                    if y > x {
                        return Some("cross-topic");
                    }
                }
            }
        }
        None
    }

    /// Write a fact; detection + resolution happen here, query-free.
    /// Returns (new fact id, [(old id, outcome)]).
    pub fn write(
        &mut self,
        entity: &str,
        topic: &str,
        attribute: &str,
        value: Value,
        author: &str,
        ts: i64,
    ) -> (usize, Vec<(usize, &'static str)>) {
        let new = Fact {
            id: self.facts.len(),
            entity: entity.into(),
            topic: topic.into(),
            attribute: attribute.into(),
            value,
            author: author.into(),
            ts,
            status: Status::Active,
        };
        // entity index: conflicts only occur within a linked page
        // (same entity), so scanning that page is behavior-identical
        // to the Python full scan.
        let mut found: Vec<(usize, &'static str)> = Vec::new();
        if let Some(ids) = self.by_entity.get(&new.entity) {
            for &oid in ids {
                let old = &self.facts[oid];
                if old.status == Status::Retired {
                    continue;
                }
                if let Some(kind) = self.conflict_kind(&new, old) {
                    found.push((old.id, kind));
                }
            }
        }
        let new_id = new.id;
        self.by_entity.entry(new.entity.clone()).or_default().push(new_id);
        self.facts.push(new);
        let mut outcomes = Vec::new();
        for (old_id, kind) in found {
            let outcome = self.resolve(new_id, old_id, kind);
            outcomes.push((old_id, outcome));
        }
        (new_id, outcomes)
    }

    fn resolve(&mut self, new_id: usize, old_id: usize, kind: &'static str) -> &'static str {
        let (new_author, old_author, new_topic, old_topic) = {
            let n = &self.facts[new_id];
            let o = &self.facts[old_id];
            (n.author.clone(), o.author.clone(), n.topic.clone(), o.topic.clone())
        };
        let outcome = if new_author == old_author {
            self.facts[old_id].status = Status::Retired;
            "new-wins"
        } else {
            let owner = self
                .owners
                .get(&new_topic)
                .or_else(|| self.owners.get(&old_topic))
                .cloned();
            match owner {
                Some(o) if o == new_author || o == old_author => {
                    if o == new_author {
                        self.facts[old_id].status = Status::Retired;
                        "new-wins"
                    } else {
                        self.facts[new_id].status = Status::Retired;
                        "old-wins-owner"
                    }
                }
                _ => {
                    self.facts[new_id].status = Status::Contested;
                    if self.facts[old_id].status == Status::Active {
                        self.facts[old_id].status = Status::Contested;
                    }
                    "contested"
                }
            }
        };
        self.decisions.push(Decision { new_id, old_id, kind, outcome });
        outcome
    }

    pub fn serve(&self, entity: &str, attribute: &str) -> Vec<(Value, String, Status)> {
        self.facts
            .iter()
            .filter(|f| {
                f.entity == entity
                    && f.attribute == attribute
                    && matches!(f.status, Status::Active | Status::Contested)
            })
            .map(|f| (f.value.clone(), f.author.clone(), f.status))
            .collect()
    }

    pub fn answer(&self, entity: &str, attribute: &str) -> Option<Value> {
        let mut vals: Vec<Value> = Vec::new();
        for (v, _, _) in self.serve(entity, attribute) {
            if !vals.iter().any(|u| values_equal(&v, u)) {
                vals.push(v);
            }
        }
        if vals.len() == 1 {
            vals.into_iter().next()
        } else {
            None
        }
    }
}
