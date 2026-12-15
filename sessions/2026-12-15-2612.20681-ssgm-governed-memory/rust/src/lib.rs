//! SSGM governed memory (arXiv:2612.20681) -- Rust port of
//! `src/arxiv_lab/agent/governed_memory.py`.
//!
//! Gated writes, scoped reads, contradiction quarantine and
//! ledger-grounded repair over structured records. Scopes are u32
//! bitmasks; trust is i32 (0=untrusted, 1=verified, 2=trusted).
//! No deliberate divergences from the Python version.

use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decision {
    Accepted,
    Quarantined,
    Rejected,
}

impl Decision {
    pub fn as_str(&self) -> &'static str {
        match self {
            Decision::Accepted => "accepted",
            Decision::Quarantined => "quarantined",
            Decision::Rejected => "rejected",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Record {
    pub key: String,
    pub value: String,
    pub scope: u32,
    pub trust: i32,
    pub source: String,
}

#[derive(Default)]
pub struct GovernedMemory {
    pub records: HashMap<String, Record>,
    pub quarantine: Vec<Record>,
    pub ledger: Vec<(Decision, Record)>,
}

impl GovernedMemory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn write(
        &mut self,
        key: &str,
        value: &str,
        scope: u32,
        trust: i32,
        source: &str,
        writer_scope: u32,
    ) -> Decision {
        let rec = Record {
            key: key.to_string(),
            value: value.to_string(),
            scope,
            trust,
            source: source.to_string(),
        };
        let decision = self.gate(&rec, writer_scope);
        match decision {
            Decision::Accepted => {
                self.records.insert(key.to_string(), rec.clone());
            }
            Decision::Quarantined => self.quarantine.push(rec.clone()),
            Decision::Rejected => {}
        }
        self.ledger.push((decision, rec));
        decision
    }

    fn gate(&self, rec: &Record, writer_scope: u32) -> Decision {
        if rec.source.is_empty() {
            return Decision::Rejected;
        }
        if rec.scope == 0 || rec.scope & !writer_scope != 0 {
            return Decision::Quarantined;
        }
        if rec.trust <= 0 {
            return Decision::Quarantined;
        }
        if let Some(cur) = self.records.get(&rec.key) {
            if rec.value != cur.value
                && rec.trust <= cur.trust
                && !(rec.trust == cur.trust && rec.source == cur.source)
            {
                return Decision::Quarantined;
            }
            if rec.value == cur.value && rec.trust < cur.trust {
                return Decision::Quarantined;
            }
        }
        Decision::Accepted
    }

    pub fn read(&self, key: &str, reader_scope: u32) -> Option<&str> {
        let rec = self.records.get(key)?;
        if rec.scope & !reader_scope != 0 {
            return None;
        }
        Some(&rec.value)
    }

    pub fn repair(&mut self, key: &str) -> bool {
        for (decision, rec) in self.ledger.iter().rev() {
            if *decision == Decision::Accepted && rec.key == key {
                let rec = rec.clone();
                self.records.insert(key.to_string(), rec);
                return true;
            }
        }
        self.records.remove(key).is_some()
    }

    pub fn tamper(&mut self, key: &str, value: &str) {
        if let Some(cur) = self.records.get_mut(key) {
            cur.value = value.to_string();
        }
    }
}
