//! verify: mirrors the Python experiment benchmark counts.
//! parity: stdin protocol for the Python-vs-Rust sweep.
//!   W entity topic attr <n:num|s:str> author ts
//!   S entity attr        -> "entity attr value author status" per served fact
//!   D                    -> "decision new old kind outcome" per decision
use beliefgraph::{values_equal, BeliefGraph, Status, Value};
use std::collections::HashMap;
use std::io::Read;

fn bench_graph() -> BeliefGraph {
    let mut owners = HashMap::new();
    owners.insert("finance".to_string(), "alice".to_string());
    BeliefGraph::new(owners, vec![("budget_cap".into(), "vendor_cost".into())])
}

fn s(v: &str) -> Value { Value::Str(v.into()) }
fn n(v: f64) -> Value { Value::Num(v) }

fn verify() {
    let mut bg = bench_graph();
    let mut ts = 0i64;
    let mut tick = || { ts += 1; ts };
    let (mut sd, mut sr, mut cd, mut cr, mut contested, mut owner, mut fp, mut recall) =
        (0, 0, 0, 0, 0, 0, 0, 0);
    let attrs: Vec<(&str, Vec<Value>)> = vec![
        ("deadline", vec![s("2026-Q3"), s("2026-Q4"), s("2027-Q1"), s("Q2")]),
        ("status", vec![s("green"), s("amber"), s("red")]),
        ("headcount", vec![n(4.0), n(6.0), n(8.0), n(12.0)]),
        ("budget_cap", vec![s("$1.2M"), s("$800k"), n(1500000.0), s("$2M")]),
    ];
    let mut ordinary = Vec::new();
    for i in 0..90 {
        let (attr, vals) = &attrs[i % 4];
        let v = vals[i % vals.len()].clone();
        bg.write(&format!("ordinary-{i}"), "ops", attr, v.clone(), "alice", tick());
        ordinary.push((format!("ordinary-{i}"), *attr, v));
    }
    for i in 0..30 {
        let (attr, vals) = &attrs[i % 3];
        let old = vals[i % vals.len()].clone();
        let mut new = vals[(i + 1) % vals.len()].clone();
        if values_equal(&old, &new) { new = vals[(i + 2) % vals.len()].clone(); }
        bg.write(&format!("single-{i}"), "ops", attr, old, "alice", tick());
        let (_, hits) = bg.write(&format!("single-{i}"), "ops", attr, new.clone(), "alice", tick());
        if !hits.is_empty() { sd += 1; }
        let served = bg.serve(&format!("single-{i}"), attr);
        if served.len() == 1 && values_equal(&served[0].0, &new) { sr += 1; }
    }
    for i in 0..30 {
        let owner_case = i < 15;
        let (topic, attr, v1, v2) = if owner_case {
            ("finance", "budget_cap", s("$1.2M"), s("$900k"))
        } else {
            ("ops", "status", s("green"), s("red"))
        };
        bg.write(&format!("cross-{i}"), topic, attr, v1.clone(), "alice", tick());
        bg.write(&format!("cross-{i}"), topic, attr, v2, "bob", tick());
        let served = bg.serve(&format!("cross-{i}"), attr);
        if owner_case {
            if served.len() == 1 && values_equal(&served[0].0, &v1) { owner += 1; }
        } else if served.len() == 2 && served.iter().all(|x| x.2 == Status::Contested) {
            contested += 1;
        }
    }
    for i in 0..30 {
        bg.write(&format!("xtopic-{i}"), "finance", "budget_cap", s("$1.2M"), "alice", tick());
        bg.write(&format!("xtopic-{i}"), "procurement", "vendor_cost", n(900000.0), "bob", tick());
        let (nid, _) = bg.write(&format!("xtopic-{i}"), "finance", "budget_cap", s("$800k"), "alice", tick());
        if bg.decisions.iter().any(|d| d.new_id == nid && d.kind == "cross-topic") { cd += 1; }
        if bg.serve(&format!("xtopic-{i}"), "vendor_cost").is_empty() { cr += 1; }
    }
    for i in 0..30 {
        let hits = match i % 3 {
            0 => {
                bg.write(&format!("nc-{i}"), "finance", "budget_cap", s("$1.2M"), "alice", tick());
                bg.write(&format!("nc-{i}"), "finance", "budget_cap", n(1200000.0), "bob", tick()).1
            }
            1 => {
                bg.write(&format!("nc-{i}a"), "ops", "status", s("green"), "alice", tick());
                bg.write(&format!("nc-{i}b"), "ops", "status", s("red"), "bob", tick()).1
            }
            _ => {
                bg.write(&format!("nc-{i}"), "finance", "budget_cap", s("$1.2M"), "alice", tick());
                bg.write(&format!("nc-{i}"), "procurement", "vendor_cost", n(500000.0), "bob", tick()).1
            }
        };
        if !hits.is_empty() { fp += 1; }
    }
    for (ent, attr, v) in &ordinary {
        if let Some(a) = bg.answer(ent, attr) {
            if values_equal(&a, v) { recall += 1; }
        }
    }
    println!("single_detect={sd} single_repair={sr} cross_detect={cd} cross_repair={cr} contested_ok={contested} owner_ok={owner} fp={fp} recall={recall} decisions={}", bg.decisions.len());
    assert_eq!((sd, sr, cd, cr, contested, owner, fp, recall), (30, 30, 30, 30, 15, 15, 0, 90));
    // soak: 200k writes over 1000 entities, invariants hold
    let mut soak = bench_graph();
    for i in 0..200_000i64 {
        let ent = format!("e{}", i % 1000);
        let v = if (i / 1000) % 2 == 0 { s("green") } else { s("red") };
        soak.write(&ent, "ops", "status", v, if i % 3 == 0 { "alice" } else { "bob" }, i);
    }
    for e in 0..1000 {
        let served = soak.serve(&format!("e{e}"), "status");
        assert!(!served.is_empty());
        let mut distinct: Vec<String> = Vec::new();
        for (v, _, _) in &served {
            let k = format!("{v:?}");
            if !distinct.contains(&k) { distinct.push(k); }
        }
        assert!(distinct.len() <= 2, "only green/red ever written");
    }
    println!("soak_ok writes=200000 decisions={}", soak.decisions.len());
    println!("VERIFY PASS");
}

fn fmt_value(v: &Value) -> String {
    match v {
        Value::Num(x) => format!("n:{x}"),
        Value::Str(x) => format!("s:{x}"),
    }
}

fn parity() {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let mut bg = bench_graph();
    for line in input.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        match p.first().copied() {
            Some("W") => {
                let value = if let Some(x) = p[4].strip_prefix("n:") {
                    n(x.parse().unwrap())
                } else {
                    s(p[4].strip_prefix("s:").unwrap())
                };
                bg.write(p[1], p[2], p[3], value, p[5], p[6].parse().unwrap());
            }
            Some("S") => {
                for (v, author, status) in bg.serve(p[1], p[2]) {
                    println!("{} {} {} {} {}", p[1], p[2], fmt_value(&v), author, status.as_str());
                }
            }
            Some("D") => {
                for d in &bg.decisions {
                    println!("decision {} {} {} {}", d.new_id, d.old_id, d.kind, d.outcome);
                }
            }
            _ => {}
        }
    }
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("parity") => parity(),
        _ => verify(),
    }
}
