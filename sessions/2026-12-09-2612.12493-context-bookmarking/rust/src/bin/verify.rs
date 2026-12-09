//! Verify binary mirroring the Python experiment's assertions:
//!  1. Python-vs-Rust parity sweep over parity_cases.txt (eviction
//!     order, pointer ids, active chars, recovered-content SHA-256).
//!  2. Internal seeded long-horizon suite (same structure as Python:
//!     pinned + ephemeral one-shot codes over a 4x2 topic/attr grid +
//!     redundant repeats + summarizable logs + distractors) at tight
//!     and generous budgets for CB / irrecoverable / approx arms.
//! Usage: verify [parity_cases.txt]   (default: ./parity_cases.txt,
//! then ../parity_cases.txt)

use context_bookmarking_rs::{sha256_hex, tfidf_top1, BoundedContext, Mode, Rng};
use std::collections::BTreeMap;

fn parity(path: &str) -> (usize, usize) {
    let text = std::fs::read_to_string(path).expect("read parity cases");
    let mut lines = text.lines().peekable();
    let (mut cases, mut mismatches) = (0usize, 0usize);
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        let head: Vec<&str> = line.split('\t').collect();
        assert_eq!(head[0], "CASE", "bad parity line: {line}");
        let budget: usize = head[1].parse().unwrap();
        let n: usize = head[2].parse().unwrap();
        let mut ctx = BoundedContext::new(budget, Mode::Cb);
        let mut obs = Vec::new();
        for _ in 0..n {
            let item = lines.next().expect("ITEM line");
            let parts: Vec<&str> = item.splitn(4, '\t').collect();
            assert_eq!(parts[0], "ITEM");
            obs.push(ctx.add(parts[3], parts[1], parts[2] == "1"));
        }
        let expect = lines.next().expect("EXPECT line");
        let parts: Vec<&str> = expect.split('\t').collect();
        assert_eq!(parts[0], "EXPECT");
        let parse_csv = |s: &str| -> Vec<String> {
            if s == "-" { Vec::new() } else { s.split(',').map(|x| x.to_string()).collect() }
        };
        let exp_order: Vec<usize> = parse_csv(parts[1]).iter().map(|s| s.parse().unwrap()).collect();
        let exp_pointers = parse_csv(parts[2]);
        let exp_active: usize = parts[3].parse().unwrap();
        let exp_recovered = parse_csv(parts[4]);
        let got_pointers: Vec<String> =
            ctx.eviction_order.iter().map(|i| obs[*i].pointer.clone()).collect();
        let evicted = ctx.eviction_order.clone();
        let got_recovered: Vec<String> = evicted
            .iter()
            .map(|i| sha256_hex(ctx.load(&obs[*i].pointer).unwrap().as_bytes())[..16].to_string())
            .collect();
        cases += 1;
        if ctx.eviction_order != exp_order
            || got_pointers != exp_pointers
            || ctx.active_chars() != exp_active
            || got_recovered != exp_recovered
        {
            mismatches += 1;
            eprintln!("parity mismatch case {cases}: order {:?} vs {:?}, active {} vs {}",
                      ctx.eviction_order, exp_order, ctx.active_chars(), exp_active);
        }
    }
    (cases, mismatches)
}

fn suite(seed: u64, budget: usize, mode: Mode) -> (f64, usize, bool, bool) {
    let topics = ["blue-door", "red-gate", "north-vault", "east-archive"];
    let attrs = ["access", "override"];
    let filler = [
        "Status check: all routine systems nominal, no action required at this time.",
        "Reminder: the weekly maintenance window opens after the evening shift ends.",
        "Notice: corridor lighting inspection completed with no faults found today.",
        "Update: the shared calendar has been synchronized for the coming week.",
    ];
    let words = ["marble", "cedar", "harbor", "velvet", "copper", "willow", "granite", "saffron"];
    let mut rng = Rng(seed | 1);
    let mut body: Vec<(String, String)> = Vec::new();
    let mut facts: Vec<(String, String, String)> = Vec::new(); // content, query, code
    for i in 0..40 {
        let topic = topics[rng.below(4)];
        let attr = attrs[rng.below(2)];
        let code = format!("AB{:04}", 3000 + i * 7 + rng.below(7));
        let content = format!(
            "Ephemeral note: {topic} {attr} code is {code}; shown once, cannot be re-obtained."
        );
        facts.push((content.clone(), format!("ephemeral note {topic} {attr} code"), code));
        body.push((content, format!("{}{}", &topic[..1], &attr[..1])));
    }
    for i in 0..20 {
        body.push((filler[i % 4].to_string(), "rd".to_string()));
    }
    for i in 0..15 {
        body.push((
            format!("{}checkpoint {} done.", "log line routine heartbeat ok; ".repeat(8), words[i % 8]),
            "lg".to_string(),
        ));
    }
    for i in 0..25 {
        body.push((
            format!(
                "Field report {i}: the {} survey recorded {} units near sector {}{} during routine inspection round {i}.",
                words[i % 8], 100 + (i * 37) % 900, (b'A' + (i % 8) as u8) as char, i % 9
            ),
            "ds".to_string(),
        ));
    }
    // Fisher-Yates shuffle
    for i in (1..body.len()).rev() {
        let j = rng.below(i + 1);
        body.swap(i, j);
    }
    let mut ctx = BoundedContext::new(budget, mode);
    ctx.add("PINNED INSTRUCTION: answer recall queries exactly; never invent a code.", "pn", true);
    let mut pos: BTreeMap<String, usize> = BTreeMap::new();
    for (content, tag) in &body {
        let o = ctx.add(content, tag, false);
        pos.insert(content.clone(), o.index);
    }
    let mut correct = 0usize;
    for (content, query, code) in &facts {
        let idx = pos[content];
        let hit = if let Some(o) = ctx.retained.get(&idx) {
            o.content.contains(code.as_str())
        } else {
            match mode {
                Mode::Cb => {
                    let stub = ctx.stubs[&idx].clone();
                    let pointer = stub[1..].split(':').next().unwrap().to_string();
                    ctx.load(&pointer).map(|c| c.contains(code.as_str())).unwrap_or(false)
                }
                Mode::Irrecoverable => ctx.stubs[&idx].contains(code.as_str()),
                Mode::Approx => {
                    let docs: BTreeMap<usize, String> = ctx
                        .store
                        .iter()
                        .map(|(k, v)| (k.parse::<usize>().unwrap(), v.clone()))
                        .collect();
                    tfidf_top1(query, &docs)
                        .map(|t| docs[&t].contains(code.as_str()))
                        .unwrap_or(false)
                }
            }
        };
        correct += hit as usize;
    }
    (
        correct as f64 / facts.len() as f64,
        ctx.active_chars(),
        ctx.active_chars() <= budget,
        ctx.cascade_ok(),
    )
}

fn main() {
    let arg = std::env::args().nth(1);
    let path = match arg {
        Some(p) => p,
        None if std::path::Path::new("parity_cases.txt").exists() => "parity_cases.txt".into(),
        None => "../parity_cases.txt".into(),
    };
    let (cases, mismatches) = parity(&path);
    println!("parity: {cases} cases, {mismatches} mismatches");
    assert_eq!(mismatches, 0, "parity sweep must have 0 mismatches");
    assert!(cases >= 300);

    for budget in [2400usize, 3200, 4200, 6000, 10000] {
        let mut acc = [0.0f64; 3];
        for seed in 0..20u64 {
            for (i, mode) in [Mode::Cb, Mode::Irrecoverable, Mode::Approx].iter().enumerate() {
                let (a, _active, compliant, cascade) = suite(1000 + seed, budget, *mode);
                assert!(compliant, "budget {budget} mode {mode:?} non-compliant");
                assert!(cascade, "budget {budget} mode {mode:?} cascade violated");
                acc[i] += a / 20.0;
            }
        }
        println!(
            "budget {budget}: CB {:.4} irrec {:.4} approx {:.4}",
            acc[0], acc[1], acc[2]
        );
        assert!(acc[0] >= 0.99, "CB accuracy below 0.99 at budget {budget}");
        if budget == 2400 {
            assert!(acc[0] - acc[1] >= 0.30, "tight gap vs irrecoverable");
            assert!(acc[0] - acc[2] >= 0.20, "tight gap vs approx");
        }
    }
    println!("VERIFY PASS");
}
