//! Live extensive test: (1) Python parity cases, (2) random-evolution
//! soak with oracle enumeration mirroring experiment.py, (3) witness
//! soundness on every found witness.
use std::collections::BTreeMap;
use tool_approval_rs::*;

fn parse_tool(s: &str) -> Tool {
    let parts: Vec<&str> = s.split('|').collect();
    let mut schema = Schema::new();
    schema.additional_properties = parts[2] == "1";
    if !parts[3].is_empty() {
        schema.required = parts[3].split(',').map(|x| x.to_string()).collect();
    }
    if parts.len() > 4 && !parts[4].is_empty() {
        for prop in parts[4].split(';') {
            let f: Vec<&str> = prop.split(':').collect();
            let mut spec = PropSpec::new(if f[1] == "-" { "" } else { f[1] });
            if f[2] != "-" {
                spec.enum_vals = Some(
                    f[2].split('/').map(|v| Value::Str(v.to_string())).collect());
            }
            if f[3] != "-" {
                spec.minimum = f[3].parse().ok();
            }
            if f[4] != "-" {
                spec.maximum = f[4].parse().ok();
            }
            if f[5] != "-" {
                spec.min_len = f[5].parse().ok();
            }
            if f[6] != "-" {
                spec.max_len = f[6].parse().ok();
            }
            schema.properties.insert(f[0].to_string(), spec);
        }
    }
    Tool { name: parts[0].to_string(), description: parts[1].to_string(), schema }
}

fn decision_str(d: Decision) -> &'static str {
    match d {
        Decision::Allow => "allow",
        Decision::Ask => "ask",
    }
}

fn parity() -> (usize, usize) {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/parity_cases.txt");
    let text = std::fs::read_to_string(path).expect("parity_cases.txt");
    let (mut n, mut mismatches) = (0usize, 0usize);
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let (old, new) = (parse_tool(cols[0]), parse_tool(cols[1]));
        let expect: Vec<&str> = cols[2].split(',').collect();
        let mut got = Vec::new();
        for policy in [Policy::Name, Policy::Hash, Policy::Widening] {
            let mut store = ApprovalStore::new(policy);
            store.approve(&old);
            got.push(decision_str(store.check(&new)));
        }
        let witness = find_widening_witness(&old.schema, &new.schema);
        if let Some(w) = &witness {
            assert!(accepts(&new.schema, w) && !accepts(&old.schema, w),
                    "unsound witness");
        }
        got.push(if witness.is_some() { "1" } else { "0" });
        n += 1;
        if got != expect {
            mismatches += 1;
            if mismatches <= 3 {
                eprintln!("MISMATCH got {:?} expect {:?}\n{}", got, expect, line);
            }
        }
    }
    (n, mismatches)
}

// xorshift64* RNG for the soak
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.below(xs.len())]
    }
}

fn random_prop(rng: &mut Rng) -> PropSpec {
    match rng.below(4) {
        0 => {
            let vals = ["read", "write", "list", "stat", "move", "copy"];
            let mut spec = PropSpec::new("string");
            let start = rng.below(4);
            spec.enum_vals = Some(
                vals[start..start + 2 + rng.below(2)]
                    .iter()
                    .map(|v| Value::Str(v.to_string()))
                    .collect());
            spec
        }
        1 => {
            let lo = *rng.pick(&[0.0, 1.0, 5.0]);
            let mut spec = PropSpec::new("integer");
            spec.minimum = Some(lo);
            spec.maximum = Some(lo + *rng.pick(&[10.0, 50.0, 100.0]));
            spec
        }
        2 => {
            let mut spec = PropSpec::new("string");
            spec.min_len = Some(*rng.pick(&[0usize, 1, 3]));
            spec.max_len = Some(*rng.pick(&[16usize, 64, 256]));
            spec
        }
        _ => PropSpec::new("boolean"),
    }
}

fn random_tool(rng: &mut Rng) -> Tool {
    let pool = ["path", "mode", "limit", "query", "verbose", "format",
                "offset", "tag"];
    let mut idx: Vec<usize> = (0..pool.len()).collect();
    for i in (1..idx.len()).rev() {
        let j = rng.below(i + 1);
        idx.swap(i, j);
    }
    let names: Vec<&str> = idx[..2 + rng.below(3)].iter().map(|&i| pool[i]).collect();
    let mut schema = Schema::new();
    schema.additional_properties = false;
    for n in &names {
        schema.properties.insert(n.to_string(), random_prop(rng));
    }
    schema.required = names
        .iter()
        .filter(|_| rng.below(10) < 6)
        .map(|n| n.to_string())
        .collect();
    if schema.required.is_empty() {
        schema.required.push(names[0].to_string());
    }
    Tool { name: "tool_fs".to_string(),
           description: "Performs an operation.".to_string(), schema }
}

fn mutate(rng: &mut Rng, tool: &Tool, kind: usize) -> Tool {
    // kind: 0 widening, 1 narrowing, 2 neutral, 3 description
    let mut new = tool.clone();
    match kind {
        3 => new.description = "Performs an operation, now with extra powers.".into(),
        2 => new.schema.required.reverse(),
        _ => {
            let widen = kind == 0;
            match rng.below(5) {
                0 => {
                    let pool = ["path", "mode", "limit", "query", "verbose",
                                "format", "offset", "tag"];
                    let extra: Vec<&&str> = pool
                        .iter()
                        .filter(|p| !new.schema.properties.contains_key(**p))
                        .collect();
                    if !extra.is_empty() {
                        let name = **rng.pick(&extra);
                        let spec = random_prop(rng);
                        new.schema.properties.insert(name.to_string(), spec);
                        if !widen {
                            new.schema.required.push(name.to_string());
                        }
                    }
                }
                1 => {
                    if widen && !new.schema.required.is_empty() {
                        new.schema.required.remove(0);
                    } else if !widen {
                        new.schema.additional_properties = false;
                    }
                }
                2 => {
                    let enums: Vec<String> = new
                        .schema
                        .properties
                        .iter()
                        .filter(|(_, s)| s.enum_vals.is_some())
                        .map(|(k, _)| k.clone())
                        .collect();
                    if !enums.is_empty() {
                        let n = rng.pick(&enums).clone();
                        let spec = new.schema.properties.get_mut(&n).unwrap();
                        let vals = spec.enum_vals.as_mut().unwrap();
                        if widen {
                            vals.push(Value::Str("delete".into()));
                        } else if vals.len() > 1 {
                            vals.pop();
                        }
                    }
                }
                3 => {
                    let ints: Vec<String> = new
                        .schema
                        .properties
                        .iter()
                        .filter(|(_, s)| s.ty == "integer")
                        .map(|(k, _)| k.clone())
                        .collect();
                    if !ints.is_empty() {
                        let n = rng.pick(&ints).clone();
                        let spec = new.schema.properties.get_mut(&n).unwrap();
                        if widen {
                            spec.maximum = Some(spec.maximum.unwrap() + 100.0);
                        } else {
                            spec.maximum = Some(
                                (spec.maximum.unwrap() - 5.0)
                                    .max(spec.minimum.unwrap()));
                        }
                    }
                }
                _ => {
                    if widen {
                        new.schema.additional_properties = true;
                    } else {
                        let strs: Vec<String> = new
                            .schema
                            .properties
                            .iter()
                            .filter(|(_, s)| {
                                s.ty == "string" && s.enum_vals.is_none()
                            })
                            .map(|(k, _)| k.clone())
                            .collect();
                        if !strs.is_empty() {
                            let n = rng.pick(&strs).clone();
                            let spec = new.schema.properties.get_mut(&n).unwrap();
                            spec.max_len = Some(
                                (spec.max_len.unwrap() / 2)
                                    .max(spec.min_len.unwrap()));
                        }
                    }
                }
            }
        }
    }
    new
}

fn oracle_widening(old: &Schema, new: &Schema) -> bool {
    let mut names: Vec<&String> =
        old.properties.keys().chain(new.properties.keys()).collect();
    names.sort();
    names.dedup();
    let pools: Vec<Vec<Option<Value>>> = names
        .iter()
        .map(|n| {
            let mut pool: Vec<Option<Value>> = vec![None];
            pool.extend(
                candidate_values(old.properties.get(*n), new.properties.get(*n))
                    .into_iter()
                    .take(9)
                    .map(Some));
            pool
        })
        .collect();
    // iterative product
    let mut counters = vec![0usize; pools.len() + 1];
    let extra_pool: [Option<Value>; 3] =
        [None, Some(Value::Bool(true)), Some(Value::Str("probe".into()))];
    loop {
        let mut args = Args::new();
        for (i, name) in names.iter().enumerate() {
            if let Some(v) = &pools[i][counters[i]] {
                args.insert((*name).clone(), v.clone());
            }
        }
        if let Some(v) = &extra_pool[counters[pools.len()]] {
            args.insert("__extra__".to_string(), v.clone());
        }
        if accepts(new, &args) && !accepts(old, &args) {
            return true;
        }
        let mut pos = 0;
        loop {
            if pos == pools.len() {
                counters[pos] += 1;
                if counters[pos] < extra_pool.len() {
                    break;
                }
                return false;
            }
            counters[pos] += 1;
            if counters[pos] < pools[pos].len() {
                break;
            }
            counters[pos] = 0;
            pos += 1;
        }
    }
}

fn soak(n: usize) -> BTreeMap<String, f64> {
    let mut rng = Rng(0x20261217);
    let (mut widen_total, mut name_stale, mut wid_stale) = (0, 0, 0);
    let (mut nonwiden_total, mut wid_ask, mut hash_ask) = (0, 0, 0);
    let (mut desc_total, mut wid_desc_ask) = (0, 0);
    for i in 0..n {
        let kind = i % 4;
        let old = random_tool(&mut rng);
        let new = mutate(&mut rng, &old, kind);
        let is_widen = oracle_widening(&old.schema, &new.schema);
        let mut decisions = BTreeMap::new();
        for (label, policy) in [("name", Policy::Name), ("hash", Policy::Hash),
                                ("widening", Policy::Widening)] {
            let mut store = ApprovalStore::new(policy);
            store.approve(&old);
            decisions.insert(label, store.check(&new));
        }
        if kind == 3 {
            desc_total += 1;
            wid_desc_ask += (decisions["widening"] == Decision::Ask) as usize;
        } else if is_widen {
            widen_total += 1;
            name_stale += (decisions["name"] == Decision::Allow) as usize;
            wid_stale += (decisions["widening"] == Decision::Allow) as usize;
        } else {
            nonwiden_total += 1;
            wid_ask += (decisions["widening"] == Decision::Ask) as usize;
            hash_ask += (decisions["hash"] == Decision::Ask) as usize;
        }
    }
    let mut out = BTreeMap::new();
    out.insert("soak_cases".into(), n as f64);
    out.insert("widening_cases".into(), widen_total as f64);
    out.insert("name_stale_allow_rate".into(),
               name_stale as f64 / widen_total.max(1) as f64);
    out.insert("widening_stale_allow_rate".into(),
               wid_stale as f64 / widen_total.max(1) as f64);
    out.insert("widening_ask_rate_nonwidening".into(),
               wid_ask as f64 / nonwiden_total.max(1) as f64);
    out.insert("hash_ask_rate_nonwidening".into(),
               hash_ask as f64 / nonwiden_total.max(1) as f64);
    out.insert("widening_ask_rate_description".into(),
               wid_desc_ask as f64 / desc_total.max(1) as f64);
    out
}

fn main() {
    let (n_parity, mismatches) = parity();
    println!("parity: {} cases, {} mismatches", n_parity, mismatches);
    assert_eq!(mismatches, 0, "Python-vs-Rust parity failed");
    let stats = soak(4000);
    for (k, v) in &stats {
        println!("{}: {:.4}", k, v);
    }
    assert!(stats["name_stale_allow_rate"] >= 0.90);
    assert!(stats["widening_stale_allow_rate"] <= 0.05);
    assert!(stats["widening_ask_rate_nonwidening"] <= 0.10);
    assert!(stats["widening_ask_rate_description"] >= 0.99);
    let json = format!(
        "{{\n  \"parity_cases\": {},\n  \"parity_mismatches\": {},\n{}\n}}\n",
        n_parity,
        mismatches,
        stats
            .iter()
            .map(|(k, v)| format!("  \"{}\": {:.4}", k, v))
            .collect::<Vec<_>>()
            .join(",\n"));
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/results.json");
    std::fs::write(path, json).expect("write results.json");
    println!("VERIFY_OK");
}
