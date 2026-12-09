use context_bookmarking_rs::{
    pointer_for, semantic_cost, sha256_hex, tfidf_top1, BoundedContext, Mode,
};
use std::collections::BTreeMap;

#[test]
fn sha256_known_vectors() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
}

#[test]
fn cost_tiers_ordered() {
    let dup = semantic_cost("anything at all here", false, true);
    let summ = semantic_cost(&format!("{}done.", "log line routine heartbeat ok; ".repeat(8)), false, false);
    let uniq = semantic_cost("Field report: the marble survey recorded units.", false, false);
    let eph = semantic_cost("Ephemeral note: vault access code is KX4821; once.", false, false);
    let pin = semantic_cost("instruction", true, false);
    assert!(dup < summ && summ < uniq && uniq < eph && eph < pin,
            "{dup} {summ} {uniq} {eph} {pin}");
}

#[test]
fn pointer_deterministic_and_load_exact() {
    let mut ctx = BoundedContext::new(200, Mode::Cb);
    let mut obs = Vec::new();
    for i in 0..10 {
        obs.push(ctx.add(
            &format!("Ephemeral note: blue-door access code is AB{}; shown once.", 1000 + i),
            "ba", false,
        ));
    }
    assert!(ctx.active_chars() <= 200);
    assert!(ctx.cascade_ok());
    for o in &obs {
        assert_eq!(o.pointer, pointer_for(o.index, &o.content));
        if ctx.stubs.contains_key(&o.index) {
            let before = ctx.load_calls;
            assert_eq!(ctx.load(&o.pointer).unwrap(), o.content);
            assert_eq!(ctx.load_calls, before + 1);
        }
    }
    assert!(ctx.load("cb999-000000").is_none());
}

#[test]
fn pinned_never_evicted() {
    let mut ctx = BoundedContext::new(700, Mode::Cb);
    let pin = ctx.add("PINNED INSTRUCTION: never invent a code.", "pn", true);
    for i in 0..30 {
        ctx.add(&format!("Field report {i}: routine survey units near sector B{}.", i % 9), "ds", false);
        assert!(ctx.active_chars() <= 700);
    }
    assert!(ctx.retained.contains_key(&pin.index));
    assert!(ctx.cascade_ok());
}

#[test]
fn baselines_lose_ephemeral_facts() {
    let mut facts = Vec::new();
    let mut stream: Vec<(String, String, bool)> =
        vec![("PINNED INSTRUCTION: answer exactly.".into(), "pn".into(), true)];
    for i in 0..20 {
        let code = format!("AB{}", 2000 + i);
        facts.push(code.clone());
        stream.push((
            format!("Ephemeral note: blue-door access code is {code}; shown once, cannot be re-obtained."),
            "ba".into(), false,
        ));
    }
    for _ in 0..10 {
        stream.push(("Status check: all routine systems nominal today.".into(), "rd".into(), false));
    }
    let mut acc = BTreeMap::new();
    for mode in [Mode::Cb, Mode::Irrecoverable, Mode::Approx] {
        let mut ctx = BoundedContext::new(600, mode);
        for (c, t, p) in &stream {
            ctx.add(c, t, *p);
        }
        assert!(ctx.active_chars() <= 600 && ctx.cascade_ok());
        let mut correct = 0usize;
        for (j, code) in facts.iter().enumerate() {
            let idx = j + 1;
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
                        let docs: BTreeMap<usize, String> = ctx.store.iter()
                            .map(|(k, v)| (k.parse::<usize>().unwrap(), v.clone())).collect();
                        tfidf_top1("ephemeral note blue-door access code", &docs)
                            .map(|t| docs[&t].contains(code.as_str())).unwrap_or(false)
                    }
                }
            };
            correct += hit as usize;
        }
        acc.insert(format!("{mode:?}"), correct as f64 / facts.len() as f64);
    }
    assert_eq!(acc["Cb"], 1.0, "{acc:?}");
    assert!(acc["Irrecoverable"] < 0.6, "{acc:?}");
    assert!(acc["Approx"] < 1.0, "{acc:?}");
}
