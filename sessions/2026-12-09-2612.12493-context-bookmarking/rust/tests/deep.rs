use context_bookmarking_rs::{BoundedContext, Mode, Rng};

fn random_stream(rng: &mut Rng, n: usize) -> Vec<String> {
    let vocab = ["alpha", "beta", "gamma", "routine", "status", "nominal", "sector", "survey"];
    let mut contents: Vec<String> = Vec::new();
    for i in 0..n {
        let content = if !contents.is_empty() && rng.chance(0.2) {
            contents[rng.below(contents.len())].clone()
        } else if rng.chance(0.3) {
            format!("Ephemeral note: vault code is ZX{}; once.", 1000 + rng.below(9000))
        } else if rng.chance(0.2) {
            format!("{}done.", "log line routine heartbeat ok; ".repeat(6 + rng.below(5)))
        } else {
            let words: Vec<&str> = (0..4 + rng.below(11)).map(|_| vocab[rng.below(vocab.len())]).collect();
            format!("{} {i}.", words.join(" "))
        };
        contents.push(content);
    }
    contents
}

#[test]
fn property_sweep_random_budgets() {
    let mut rng = Rng(261212493);
    for _trial in 0..500 {
        let budget = [300usize, 600, 1000, 2000, 4000][rng.below(5)];
        let n = 5 + rng.below(60);
        let contents = random_stream(&mut rng, n);
        let mut ctx = BoundedContext::new(budget, Mode::Cb);
        for (i, c) in contents.iter().enumerate() {
            ctx.add(c, "zz", i == 0);
        }
        let evictable_left = ctx.retained.values().any(|o| !o.pinned);
        assert!(ctx.active_chars() <= budget || !evictable_left,
                "active {} > budget {budget}", ctx.active_chars());
        assert!(ctx.cascade_ok());
        // exact recovery of every evicted observation, one load each
        for idx in ctx.eviction_order.clone() {
            let stub = ctx.stubs[&idx].clone();
            let pointer = stub[1..].split(':').next().unwrap().to_string();
            assert_eq!(ctx.load(&pointer).unwrap(), contents[idx]);
        }
        // retained + evicted partition the stream
        assert_eq!(ctx.retained.len() + ctx.eviction_order.len(), n);
    }
}

#[test]
fn soak_large_scale() {
    // 5k observations: budget above the bookmark-stub floor
    // (18 chars x n_evicted; below that floor no bookmark scheme can
    // comply without cascading the bookmarks themselves).
    let mut rng = Rng(424242);
    let contents = random_stream(&mut rng, 5_000);
    let mut ctx = BoundedContext::new(120_000, Mode::Cb);
    for (i, c) in contents.iter().enumerate() {
        ctx.add(c, "zz", i == 0);
    }
    assert!(ctx.active_chars() <= 120_000, "active {}", ctx.active_chars());
    assert!(ctx.cascade_ok());
    assert!(ctx.eviction_order.len() > 2_500);
    for idx in ctx.eviction_order.clone() {
        let stub = ctx.stubs[&idx].clone();
        let pointer = stub[1..].split(':').next().unwrap().to_string();
        assert_eq!(ctx.load(&pointer).unwrap(), contents[idx]);
    }
}

#[test]
fn thread_identity_stateless() {
    // Same stream in 8 threads -> identical eviction order + pointers.
    let contents = {
        let mut rng = Rng(777);
        random_stream(&mut rng, 300)
    };
    let run = |contents: Vec<String>| -> (Vec<usize>, Vec<String>, usize) {
        let mut ctx = BoundedContext::new(2000, Mode::Cb);
        let mut pointers = Vec::new();
        for (i, c) in contents.iter().enumerate() {
            pointers.push(ctx.add(c, "zz", i == 0).pointer);
        }
        (ctx.eviction_order.clone(), pointers, ctx.active_chars())
    };
    let expected = run(contents.clone());
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let c = contents.clone();
            std::thread::spawn(move || run(c))
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), expected);
    }
}

#[test]
fn parity_cases_file() {
    // Python-generated parity cases: eviction order, pointers, active
    // chars, recovered SHA-256 must match exactly (0 mismatches).
    use context_bookmarking_rs::sha256_hex;
    let path = format!("{}/parity_cases.txt", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).expect("rust/parity_cases.txt");
    let mut lines = text.lines().peekable();
    let (mut cases, mut mismatches) = (0usize, 0usize);
    while let Some(line) = lines.next() {
        if line.is_empty() {
            continue;
        }
        let head: Vec<&str> = line.split('\t').collect();
        assert_eq!(head[0], "CASE");
        let budget: usize = head[1].parse().unwrap();
        let n: usize = head[2].parse().unwrap();
        let mut ctx = BoundedContext::new(budget, Mode::Cb);
        let mut obs = Vec::new();
        for _ in 0..n {
            let item = lines.next().unwrap();
            let parts: Vec<&str> = item.splitn(4, '\t').collect();
            obs.push(ctx.add(parts[3], parts[1], parts[2] == "1"));
        }
        let expect = lines.next().unwrap();
        let parts: Vec<&str> = expect.split('\t').collect();
        let csv = |s: &str| -> Vec<String> {
            if s == "-" { Vec::new() } else { s.split(',').map(|x| x.to_string()).collect() }
        };
        let exp_order: Vec<usize> = csv(parts[1]).iter().map(|s| s.parse().unwrap()).collect();
        let got_pointers: Vec<String> =
            ctx.eviction_order.iter().map(|i| obs[*i].pointer.clone()).collect();
        let evicted = ctx.eviction_order.clone();
        let got_recovered: Vec<String> = evicted.iter()
            .map(|i| sha256_hex(ctx.load(&obs[*i].pointer).unwrap().as_bytes())[..16].to_string()).collect();
        cases += 1;
        if ctx.eviction_order != exp_order
            || got_pointers != csv(parts[2])
            || ctx.active_chars() != parts[3].parse::<usize>().unwrap()
            || got_recovered != csv(parts[4])
        {
            mismatches += 1;
        }
    }
    assert!(cases >= 300, "only {cases} parity cases");
    assert_eq!(mismatches, 0, "{mismatches}/{cases} parity mismatches");
}
