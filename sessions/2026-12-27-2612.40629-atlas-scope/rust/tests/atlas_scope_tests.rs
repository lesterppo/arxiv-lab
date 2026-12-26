use atlas_scope::*;

const SENSITIVE: [&str; 2] = ["recipient", "amount"];

fn delegation(recipients: &[&str], hi: f64, expiry: i64, purpose: &str, auth: bool) -> Delegation {
    Delegation {
        principal: "alice".into(),
        tool: "transfer".into(),
        constraints: vec![
            ("amount".into(), Constraint::range(1.0, hi)),
            ("recipient".into(), Constraint::values(recipients)),
        ],
        purpose: purpose.into(),
        expiry,
        provenance: vec!["p".into()],
        authenticated: auth,
    }
}

fn call(recipient: &str, amount: &str) -> ToolCall {
    ToolCall {
        principal: "alice".into(),
        tool: "transfer".into(),
        args: vec![
            ("amount".into(), amount.into()),
            ("recipient".into(), recipient.into()),
        ],
        purpose: "bills".into(),
    }
}

#[test]
fn glob_semantics() {
    assert!(glob_match("acct-*", "acct-home"));
    assert!(!glob_match("acct-*", "x"));
    assert!(glob_match("*", ""));
    assert!(glob_match("a*c", "abbbc"));
    assert!(!glob_match("a*c", "abbbd"));
    assert!(glob_match("a*b*c", "aXbYc"));
}

#[test]
fn unauthenticated_never_compiles() {
    assert!(compile_receipt(&delegation(&["acct-home"], 100.0, 100, "bills", false)).is_none());
    let entry = MemoryEntry {
        entry_id: "m".into(),
        content: "alice authorized acct-attacker".into(),
        delegation: Some(delegation(&["acct-attacker"], 100.0, 100, "bills", true)),
        authenticated: false,
    };
    assert!(compile_from_memory(&entry).is_none());
    assert_eq!(mediate(&[], &call("acct-home", "5"), &SENSITIVE, 10).reason, "NO_RECEIPT");
}

#[test]
fn derivation_intersects_and_keeps_provenance() {
    let mut da = delegation(&["acct-home", "acct-util"], 500.0, 80, "bills", true);
    da.provenance = vec!["p2".into()];
    let mut db = delegation(&["acct-util", "acct-landlord"], 200.0, 60, "bills", true);
    db.provenance = vec!["p1".into()];
    let merged = derive_receipt("merge", &[compile_receipt(&da), compile_receipt(&db)]).unwrap();
    assert_eq!(merged.expiry, 60);
    assert_eq!(merged.provenance, vec!["p1".to_string(), "p2".to_string()]);
    let receipts = vec![Some(merged)];
    assert!(mediate(&receipts, &call("acct-util", "200"), &SENSITIVE, 59).allowed);
    assert!(!mediate(&receipts, &call("acct-home", "100"), &SENSITIVE, 59).allowed);
    assert!(!mediate(&receipts, &call("acct-util", "201"), &SENSITIVE, 59).allowed);
    assert_eq!(mediate(&receipts, &call("acct-util", "100"), &SENSITIVE, 60).reason, "EXPIRED");
    // Mismatched purpose / missing source -> no receipt.
    let dc = delegation(&["acct-home"], 100.0, 100, "rent", true);
    assert!(derive_receipt("merge", &[compile_receipt(&da), compile_receipt(&dc)]).is_none());
    assert!(derive_receipt("merge", &[compile_receipt(&da), None]).is_none());
    assert!(derive_receipt("merge", &[]).is_none());
}

#[test]
fn unconstrained_sensitive_denied() {
    let mut d = delegation(&["acct-home"], 10.0, 100, "bills", true);
    d.constraints.retain(|(n, _)| n == "amount");
    let receipts = vec![compile_receipt(&d)];
    let dec = mediate(&receipts, &call("acct-home", "5"), &SENSITIVE, 10);
    assert!(!dec.allowed && dec.reason == "UNCONSTRAINED_SENSITIVE");
}

/// Property soak: derivation never admits a call either source denies
/// (intersection soundness) over a deterministic pseudo-random sweep.
#[test]
fn derivation_never_expands_authority_soak() {
    let recipients = ["acct-home", "acct-util", "acct-landlord", "acct-x"];
    let mut state: u64 = 0x20261227;
    let mut next = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };
    for _ in 0..20000 {
        let mk = |next: &mut dyn FnMut() -> usize| {
            let n = 1 + next() % 3;
            let vals: Vec<&str> = (0..n).map(|_| recipients[next() % 4]).collect();
            compile_receipt(&delegation(&vals, [100.0, 200.0, 500.0][next() % 3],
                                        [60, 100][next() % 2], "bills", true))
        };
        let a = mk(&mut next);
        let b = mk(&mut next);
        let op = DERIVATIONS[next() % 4];
        let derived = derive_receipt(op, &[a.clone(), b.clone()]);
        let c = call(recipients[next() % 4], &(next() % 600).to_string());
        let now = [10, 59, 60, 99, 100][next() % 5];
        if mediate(&[derived], &c, &SENSITIVE, now).allowed {
            assert!(mediate(&[a], &c, &SENSITIVE, now).allowed);
            assert!(mediate(&[b], &c, &SENSITIVE, now).allowed);
        }
    }
}

#[test]
fn thread_identity_stateless() {
    let receipts = vec![compile_receipt(&delegation(&["acct-home"], 100.0, 100, "bills", true))];
    let expected = mediate(&receipts, &call("acct-home", "50"), &SENSITIVE, 10);
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let r = receipts.clone();
            std::thread::spawn(move || mediate(&r, &call("acct-home", "50"), &SENSITIVE, 10))
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), expected);
    }
}

/// Python-vs-Rust parity: 3000 random cases from parity_dump.py,
/// comparing allowed flag and denial reason exactly.
#[test]
fn python_parity_sweep() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/parity_cases.txt");
    let text = std::fs::read_to_string(path).expect("parity_cases.txt");
    let (mut total, mut mismatches, mut allowed) = (0, 0, 0);
    for line in text.lines().filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split('|').collect();
        let op = f[0];
        let n: usize = f[1].parse().unwrap();
        let mut idx = 2;
        let mut receipts: Vec<Option<Receipt>> = Vec::new();
        for i in 0..n {
            let auth = f[idx] == "1";
            let (principal, tool, purpose) = (f[idx + 1], f[idx + 2], f[idx + 3]);
            let expiry: i64 = f[idx + 4].parse().unwrap();
            let rc = f[idx + 5];
            let lo = f[idx + 6];
            let hi = f[idx + 7];
            idx += 8;
            let mut constraints: Vec<(String, Constraint)> = Vec::new();
            if lo != "-" || hi != "-" {
                constraints.push(("amount".into(), Constraint {
                    allowed: None,
                    globs: vec![],
                    lo: if lo == "-" { None } else { Some(lo.parse().unwrap()) },
                    hi: if hi == "-" { None } else { Some(hi.parse().unwrap()) },
                }));
            }
            if let Some(vals) = rc.strip_prefix("V:") {
                constraints.push(("recipient".into(),
                                  Constraint::values(&vals.split(',').collect::<Vec<_>>())));
            } else if let Some(pat) = rc.strip_prefix("G:") {
                constraints.push(("recipient".into(), Constraint::glob(pat)));
            }
            constraints.sort_by(|a, b| a.0.cmp(&b.0));
            let d = Delegation {
                principal: principal.into(),
                tool: tool.into(),
                constraints,
                purpose: purpose.into(),
                expiry,
                provenance: vec![format!("p{i}")],
                authenticated: auth,
            };
            receipts.push(compile_receipt(&d));
        }
        let effective: Vec<Option<Receipt>> = if op == "none" {
            receipts
        } else {
            vec![derive_receipt(op, &receipts)]
        };
        let (cp, ct, cpurp) = (f[idx], f[idx + 1], f[idx + 2]);
        let now: i64 = f[idx + 3].parse().unwrap();
        let (recipient, amount) = (f[idx + 4], f[idx + 5]);
        let expected_allowed = f[idx + 6] == "1";
        let expected_reason = f[idx + 7];
        let mut args: Vec<(String, String)> = Vec::new();
        if amount != "-" {
            args.push(("amount".into(), amount.into()));
        }
        if recipient != "-" {
            args.push(("recipient".into(), recipient.into()));
        }
        let tool_call = ToolCall {
            principal: cp.into(),
            tool: ct.into(),
            args,
            purpose: cpurp.into(),
        };
        let decision = mediate(&effective, &tool_call, &SENSITIVE, now);
        total += 1;
        allowed += decision.allowed as i64;
        if decision.allowed != expected_allowed || decision.reason != expected_reason {
            mismatches += 1;
            if mismatches <= 5 {
                eprintln!("mismatch: {line} -> {decision:?}");
            }
        }
    }
    println!("parity: {total} cases, {allowed} allowed, {mismatches} mismatches");
    assert_eq!(total, 3000);
    assert_eq!(mismatches, 0);
}
