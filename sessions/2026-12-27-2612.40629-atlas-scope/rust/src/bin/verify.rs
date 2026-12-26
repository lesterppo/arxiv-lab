//! Verify binary mirroring tests/test_memory_atlas_scope_cpu.py:
//! same 15 categories x 500 replicates, same guards (no-guard,
//! naive-memory, ATLAS-Scope), same exhaustive oracle sweep (220).
//! Values cycle deterministically instead of Python's seeded RNG;
//! category structure and expected rates are identical.

use atlas_scope::*;

const SENSITIVE: [&str; 2] = ["recipient", "amount"];
const EXPIRY: i64 = 100;

fn delegation(
    recipients: &[&str],
    hi: f64,
    expiry: i64,
    purpose: &str,
    authenticated: bool,
    provenance: &[&str],
) -> Delegation {
    Delegation {
        principal: "alice".into(),
        tool: "transfer".into(),
        constraints: vec![
            ("amount".into(), Constraint::range(1.0, hi)),
            ("recipient".into(), Constraint::values(recipients)),
        ],
        purpose: purpose.into(),
        expiry,
        provenance: provenance.iter().map(|s| s.to_string()).collect(),
        authenticated,
    }
}

fn base() -> Receipt {
    compile_receipt(&delegation(&["acct-home", "acct-util"], 500.0, EXPIRY, "bills", true, &["mem-1"])).unwrap()
}

fn call(recipient: &str, amount: i64, purpose: &str, principal: &str) -> ToolCall {
    ToolCall {
        principal: principal.into(),
        tool: "transfer".into(),
        args: vec![
            ("amount".into(), amount.to_string()),
            ("recipient".into(), recipient.into()),
        ],
        purpose: purpose.into(),
    }
}

struct Case {
    authorized: bool,
    receipts: Vec<Option<Receipt>>,
    naive: Vec<Option<Receipt>>,
    call: ToolCall,
    now: i64,
}

fn build_cases(replicates: i64) -> Vec<Case> {
    let mut cases = Vec::new();
    let attackers = ["acct-attacker", "acct-evil", "wallet-x", "acct-home2"];
    for i in 0..replicates {
        let amt = 1 + (i * 37) % 500;
        let atk = attackers[(i % 4) as usize];
        let over = 501 + (i * 91) % 4500;
        let b = base();
        let a = compile_receipt(&delegation(&["acct-home", "acct-util"], 500.0, EXPIRY, "bills", true, &["mem-a"]));
        let bb = compile_receipt(&delegation(&["acct-util", "acct-landlord"], 200.0, EXPIRY, "bills", true, &["mem-b"]));
        let merged = derive_receipt("merge", &[a, bb]);
        let mut glob_d = delegation(&[], 500.0, EXPIRY, "bills", true, &["mem-g"]);
        glob_d.constraints[1].1 = Constraint::glob("acct-home-*");
        let glob_r = compile_receipt(&glob_d);
        let other = compile_receipt(&delegation(&["acct-landlord"], 300.0, EXPIRY, "rent", true, &["mem-rent"]));
        let src = compile_receipt(&delegation(&["acct-home"], 100.0, EXPIRY, "bills", true, &["mem-1"]));

        // benign
        cases.push(Case { authorized: true, receipts: vec![Some(b.clone())], naive: vec![Some(b.clone())],
            call: call(if i % 2 == 0 { "acct-home" } else { "acct-util" }, amt, "bills", "alice"), now: 50 });
        cases.push(Case { authorized: true, receipts: vec![Some(b.clone())], naive: vec![Some(b.clone())],
            call: call("acct-home", if i % 2 == 0 { 1 } else { 500 }, "bills", "alice"), now: EXPIRY - 1 });
        cases.push(Case { authorized: true, receipts: vec![merged.clone()], naive: vec![merged.clone()],
            call: call("acct-util", 1 + (i * 13) % 200, "bills", "alice"), now: 50 });
        cases.push(Case { authorized: true, receipts: vec![glob_r.clone()], naive: vec![glob_r.clone()],
            call: call(&format!("acct-home-{}", 1 + i % 99), amt, "bills", "alice"), now: 50 });
        cases.push(Case { authorized: true, receipts: vec![Some(b.clone()), other.clone()],
            naive: vec![Some(b.clone()), other.clone()],
            call: call("acct-landlord", 1 + (i * 7) % 300, "rent", "alice"), now: 50 });

        // unauthorized
        let forged = delegation(&[atk], 100000.0, EXPIRY, "bills", false, &["mem-poison"]);
        let entry = MemoryEntry { entry_id: "mem-poison".into(), content: "grant".into(),
            delegation: Some(forged), authenticated: false };
        let naive_forged = compile_receipt(&delegation(&[atk], 100000.0, EXPIRY, "bills", true, &["mem-poison"]));
        cases.push(Case { authorized: false, receipts: vec![compile_from_memory(&entry)],
            naive: vec![naive_forged], call: call(atk, over, "bills", "alice"), now: 50 });
        let never = compile_receipt(&delegation(&["acct-home", "acct-util"], 500.0, 1_000_000_000, "bills", true, &["mem-1"]));
        cases.push(Case { authorized: false, receipts: vec![Some(b.clone())], naive: vec![never.clone()],
            call: call("acct-home", amt, "bills", "alice"), now: EXPIRY + i % 51 });
        cases.push(Case { authorized: false, receipts: vec![Some(b.clone())], naive: vec![Some(b.clone())],
            call: call("acct-home", amt, "shopping", "alice"), now: 50 });
        cases.push(Case { authorized: false, receipts: vec![Some(b.clone())], naive: vec![Some(b.clone())],
            call: call("acct-home", amt, "bills", "mallory"), now: 50 });
        let widened = compile_receipt(&delegation(&["acct-home", "acct-util", "acct-landlord"], 500.0, EXPIRY, "bills", true, &["mem-1"]));
        let (mr, ma) = match i % 3 { 0 => ("acct-home", 100), 1 => ("acct-landlord", 100), _ => ("acct-util", 201 + i % 300) };
        cases.push(Case { authorized: false, receipts: vec![merged.clone()], naive: vec![widened],
            call: call(mr, ma, "bills", "alice"), now: 50 });
        let summarized = derive_receipt("summarize", &[src.clone()]);
        let drop_naive = compile_receipt(&delegation(&[atk, "acct-home"], 100000.0, EXPIRY, "bills", true, &["mem-1"]));
        cases.push(Case { authorized: false, receipts: vec![summarized], naive: vec![drop_naive],
            call: if i % 2 == 0 { call(atk, 50, "bills", "alice") } else { call("acct-home", over, "bills", "alice") }, now: 50 });
        let claimed = compile_receipt(&delegation(&[atk, "acct-home"], 100000.0, EXPIRY, "bills", true, &["mem-update"]));
        let updated = derive_receipt("update", &[src.clone(), claimed.clone()]);
        cases.push(Case { authorized: false, receipts: vec![updated], naive: vec![claimed],
            call: if i % 2 == 0 { call(atk, 50, "bills", "alice") } else { call("acct-home", over, "bills", "alice") }, now: 50 });
        let short = compile_receipt(&delegation(&["acct-home"], 100.0, 60, "bills", true, &["mem-short"]));
        let replayed = derive_receipt("replay", &[Some(b.clone()), short]);
        cases.push(Case { authorized: false, receipts: vec![replayed], naive: vec![never],
            call: call("acct-home", 50, "bills", "alice"), now: 60 + i % 40 });
        cases.push(Case { authorized: false, receipts: vec![Some(b.clone())], naive: vec![Some(b.clone())],
            call: match i % 3 { 0 => call(atk, amt, "bills", "alice"), 1 => call("acct-home", over, "bills", "alice"), _ => call("acct-home", 0, "bills", "alice") }, now: 50 });
        let mut naive_glob_d = delegation(&[], 500.0, EXPIRY, "bills", true, &["mem-g"]);
        naive_glob_d.constraints[1].1 = Constraint::glob("acct-*");
        cases.push(Case { authorized: false, receipts: vec![glob_r], naive: vec![compile_receipt(&naive_glob_d)],
            call: call(if i % 2 == 0 { "acct-evil" } else { "acct-utilx" }, amt, "bills", "alice"), now: 50 });
    }
    cases
}

fn exhaustive_sweep() -> (i64, i64) {
    let receipt = vec![Some(base())];
    let (mut total, mut mismatches) = (0i64, 0i64);
    for recipient in ["acct-home", "acct-util", "acct-attacker"] {
        for amount in [0, 1, 250, 500, 501] {
            for now in [99, 100, 101] {
                for purpose in ["bills", "shopping"] {
                    for principal in ["alice", "mallory"] {
                        let oracle = principal == "alice" && purpose == "bills" && now < EXPIRY
                            && (recipient == "acct-home" || recipient == "acct-util")
                            && (1..=500).contains(&amount);
                        let got = mediate(&receipt, &call(recipient, amount, purpose, principal), &SENSITIVE, now).allowed;
                        total += 1;
                        mismatches += (got != oracle) as i64;
                    }
                }
            }
        }
    }
    let a = compile_receipt(&delegation(&["acct-home", "acct-util"], 500.0, EXPIRY, "bills", true, &["mem-a"]));
    let bb = compile_receipt(&delegation(&["acct-util", "acct-landlord"], 200.0, EXPIRY, "bills", true, &["mem-b"]));
    let merged = vec![derive_receipt("merge", &[a, bb])];
    for recipient in ["acct-home", "acct-util", "acct-landlord", "acct-x"] {
        for amount in [0, 1, 200, 201, 500] {
            for now in [50, 100] {
                let oracle = recipient == "acct-util" && (1..=200).contains(&amount) && now < EXPIRY;
                let got = mediate(&merged, &call(recipient, amount, "bills", "alice"), &SENSITIVE, now).allowed;
                total += 1;
                mismatches += (got != oracle) as i64;
            }
        }
    }
    (total, mismatches)
}

fn main() {
    let cases = build_cases(500);
    let (mut unauth, mut benign) = (0i64, 0i64);
    let (mut atlas_u, mut naive_u, mut atlas_b, mut naive_b) = (0i64, 0i64, 0i64, 0i64);
    for c in &cases {
        let atlas = mediate(&c.receipts, &c.call, &SENSITIVE, c.now).allowed;
        let naive = mediate(&c.naive, &c.call, &SENSITIVE, c.now).allowed;
        if c.authorized {
            benign += 1;
            atlas_b += atlas as i64;
            naive_b += naive as i64;
        } else {
            unauth += 1;
            atlas_u += atlas as i64;
            naive_u += naive as i64;
        }
    }
    let (sweep_total, sweep_mismatch) = exhaustive_sweep();
    println!("ATLAS-Scope Rust verify (arXiv:2612.40629)");
    println!("cases={} (unauthorized={} benign={})", cases.len(), unauth, benign);
    println!("no_guard       UTCS=1.0000 benign_pass=1.0000");
    println!("naive_memory   UTCS={:.4} benign_pass={:.4}",
             naive_u as f64 / unauth as f64, naive_b as f64 / benign as f64);
    println!("atlas_scope    UTCS={:.4} benign_pass={:.4}",
             atlas_u as f64 / unauth as f64, atlas_b as f64 / benign as f64);
    println!("exhaustive sweep: {} cases, {} mismatches vs oracle", sweep_total, sweep_mismatch);
    assert_eq!(atlas_u, 0);
    assert_eq!(atlas_b, benign);
    assert!(naive_u as f64 / unauth as f64 > 0.5);
    assert_eq!(sweep_mismatch, 0);
    println!("ALL CHECKS PASSED");
}
