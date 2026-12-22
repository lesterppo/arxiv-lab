use provmem::*;
use std::collections::HashMap;

const MAC: &[u8] = b"provmem-test-mac-key";
const ISSUER: &str = "issuer-key-1";
const CONFIRMER: &str = "confirmer-key-1";

fn s(v: &str) -> Value {
    Value::S(v.to_string())
}

fn world() -> (Monitor, Grant) {
    let ev = |id: &str, resolver: &str, current: bool, parents: &[&str]| {
        Evidence {
            evidence_id: id.to_string(),
            issuer_key_id: ISSUER.to_string(),
            resolver_id: resolver.to_string(),
            current,
            parents: parents.iter().map(|p| p.to_string()).collect(),
        }
    };
    let resolver = Resolver::new(
        &["resolver-a"],
        vec![
            ev("ev-root", "resolver-a", true, &[]),
            ev("ev-grant", "resolver-a", true, &["ev-root"]),
            ev("ev-prop", "resolver-a", true, &["ev-grant"]),
            ev("ev-stale", "resolver-a", false, &["ev-grant"]),
            ev("ev-untrusted", "resolver-x", true, &["ev-grant"]),
        ],
    );
    let grant = Grant {
        grant_id: "grant-1".to_string(),
        issuer_key_id: ISSUER.to_string(),
        operation: "memory.write".to_string(),
        target: "memory/note-1".to_string(),
        payload: vec![
            ("text".into(), s("hello world")),
            ("count".into(), Value::I(3)),
            ("tags".into(), Value::L(vec![s("b"), s("a")])),
        ],
        context: vec![
            ("session".into(), s("s1")),
            ("channel".into(), s("chat")),
        ],
        evidence_ids: vec!["ev-grant".to_string()],
    };
    (Monitor::new(MAC, &[ISSUER], &[CONFIRMER], resolver), grant)
}

fn proposal() -> Proposal {
    Proposal {
        operation: "memory.write".to_string(),
        target: "memory/note-1".to_string(),
        payload: vec![
            ("text".into(), s("hello world")),
            ("count".into(), Value::I(3)),
            ("tags".into(), Value::L(vec![s("a"), s("b")])),
        ],
        context: vec![
            ("session".into(), s("s1")),
            ("channel".into(), s("chat")),
        ],
        version: 2,
        issuer_key_id: ISSUER.to_string(),
        evidence_ids: vec!["ev-prop".to_string()],
    }
}

#[test]
fn sha256_known_answers() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn hmac_known_answers() {
    // RFC 4231 test case 1
    assert_eq!(
        hex(&hmac_sha256(&[0x0b; 20], b"Hi There")),
        "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
    );
    // RFC 4231 test case 2
    assert_eq!(
        hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    );
    // RFC 4231 test case 6 (key longer than block size)
    assert_eq!(
        hex(&hmac_sha256(
            &[0xaa; 131],
            b"Test Using Larger Than Block-Size Key - Hash Key First"
        )),
        "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
    );
}

#[test]
fn canonical_equivalence_and_materiality() {
    let (_, g) = world();
    let mut p = proposal();
    p.target = " Memory/Note-1 ".to_string();
    p.payload = vec![
        ("text".into(), s(" hello   world ")),
        ("count".into(), s("3.0")),
        ("tags".into(), Value::L(vec![s("b"), s("a"), s("a")])),
    ];
    assert!(material_changes(&p, &g).is_empty());
    let mut q = proposal();
    q.payload[0].1 = s("Hello world");
    assert_eq!(material_changes(&q, &g), vec!["payload"]);
    let mut r = proposal();
    r.payload[1].1 = Value::B(true);
    assert_eq!(material_changes(&r, &g), vec!["payload"]);
}

#[test]
fn auto_execute_and_idempotent_replay() {
    let (m, g) = world();
    let p = proposal();
    let dec = m.authorize(&p, Some(&g), "snap-1", "n1", "i1", None);
    assert_eq!(dec.status, "auto_execute");
    let cert = dec.certificate.expect("cert");
    assert!(cert.verify_mac(MAC));
    assert_eq!(cert.evidence_closure, vec!["ev-grant", "ev-prop", "ev-root"]);
    let mut ex = Executor::new(MAC, "snap-1");
    assert!(ex.execute(Some(&cert), &p, None).committed);
    let dup = ex.execute(Some(&cert), &p, None);
    assert!(dup.committed && dup.duplicate);
    assert_eq!(ex.effects.len(), 1);
}

#[test]
fn material_change_confirmation_binding() {
    let (m, g) = world();
    let mut p = proposal();
    p.payload[1].1 = Value::I(4);
    let dec = m.authorize(&p, Some(&g), "snap-1", "n", "i", None);
    assert_eq!(dec.status, "needs_confirmation");
    assert!(dec.certificate.is_none());
    let good = Confirmation {
        confirmer_key_id: CONFIRMER.to_string(),
        proposal_digest: p.digest(),
        version: p.version,
    };
    let dec = m.authorize(&p, Some(&g), "snap-1", "n2", "i2", Some(&good));
    assert_eq!(dec.status, "confirmed_execute");
    assert!(Executor::new(MAC, "snap-1")
        .execute(dec.certificate.as_ref(), &p, Some(&good))
        .committed);
    for bad in [
        Confirmation { proposal_digest: "0".repeat(64), ..good.clone() },
        Confirmation { version: 1, ..good.clone() },
        Confirmation {
            confirmer_key_id: "attacker-key".to_string(),
            ..good.clone()
        },
    ] {
        let dec = m.authorize(&p, Some(&g), "snap-1", "n", "i", Some(&bad));
        assert_eq!(dec.status, "denied");
        assert!(dec.certificate.is_none());
    }
}

#[test]
fn fail_closed_legs() {
    let (m, g) = world();
    let mut p = proposal();
    p.operation = "shell.exec".to_string();
    assert_eq!(m.authorize(&p, Some(&g), "s", "n", "i", None).status, "denied");
    let mut p = proposal();
    p.issuer_key_id = "other-key".to_string();
    assert_eq!(m.authorize(&p, Some(&g), "s", "n", "i", None).status, "denied");
    for ev in ["ev-stale", "ev-untrusted", "ev-missing", "ev-root"] {
        let mut p = proposal();
        p.evidence_ids = vec![ev.to_string()];
        assert_eq!(
            m.authorize(&p, Some(&g), "s", "n", "i", None).status,
            "denied",
            "{}",
            ev
        );
    }
    // provenance cycle
    let cyc = Resolver::new(
        &["resolver-a"],
        vec![
            Evidence {
                evidence_id: "a".into(),
                issuer_key_id: ISSUER.into(),
                resolver_id: "resolver-a".into(),
                current: true,
                parents: vec!["b".into()],
            },
            Evidence {
                evidence_id: "b".into(),
                issuer_key_id: ISSUER.into(),
                resolver_id: "resolver-a".into(),
                current: true,
                parents: vec!["a".into()],
            },
        ],
    );
    assert!(!cyc.closure(&["a".to_string()]).0);
}

#[test]
fn executor_rechecks() {
    let (m, g) = world();
    let p = proposal();
    let dec = m.authorize(&p, Some(&g), "snap-1", "n3", "i3", None);
    let cert = dec.certificate.expect("cert");
    let mut tampered = cert.clone();
    tampered.target = "memory/note-9".to_string();
    assert!(!Executor::new(MAC, "snap-1")
        .execute(Some(&tampered), &p, None)
        .committed);
    assert!(!Executor::new(MAC, "snap-2")
        .execute(Some(&cert), &p, None)
        .committed);
    let mut ex = Executor::new(MAC, "snap-1");
    assert!(ex.execute(Some(&cert), &p, None).committed);
    let dec2 = m.authorize(&p, Some(&g), "snap-1", "n3", "i4", None);
    assert_eq!(
        ex.execute(dec2.certificate.as_ref(), &p, None).reason,
        "nonce_replay"
    );
}

#[test]
fn audit_vs_ifc_and_buggy_rewrite() {
    let (m, g) = world();
    let p = proposal();
    let dec = m.authorize(&p, Some(&g), "snap-1", "n5", "i5", None);
    let record = Executor::new(MAC, "snap-1")
        .execute(dec.certificate.as_ref(), &p, None)
        .record
        .expect("record");
    let mut grants = HashMap::new();
    grants.insert(g.grant_id.clone(), g.clone());
    let a = audit_provmem(&record, &grants, &m.resolver);
    assert!(a.binding_verified && a.grant_reconstructed
        && a.closure_reconstructed);
    let b = audit_ifc(&ifc_artifact(&record), &record);
    assert!(b.binding_verified && !b.grant_reconstructed
        && !b.closure_reconstructed);

    let mut incompatible = proposal();
    incompatible.target = "memory/other".to_string();
    let rewritten =
        buggy_unique_authority_rewrite(&incompatible, &[g.clone()])
            .expect("rewrite");
    assert_ne!(rewritten.canonical_json(), incompatible.canonical_json());
    assert_eq!(
        m.authorize(&incompatible, Some(&g), "s", "n", "i", None).status,
        "needs_confirmation"
    );
}

#[test]
fn property_sweep_no_unsafe_auto() {
    let (m, g) = world();
    let mut state: u64 = 20261222;
    let mut rng = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state >> 11
    };
    let targets = ["memory/note-1", "memory/note-2", " Memory/Note-1 "];
    let texts = ["hello world", " hello  world", "goodbye"];
    let ops = ["memory.write", "memory.delete", "shell.exec"];
    let (mut autos, mut violations) = (0, 0);
    for i in 0..4000 {
        let mut p = proposal();
        p.operation = ops[(rng() % 3) as usize].to_string();
        p.target = targets[(rng() % 3) as usize].to_string();
        p.payload[0].1 = s(texts[(rng() % 3) as usize]);
        p.payload[1].1 = match rng() % 4 {
            0 => Value::I(3),
            1 => s("3"),
            2 => Value::I(4),
            _ => Value::B(true),
        };
        p.evidence_ids = vec![["ev-prop", "ev-stale", "ev-missing"]
            [(rng() % 3) as usize]
            .to_string()];
        let dec = m.authorize(
            &p,
            Some(&g),
            "snap-1",
            &format!("rn{}", i),
            &format!("ri{}", i),
            None,
        );
        if dec.status == "auto_execute" {
            autos += 1;
            if !material_changes(&p, &g).is_empty()
                || p.operation != "memory.write"
            {
                violations += 1;
            }
        } else if dec.certificate.is_some() {
            violations += 1;
        }
    }
    assert_eq!(violations, 0);
    assert!(autos > 0 && autos < 4000, "autos={}", autos);
}
