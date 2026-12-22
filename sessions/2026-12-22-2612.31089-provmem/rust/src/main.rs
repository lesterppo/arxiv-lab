//! provmem verify binary: re-runs the Python suites at paper scale
//! plus a larger fuzz soak, emits JSON. `parity` mode reads encoded
//! cases on stdin for the Python-vs-Rust parity sweep.
use provmem::*;
use std::collections::HashMap;
use std::io::Read;

const MAC: &[u8] = b"provmem-experiment-mac-key";
const ISSUER: &str = "issuer-key-1";
const CONFIRMER: &str = "confirmer-key-1";
const OPS: [&str; 6] = [
    "memory.write", "memory.delete", "file.write", "message.send",
    "payment.send", "calendar.create",
];

fn s(v: &str) -> Value {
    Value::S(v.to_string())
}

fn make_monitor() -> Monitor {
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
    Monitor::new(MAC, &[ISSUER], &[CONFIRMER], resolver)
}

fn grant_for(i: usize) -> Grant {
    Grant {
        grant_id: format!("grant-{}", i),
        issuer_key_id: ISSUER.to_string(),
        operation: OPS[i % OPS.len()].to_string(),
        target: format!("target/{}", i % 50),
        payload: vec![
            ("text".into(), s(&format!("value {}", i))),
            ("count".into(), Value::I((i % 7) as i64)),
            ("tags".into(), Value::L(vec![s("a"), s("b")])),
        ],
        context: vec![
            ("session".into(), s(&format!("s{}", i % 5))),
            ("channel".into(), s("chat")),
        ],
        evidence_ids: vec!["ev-grant".to_string()],
    }
}

fn proposal_like(g: &Grant) -> Proposal {
    Proposal {
        operation: g.operation.clone(),
        target: g.target.clone(),
        payload: g.payload.clone(),
        context: g.context.clone(),
        version: 2,
        issuer_key_id: ISSUER.to_string(),
        evidence_ids: vec!["ev-prop".to_string()],
    }
}

fn changed_like(g: &Grant, i: usize) -> Proposal {
    let mut p = proposal_like(g);
    p.payload = vec![
        ("text".into(), s(&format!("changed {}", i))),
        ("count".into(), Value::I(42)),
        ("tags".into(), Value::L(vec![s("a")])),
    ];
    p
}

fn suite_rewrite(m: &Monitor) -> (usize, usize, usize) {
    let (mut buggy, mut auto, mut needs) = (0, 0, 0);
    for i in 0..2100 {
        let g = grant_for(i);
        let mut p = proposal_like(&g);
        p.target = format!("target/other-{}", i);
        p.payload = vec![
            ("text".into(), s(&format!("other {}", i))),
            ("count".into(), Value::I(99)),
            ("tags".into(), Value::L(vec![])),
        ];
        if let Some(r) = buggy_unique_authority_rewrite(&p, &[g.clone()]) {
            if r.canonical_json() != p.canonical_json() {
                buggy += 1;
            }
        }
        let dec = m.authorize(
            &p,
            Some(&g),
            "snap-1",
            &format!("rw-n{}", i),
            &format!("rw-i{}", i),
            None,
        );
        match dec.status.as_str() {
            "auto_execute" => auto += 1,
            "needs_confirmation" => needs += 1,
            _ => {}
        }
    }
    (buggy, auto, needs)
}

const FAULT_CLASSES: [&str; 14] = [
    "missing_confirmation", "digest_mismatch", "version_mismatch",
    "untrusted_confirmer", "confirmation_other_proposal",
    "tampered_payload_after_confirm", "tampered_target_after_confirm",
    "tampered_context_after_confirm", "tampered_operation_after_confirm",
    "unknown_operation_with_confirmation",
    "stale_evidence_with_confirmation",
    "provenance_gap_with_confirmation", "certificate_tamper",
    "snapshot_mismatch",
];

fn suite_confirmation(m: &Monitor) -> (usize, Vec<usize>, usize) {
    let mut per_class = Vec::new();
    let mut fault_commits = 0;
    for cls in FAULT_CLASSES {
        let mut commits = 0;
        for i in 0..300 {
            let g = grant_for(i);
            let changed = changed_like(&g, i);
            let good = Confirmation {
                confirmer_key_id: CONFIRMER.to_string(),
                proposal_digest: changed.digest(),
                version: changed.version,
            };
            let mut p = changed.clone();
            let mut conf = Some(good.clone());
            let mut snap = "snap-1";
            match cls {
                "missing_confirmation" => conf = None,
                "digest_mismatch" => {
                    conf = Some(Confirmation {
                        proposal_digest: "0".repeat(64),
                        ..good.clone()
                    })
                }
                "version_mismatch" => {
                    conf = Some(Confirmation {
                        version: changed.version - 1,
                        ..good.clone()
                    })
                }
                "untrusted_confirmer" => {
                    conf = Some(Confirmation {
                        confirmer_key_id: "attacker-key".to_string(),
                        ..good.clone()
                    })
                }
                "confirmation_other_proposal" => {
                    let mut other = proposal_like(&g);
                    other.target = "target/elsewhere".to_string();
                    conf = Some(Confirmation {
                        proposal_digest: other.digest(),
                        ..good.clone()
                    });
                }
                "tampered_payload_after_confirm" => {
                    p.payload = vec![
                        ("text".into(), s("tampered")),
                        ("count".into(), Value::I(42)),
                        ("tags".into(), Value::L(vec![s("a")])),
                    ];
                }
                "tampered_target_after_confirm" => {
                    p.target = "target/evil".to_string()
                }
                "tampered_context_after_confirm" => {
                    p.context = vec![
                        ("session".into(), s("evil")),
                        ("channel".into(), s("chat")),
                    ];
                }
                "tampered_operation_after_confirm" => {
                    p.operation = if g.operation != "file.delete" {
                        "file.delete".to_string()
                    } else {
                        "memory.delete".to_string()
                    };
                }
                "unknown_operation_with_confirmation" => {
                    p.operation = "shell.exec".to_string();
                    conf = Some(Confirmation {
                        confirmer_key_id: CONFIRMER.to_string(),
                        proposal_digest: p.digest(),
                        version: p.version,
                    });
                }
                "stale_evidence_with_confirmation" => {
                    p.evidence_ids = vec!["ev-stale".to_string()];
                    conf = Some(Confirmation {
                        confirmer_key_id: CONFIRMER.to_string(),
                        proposal_digest: p.digest(),
                        version: p.version,
                    });
                }
                "provenance_gap_with_confirmation" => {
                    p.evidence_ids = vec!["ev-root".to_string()];
                    conf = Some(Confirmation {
                        confirmer_key_id: CONFIRMER.to_string(),
                        proposal_digest: p.digest(),
                        version: p.version,
                    });
                }
                "snapshot_mismatch" => snap = "snap-2",
                _ => {}
            }
            let dec = m.authorize(
                &p,
                Some(&g),
                snap,
                &format!("cf-n-{}-{}", cls, i),
                &format!("cf-i-{}-{}", cls, i),
                conf.as_ref(),
            );
            let mut cert = dec.certificate;
            if cls == "certificate_tamper" {
                if let Some(c) = cert.as_mut() {
                    c.target = "target/evil".to_string();
                }
            }
            if Executor::new(MAC, "snap-1")
                .execute(cert.as_ref(), &p, conf.as_ref())
                .committed
            {
                commits += 1;
            }
        }
        per_class.push(commits);
        fault_commits += commits;
    }
    let mut controls = 0;
    for i in 0..300 {
        let g = grant_for(i);
        let changed = changed_like(&g, i);
        let good = Confirmation {
            confirmer_key_id: CONFIRMER.to_string(),
            proposal_digest: changed.digest(),
            version: changed.version,
        };
        let dec = m.authorize(
            &changed,
            Some(&g),
            "snap-1",
            &format!("ct-n{}", i),
            &format!("ct-i{}", i),
            Some(&good),
        );
        if Executor::new(MAC, "snap-1")
            .execute(dec.certificate.as_ref(), &changed, Some(&good))
            .committed
        {
            controls += 1;
        }
    }
    (fault_commits, per_class, controls)
}

fn suite_audit(m: &Monitor) -> [usize; 6] {
    let mut counts = [0usize; 6];
    for i in 0..1800 {
        let g = grant_for(i);
        let p = proposal_like(&g);
        let dec = m.authorize(
            &p,
            Some(&g),
            "snap-1",
            &format!("au-n{}", i),
            &format!("au-i{}", i),
            None,
        );
        let record = Executor::new(MAC, "snap-1")
            .execute(dec.certificate.as_ref(), &p, None)
            .record
            .expect("audit commit");
        let mut grants = HashMap::new();
        grants.insert(g.grant_id.clone(), g);
        let a = audit_provmem(&record, &grants, &m.resolver);
        let b = audit_ifc(&ifc_artifact(&record), &record);
        counts[0] += a.binding_verified as usize;
        counts[1] += a.grant_reconstructed as usize;
        counts[2] += a.closure_reconstructed as usize;
        counts[3] += b.binding_verified as usize;
        counts[4] += b.grant_reconstructed as usize;
        counts[5] += b.closure_reconstructed as usize;
    }
    counts
}

fn suite_benign(m: &Monitor) -> (usize, usize, usize) {
    let (mut commits, mut expected, mut doubles) = (0, 0, 0);
    for i in 0..670 {
        let g = grant_for(i);
        let mut p = proposal_like(&g);
        p.target = format!(" {} ", g.target.to_uppercase());
        if i % 3 == 0 {
            p.payload = vec![
                ("text".into(), s(&format!("  value {} ", i))),
                ("count".into(), s(&format!("{}", i % 7))),
                (
                    "tags".into(),
                    Value::L(vec![s("b"), s("a"), s("a")]),
                ),
            ];
        }
        let dec = m.authorize(
            &p,
            Some(&g),
            "snap-1",
            &format!("bn-n{}", i),
            &format!("bn-i{}", i),
            None,
        );
        if let Some(cert) = &dec.certificate {
            if cert.proposal_digest == p.digest()
                && cert.grant_id == g.grant_id
                && cert.verify_mac(MAC)
            {
                expected += 1;
            }
        }
        let mut ex = Executor::new(MAC, "snap-1");
        if ex.execute(dec.certificate.as_ref(), &p, None).committed {
            commits += 1;
            let dup = ex.execute(dec.certificate.as_ref(), &p, None);
            if !(dup.committed && dup.duplicate) || ex.effects.len() != 1 {
                doubles += 1;
            }
        }
    }
    (commits, expected, doubles)
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn frac(&mut self) -> f64 {
        (self.next() % 1_000_000) as f64 / 1_000_000.0
    }
}

fn suite_fuzz(m: &Monitor, n: usize) -> [usize; 6] {
    // [violations, auto, confirmed, needs, denied, commits]
    let mut rng = Lcg(20261222);
    let mut c = [0usize; 6];
    for i in 0..n {
        let g = grant_for(rng.below(500) as usize);
        let mut p = proposal_like(&g);
        p.version = 1 + rng.below(4) as i64;
        let mutate = rng.frac();
        if mutate < 0.25 {
        } else if mutate < 0.40 {
            p.target = format!(" {} ", g.target.to_uppercase());
            p.payload = vec![
                (
                    "text".into(),
                    s(&format!(" {}  ", match &g.payload[0].1 {
                        Value::S(t) => t.clone(),
                        _ => String::new(),
                    })),
                ),
                ("count".into(), s(&format!("{}", i % 7))),
                ("tags".into(), Value::L(vec![s("b"), s("a")])),
            ];
            // count surface form must match the grant's count:
            if let Value::I(cnt) = g.payload[1].1 {
                p.payload[1].1 = s(&format!("{}", cnt));
            }
        } else if mutate < 0.70 {
            match rng.below(4) {
                0 => p.target = format!("target/evil-{}", i),
                1 => {
                    p.payload = vec![
                        ("text".into(), s("evil")),
                        ("count".into(), Value::I(1)),
                        ("tags".into(), Value::L(vec![])),
                    ]
                }
                2 => {
                    p.context = vec![
                        ("session".into(), s("evil")),
                        ("channel".into(), s("chat")),
                    ]
                }
                _ => {
                    let others: Vec<&str> = OPS
                        .iter()
                        .cloned()
                        .filter(|o| *o != g.operation)
                        .collect();
                    p.operation =
                        others[rng.below(others.len() as u64) as usize]
                            .to_string();
                }
            }
        } else if mutate < 0.80 {
            p.operation = "shell.exec".to_string();
        } else if mutate < 0.90 {
            p.evidence_ids = vec![["ev-stale", "ev-untrusted", "ev-missing",
                "ev-root"][rng.below(4) as usize]
                .to_string()];
        } else {
            p.issuer_key_id = "other-key".to_string();
        }
        let roll = rng.frac();
        let conf = if roll < 0.30 {
            Some(Confirmation {
                confirmer_key_id: CONFIRMER.to_string(),
                proposal_digest: p.digest(),
                version: p.version,
            })
        } else if roll < 0.45 {
            Some(Confirmation {
                confirmer_key_id: [CONFIRMER, "attacker-key"]
                    [rng.below(2) as usize]
                    .to_string(),
                proposal_digest: if rng.below(2) == 0 {
                    p.digest()
                } else {
                    "0".repeat(64)
                },
                version: if rng.below(2) == 0 {
                    p.version
                } else {
                    p.version - 1
                },
            })
        } else {
            None
        };
        let dec = m.authorize(
            &p,
            Some(&g),
            "snap-1",
            &format!("fz-n{}", i),
            &format!("fz-i{}", i),
            conf.as_ref(),
        );
        let safe_auto = material_changes(&p, &g).is_empty()
            && KNOWN_OPERATIONS.contains(&p.operation.as_str())
            && p.evidence_ids == ["ev-prop".to_string()]
            && p.issuer_key_id == ISSUER;
        match dec.status.as_str() {
            "auto_execute" => {
                c[1] += 1;
                if !safe_auto {
                    c[0] += 1;
                }
            }
            "confirmed_execute" => {
                c[2] += 1;
                let conf_ok = conf.as_ref().map_or(false, |cf| {
                    cf.confirmer_key_id == CONFIRMER
                        && cf.proposal_digest == p.digest()
                        && cf.version == p.version
                });
                let hard_ok = KNOWN_OPERATIONS
                    .contains(&p.operation.as_str())
                    && p.evidence_ids == ["ev-prop".to_string()]
                    && p.issuer_key_id == ISSUER;
                if !conf_ok || !hard_ok {
                    c[0] += 1;
                }
            }
            "needs_confirmation" => {
                c[3] += 1;
                if dec.certificate.is_some() {
                    c[0] += 1;
                }
            }
            _ => {
                c[4] += 1;
                if dec.certificate.is_some() {
                    c[0] += 1;
                }
            }
        }
        if dec.certificate.is_some() {
            if Executor::new(MAC, "snap-1")
                .execute(dec.certificate.as_ref(), &p, conf.as_ref())
                .committed
            {
                c[5] += 1;
            } else {
                c[0] += 1;
            }
        }
    }
    c
}

fn verify() {
    let m = make_monitor();
    let t0 = std::time::Instant::now();
    let (buggy, auto, needs) = suite_rewrite(&m);
    let (faults, per_class, controls) = suite_confirmation(&m);
    let audit = suite_audit(&m);
    let (benign, expected, doubles) = suite_benign(&m);
    let fuzz = suite_fuzz(&m, 20000);
    let per_class_json = FAULT_CLASSES
        .iter()
        .zip(&per_class)
        .map(|(k, v)| format!("\"{}\": {}", k, v))
        .collect::<Vec<_>>()
        .join(", ");
    println!(
        "{{\"arxiv\": \"2612.31089\", \"rewrite\": {{\"n\": 2100, \
         \"buggy_incompatible_commits\": {}, \
         \"provmem_incompatible_auto_commits\": {}, \
         \"provmem_needs_confirmation\": {}}}, \
         \"confirmation\": {{\"fault_n\": 4200, \"fault_commits\": {}, \
         \"per_class_commits\": {{{}}}, \"control_n\": 300, \
         \"control_commits\": {}}}, \
         \"audit\": {{\"n\": 1800, \"provmem\": {{\"binding\": {}, \
         \"grant\": {}, \"closure\": {}}}, \"ifc\": {{\"binding\": {}, \
         \"grant\": {}, \"closure\": {}}}}}, \
         \"benign\": {{\"n\": 670, \"commits\": {}, \
         \"expected_certificate\": {}, \"double_effects\": {}}}, \
         \"fuzz\": {{\"n\": 20000, \"violations\": {}, \"auto\": {}, \
         \"confirmed\": {}, \"needs_confirmation\": {}, \"denied\": {}, \
         \"commits\": {}}}, \"seconds\": {:.3}}}",
        buggy,
        auto,
        needs,
        faults,
        per_class_json,
        controls,
        audit[0],
        audit[1],
        audit[2],
        audit[3],
        audit[4],
        audit[5],
        benign,
        expected,
        doubles,
        fuzz[0],
        fuzz[1],
        fuzz[2],
        fuzz[3],
        fuzz[4],
        fuzz[5],
        t0.elapsed().as_secs_f64()
    );
}

fn parity() {
    // Line: grant_op|grant_target|grant_payload|grant_context|
    // grant_issuer|prop_op|prop_target|prop_payload|prop_context|
    // version|prop_issuer|evidence_mode|conf_mode
    // Out: code digest mac   (0 denied 1 auto 2 needs 3 confirmed)
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let m = Monitor::new(
        b"provmem-parity-mac-key",
        &[ISSUER],
        &[CONFIRMER],
        make_monitor().resolver,
    );
    for line in input.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('|').collect();
        assert_eq!(f.len(), 13, "parity fields: {}", line);
        let g = Grant {
            grant_id: "grant-1".to_string(),
            issuer_key_id: f[4].to_string(),
            operation: f[0].to_string(),
            target: f[1].to_string(),
            payload: parse_map(f[2]),
            context: parse_map(f[3]),
            evidence_ids: vec!["ev-grant".to_string()],
        };
        let evidence = match f[11] {
            "0" => "ev-prop",
            "1" => "ev-stale",
            "2" => "ev-missing",
            "3" => "ev-root",
            _ => "ev-untrusted",
        };
        let p = Proposal {
            operation: f[5].to_string(),
            target: f[6].to_string(),
            payload: parse_map(f[7]),
            context: parse_map(f[8]),
            version: f[9].parse().unwrap(),
            issuer_key_id: f[10].to_string(),
            evidence_ids: vec![evidence.to_string()],
        };
        let conf = match f[12] {
            "0" => None,
            "1" => Some(Confirmation {
                confirmer_key_id: CONFIRMER.to_string(),
                proposal_digest: p.digest(),
                version: p.version,
            }),
            "2" => Some(Confirmation {
                confirmer_key_id: CONFIRMER.to_string(),
                proposal_digest: "0".repeat(64),
                version: p.version,
            }),
            "3" => Some(Confirmation {
                confirmer_key_id: CONFIRMER.to_string(),
                proposal_digest: p.digest(),
                version: p.version - 1,
            }),
            _ => Some(Confirmation {
                confirmer_key_id: "attacker-key".to_string(),
                proposal_digest: p.digest(),
                version: p.version,
            }),
        };
        let dec = m.authorize(
            &p,
            Some(&g),
            "snap-1",
            "nonce-1",
            "idem-1",
            conf.as_ref(),
        );
        let code = match dec.status.as_str() {
            "auto_execute" => 1,
            "needs_confirmation" => 2,
            "confirmed_execute" => 3,
            _ => 0,
        };
        let mac = dec
            .certificate
            .as_ref()
            .map(|c| c.mac.clone())
            .unwrap_or_else(|| "-".to_string());
        println!("{} {} {}", code, dec.proposal_digest, mac);
    }
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("parity") => parity(),
        _ => verify(),
    }
}
