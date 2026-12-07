//! Verify binary: mirrors the Python session experiments.
//!   askcert verify [parity_cases.txt]
//! Exactness sweep vs enumeration oracle, provenance/asymmetry checks,
//! simulated noisy-reader study (equal-error reader, same parameters as
//! Python: drop 0.30, flip 0.12, quote-pass 0.90, 12-atom DNF cards),
//! and the Python-vs-Rust parity sweep when a parity file is given.

use askcert_rs::*;
use std::collections::BTreeMap;

fn exactness(n_cases: usize, seed: u64) -> (usize, usize, usize) {
    let mut rng = SplitMix64(seed);
    let kinds = [
        "tree", "tree", "tree", "tree", "tree", "tree", "tree", "tree",
        "tree", "tree", "tree", "tree", "tree", "tree", "dnf", "dnf",
        "dnf", "dnf", "dnf", "dnf", "dnf", "dnf", "dnf", "dnf", "cnf",
        "cnf", "cnf", "cnf", "cnf", "cnf", "cnf", "cnf", "nested",
        "nested", "nested", "nested", "nested", "nested", "threshold",
        "threshold",
    ];
    let (mut decided, mut unknown, mut mismatches) = (0, 0, 0);
    for case in 0..n_cases {
        let kind = kinds[case % kinds.len()];
        let n = 8 + rng.below(5); // 8..=12 (oracle enumeration bound)
        let atoms: Vec<String> = (0..n).map(|i| format!("a{i}")).collect();
        let formula = rand_formula(&mut rng, kind, &atoms);
        let mut card = RuleCard::new(formula.clone(), Some(atoms.clone()));
        let p_assign = [0.3, 0.5, 0.7][rng.below(3)];
        let mut k = Assignment::new();
        for a in &atoms {
            if rng.chance(p_assign) {
                let v = rng.chance(0.5);
                k.insert(a.clone(), v);
            }
        }
        let result = card.askcert(&k);
        let o_dec = oracle_dec(&formula, &atoms, &k);
        if result.decision != o_dec {
            mismatches += 1;
        }
        match o_dec {
            Decision::Unknown => {
                unknown += 1;
                if result.relevant != oracle_rel(&formula, &atoms, &k) {
                    mismatches += 1;
                }
            }
            _ => {
                decided += 1;
                if !oracle_cert_ok(&formula, &atoms, &result.certificate, o_dec) {
                    mismatches += 1;
                }
                if !result
                    .certificate
                    .iter()
                    .all(|(a, v)| k.get(a) == Some(v))
                {
                    mismatches += 1;
                }
            }
        }
        // Pipeline with silent readers must end decided, valid certificate.
        let src = atoms
            .iter()
            .map(|a| format!("q_{a}"))
            .collect::<Vec<_>>()
            .join(" ");
        let ext: Entries = k
            .iter()
            .map(|(a, v)| (a.clone(), (*v, format!("q_{a}"))))
            .collect();
        let res = run_ager(
            &mut card,
            &src,
            &mut |_| ext.clone(),
            &mut |_, _, _| Entries::new(),
            &mut |_, _, _| Entries::new(),
        );
        if res.decision == Decision::Unknown
            || !oracle_cert_ok(&formula, &atoms, &res.certificate, res.decision)
        {
            mismatches += 1;
        }
    }
    (decided, unknown, mismatches)
}

fn asymmetry() -> usize {
    let mut checks = 0;
    let mut check = |cond: bool| {
        assert!(cond);
        checks += 1;
    };
    let src = "The applicant is employed. The applicant has a licence.";
    let ext: Entries = [
        ("employed".to_string(), (true, "The applicant is employed.".to_string())),
        ("licence".to_string(), (true, "holds a licence".to_string())),
    ]
    .into_iter()
    .collect();
    let (k, pi, rej) = ground(src, &ext);
    check(k.len() == 1 && k["employed"] && rej == vec!["licence".to_string()]);
    let rev: Entries = [("employed".to_string(), (false, "paraphrase".to_string()))]
        .into_iter()
        .collect();
    let (k2, _, acc, _) = revise(&k, &pi, src, &rev);
    check(k2["employed"] && acc.is_empty());
    let rev2: Entries = [(
        "employed".to_string(),
        (false, "The applicant has a licence.".to_string()),
    )]
    .into_iter()
    .collect();
    let (k3, pi3, acc3, _) = revise(&k, &pi, src, &rev2);
    check(!k3["employed"] && pi3["employed"] == "revised" && acc3.len() == 1);
    let returns: Entries = [("employed".to_string(), (true, "paraphrase".to_string()))]
        .into_iter()
        .collect();
    let q = vec!["employed".to_string(), "licence".to_string()];
    let (k4, pi4, defaulted) = commit(&Assignment::new(), &Provenance::new(), src, &returns, &q);
    check(k4["employed"] && !k4["licence"]);
    check(pi4["employed"] == "assumed" && pi4["licence"] == "assumed");
    check(defaulted == vec!["licence".to_string()]);
    // Quoted revision flips the pipeline decision.
    let mut card = RuleCard::new(and(vec![var("employed"), var("licence")]), None);
    let full_ext: Entries = [
        ("employed".to_string(), (true, "The applicant is employed.".to_string())),
        ("licence".to_string(), (true, "The applicant has a licence.".to_string())),
    ]
    .into_iter()
    .collect();
    let res = run_ager(
        &mut card,
        src,
        &mut |_| full_ext.clone(),
        &mut |_, _, _| rev2.clone(),
        &mut |_, _, _| Entries::new(),
    );
    check(res.decision == Decision::False);
    check(res.certificate.len() == 1 && !res.certificate["employed"]);
    checks
}

fn reader_outcomes(
    rng: &mut SplitMix64,
    atoms: &[String],
    w: &Assignment,
    drop: f64,
    flip: f64,
) -> Entries {
    let mut out = Entries::new();
    for a in atoms {
        if rng.chance(drop) {
            continue;
        }
        let v = if rng.chance(flip) { !w[a] } else { w[a] };
        let q = if rng.chance(0.90) {
            format!("Fact {a} is {}.", i32::from(w[a]))
        } else {
            format!("Fact {a} is {} (paraphrase).", i32::from(v))
        };
        out.insert(a.clone(), (v, q));
    }
    out
}

fn finish(card: &mut RuleCard, k: &Assignment, pi: &Provenance, src: &str) -> Decision {
    let r = card.askcert(k);
    if r.decision == Decision::Unknown {
        let (k2, _, _) = commit(k, pi, src, &Entries::new(), &r.relevant);
        card.askcert(&k2).decision
    } else {
        r.decision
    }
}

fn reinspect_arm(
    card: &mut RuleCard,
    k0: &Assignment,
    pi0: &Provenance,
    src: &str,
    query: &[String],
    re_out: &Entries,
) -> Decision {
    let assigned: Vec<String> = query.iter().filter(|a| k0.contains_key(*a)).cloned().collect();
    let unassigned: Vec<String> =
        query.iter().filter(|a| !k0.contains_key(*a)).cloned().collect();
    let rev: Entries = assigned
        .iter()
        .filter_map(|a| re_out.get(a).map(|v| (a.clone(), v.clone())))
        .collect();
    let (k, pi, _, _) = revise(k0, pi0, src, &rev);
    let ret: Entries = unassigned
        .iter()
        .filter_map(|a| re_out.get(a).map(|v| (a.clone(), v.clone())))
        .collect();
    let (k, pi, _) = commit(&k, &pi, src, &ret, &unassigned);
    finish(card, &k, &pi, src)
}

/// Returns (accuracy per arm, mean revisited per arm).
fn simulate(n_cases: usize, seed: u64) -> (BTreeMap<&'static str, f64>, BTreeMap<&'static str, f64>) {
    let mut rng = SplitMix64(seed);
    let arms = ["none", "ager", "exhaustive", "random"];
    let mut correct: BTreeMap<&str, usize> = arms.iter().map(|a| (*a, 0)).collect();
    let mut revisited: BTreeMap<&str, usize> = arms.iter().map(|a| (*a, 0)).collect();
    for _ in 0..n_cases {
        let atoms: Vec<String> = (0..12).map(|i| format!("a{i}")).collect();
        let formula = rand_formula(&mut rng, "dnf", &atoms);
        let mut card = RuleCard::new(formula.clone(), Some(atoms.clone()));
        let w: Assignment = atoms.iter().map(|a| (a.clone(), rng.chance(0.5))).collect();
        let src = atoms
            .iter()
            .map(|a| format!("Fact {a} is {}.", i32::from(w[a])))
            .collect::<Vec<_>>()
            .join(" ");
        let truth = evaluate(&formula, &w);
        let ext = reader_outcomes(&mut rng, &atoms, &w, 0.30, 0.12);
        let re_out = reader_outcomes(&mut rng, &atoms, &w, 0.30, 0.12);
        let (k0, pi0, _) = ground(&src, &ext);

        let d = finish(&mut card, &k0, &pi0, &src);
        *correct.get_mut("none").unwrap() += usize::from((d == Decision::True) == truth);

        let re1 = re_out.clone();
        let re2 = re_out.clone();
        let res = run_ager(
            &mut card,
            &src,
            &mut |_| ext.clone(),
            &mut |q, _, _| {
                q.iter()
                    .filter_map(|a| re1.get(a).map(|v| (a.clone(), v.clone())))
                    .collect()
            },
            &mut |q, _, _| {
                q.iter()
                    .filter_map(|a| re2.get(a).map(|v| (a.clone(), v.clone())))
                    .collect()
            },
        );
        *correct.get_mut("ager").unwrap() += usize::from((res.decision == Decision::True) == truth);
        *revisited.get_mut("ager").unwrap() += res.revisited.len();
        let m = res.revisited.len().min(atoms.len());

        let d = reinspect_arm(&mut card, &k0, &pi0, &src, &atoms, &re_out);
        *correct.get_mut("exhaustive").unwrap() += usize::from((d == Decision::True) == truth);
        *revisited.get_mut("exhaustive").unwrap() += atoms.len();

        let query = rng.sample(&atoms, m);
        let d = reinspect_arm(&mut card, &k0, &pi0, &src, &query, &re_out);
        *correct.get_mut("random").unwrap() += usize::from((d == Decision::True) == truth);
        *revisited.get_mut("random").unwrap() += m;
    }
    let acc = arms
        .iter()
        .map(|a| (*a, correct[a] as f64 / n_cases as f64))
        .collect();
    let rev = arms
        .iter()
        .map(|a| (*a, revisited[a] as f64 / n_cases as f64))
        .collect();
    (acc, rev)
}

fn parse_entries(s: &str) -> BTreeMap<String, (bool, bool)> {
    if s.is_empty() {
        return BTreeMap::new();
    }
    s.split(',')
        .map(|e| {
            let (a, rest) = e.split_once('=').unwrap();
            let (v, q) = rest.split_once(':').unwrap();
            (a.to_string(), (v == "1", q == "1"))
        })
        .collect()
}

fn parity(path: &str) -> (usize, usize) {
    let text = std::fs::read_to_string(path).expect("read parity file");
    let (mut cases, mut mismatches) = (0, 0);
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        cases += 1;
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 6, "parity line fields");
        let formula = parse_formula(f[0]);
        let atoms: Vec<String> = f[1].split(',').map(str::to_string).collect();
        let mut card = RuleCard::new(formula, Some(atoms));
        let ext_e = parse_entries(f[2]);
        let ver_e = parse_entries(f[3]);
        let res_e = parse_entries(f[4]);
        let src = [&ext_e, &ver_e, &res_e]
            .iter()
            .flat_map(|e| e.iter())
            .filter(|(_, (_, q))| *q)
            .map(|(a, _)| format!("q_{a}"))
            .collect::<Vec<_>>()
            .join(" ");
        let materialize = |e: &BTreeMap<String, (bool, bool)>| -> Entries {
            e.iter()
                .map(|(a, (v, q))| {
                    (
                        a.clone(),
                        (*v, if *q { format!("q_{a}") } else { format!("bad_{a}") }),
                    )
                })
                .collect()
        };
        let ext = materialize(&ext_e);
        let ver = materialize(&ver_e);
        let resd = materialize(&res_e);
        let res = run_ager(
            &mut card,
            &src,
            &mut |_| ext.clone(),
            &mut |q, _, _| {
                q.iter()
                    .filter_map(|a| ver.get(a).map(|v| (a.clone(), v.clone())))
                    .collect()
            },
            &mut |q, _, _| {
                q.iter()
                    .filter_map(|a| resd.get(a).map(|v| (a.clone(), v.clone())))
                    .collect()
            },
        );
        let fmt_assign = |m: &Assignment| {
            m.iter()
                .map(|(a, v)| format!("{a}={}", i32::from(*v)))
                .collect::<Vec<_>>()
                .join(",")
        };
        let got = [
            res.decision.as_str().to_string(),
            fmt_assign(&res.certificate),
            fmt_assign(&res.k),
            res.provenance
                .iter()
                .map(|(a, p)| format!("{a}={p}"))
                .collect::<Vec<_>>()
                .join(","),
            res.revisited.join(","),
        ]
        .join(";");
        if got != f[5] {
            mismatches += 1;
            if mismatches <= 3 {
                eprintln!("parity mismatch:\n  got {got}\n  exp {}", f[5]);
            }
        }
    }
    (cases, mismatches)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(args.get(1).map(String::as_str) == Some("verify"), "usage: askcert verify [parity_cases.txt]");

    let (decided, unknown, mismatches) = exactness(3000, 20261207);
    println!("exactness cases=3000 decided={decided} unknown={unknown} mismatches={mismatches}");
    assert_eq!(mismatches, 0);

    let checks = asymmetry();
    println!("asymmetry checks={checks} all pass");

    let (acc, rev) = simulate(6000, 777);
    for arm in ["none", "ager", "exhaustive", "random"] {
        println!("sim {arm} accuracy={:.4} mean_revisited={:.2}", acc[arm], rev[arm]);
    }
    let fewer = 1.0 - rev["ager"] / rev["exhaustive"];
    println!("sim ager_minus_exhaustive_pp={:.2} pct_fewer_revisited={:.1}",
             100.0 * (acc["ager"] - acc["exhaustive"]), 100.0 * fewer);
    assert!(acc["ager"] >= acc["exhaustive"] - 0.01, "S1");
    assert!(acc["ager"] >= acc["none"] + 0.02, "S2");
    assert!(fewer >= 0.15, "S3");
    assert!(acc["ager"] > acc["random"], "S4");

    if let Some(path) = args.get(2) {
        let (cases, mismatches) = parity(path);
        println!("parity cases={cases} mismatches={mismatches}");
        assert_eq!(mismatches, 0);
    }
    println!("VERIFY PASS");
}
