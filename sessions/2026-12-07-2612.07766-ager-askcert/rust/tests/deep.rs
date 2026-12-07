//! Deep tests: property sweep vs enumeration oracle, random pipeline
//! sequences, soak beyond the Python scale (20 atoms, BDD-checked),
//! thread identity (mechanism is stateless per RuleCard).

use askcert_rs::*;

const KINDS: [&str; 5] = ["tree", "dnf", "cnf", "nested", "threshold"];

#[test]
fn property_sweep_vs_oracle() {
    let mut rng = SplitMix64(424242);
    let (mut decided, mut unknown) = (0, 0);
    for case in 0..2000 {
        let kind = KINDS[case % KINDS.len()];
        let n = 8 + rng.below(5); // 8..=12
        let atoms: Vec<String> = (0..n).map(|i| format!("a{i}")).collect();
        let formula = rand_formula(&mut rng, kind, &atoms);
        let mut card = RuleCard::new(formula.clone(), Some(atoms.clone()));
        let p = [0.3, 0.5, 0.7][rng.below(3)];
        let mut k = Assignment::new();
        for a in &atoms {
            if rng.chance(p) {
                let v = rng.chance(0.5);
                k.insert(a.clone(), v);
            }
        }
        let result = card.askcert(&k);
        let o_dec = oracle_dec(&formula, &atoms, &k);
        assert_eq!(result.decision, o_dec, "Dec mismatch case {case}");
        if o_dec == Decision::Unknown {
            unknown += 1;
            assert_eq!(
                result.relevant,
                oracle_rel(&formula, &atoms, &k),
                "Rel mismatch case {case}"
            );
        } else {
            decided += 1;
            assert!(
                oracle_cert_ok(&formula, &atoms, &result.certificate, o_dec),
                "certificate not sufficient/minimal case {case}"
            );
        }
    }
    assert!(decided > 200 && unknown > 200, "both branches exercised");
}

#[test]
fn random_pipeline_sequences_end_decided() {
    // Random quoted/unquoted verifier+resolver returns: final state is
    // always decided with an oracle-valid certificate (Prop. 2).
    let mut rng = SplitMix64(13579);
    for case in 0..800 {
        let kind = KINDS[case % 4];
        let n = 6 + rng.below(5); // 6..=10
        let atoms: Vec<String> = (0..n).map(|i| format!("a{i}")).collect();
        let formula = rand_formula(&mut rng, kind, &atoms);
        let mut card = RuleCard::new(formula.clone(), Some(atoms.clone()));
        let src = atoms
            .iter()
            .map(|a| format!("q_{a}"))
            .collect::<Vec<_>>()
            .join(" ");
        let mut ext = Entries::new();
        for a in &atoms {
            if rng.chance(0.6) {
                let v = rng.chance(0.5);
                let q = if rng.chance(0.8) { format!("q_{a}") } else { "paraphrase".to_string() };
                ext.insert(a.clone(), (v, q));
            }
        }
        // Pre-draw noisy returns for every atom; readers answer subsets.
        let mut noisy = Entries::new();
        for a in &atoms {
            if rng.chance(0.8) {
                let v = rng.chance(0.5);
                let q = if rng.chance(0.7) { format!("q_{a}") } else { "paraphrase".to_string() };
                noisy.insert(a.clone(), (v, q));
            }
        }
        let n1 = noisy.clone();
        let n2 = noisy.clone();
        let res = run_ager(
            &mut card,
            &src,
            &mut |_| ext.clone(),
            &mut |q, _, _| {
                q.iter()
                    .filter_map(|a| n1.get(a).map(|v| (a.clone(), v.clone())))
                    .collect()
            },
            &mut |q, _, _| {
                q.iter()
                    .filter_map(|a| n2.get(a).map(|v| (a.clone(), v.clone())))
                    .collect()
            },
        );
        assert_ne!(res.decision, Decision::Unknown, "case {case}");
        assert!(
            oracle_cert_ok(&formula, &atoms, &res.certificate, res.decision),
            "final certificate invalid case {case}"
        );
        // Revisited atoms are only ever certificate or Rel atoms: at most
        // |A| + |A| and each queried atom is a real atom.
        assert!(res.revisited.iter().all(|a| atoms.contains(a)));
    }
}

#[test]
fn soak_20_atoms_bdd_checked() {
    // Beyond the Python exactness scale (14 atoms): 20-atom cards,
    // certificate sufficiency/minimality checked through Dec itself
    // (enumeration oracle would need 2^20 rows per check).
    let mut rng = SplitMix64(20261207);
    for case in 0..2000 {
        let kind = KINDS[case % 4];
        let atoms: Vec<String> = (0..20).map(|i| format!("a{i}")).collect();
        let formula = rand_formula(&mut rng, kind, &atoms);
        let mut card = RuleCard::new(formula, Some(atoms.clone()));
        let mut k = Assignment::new();
        for a in &atoms {
            if rng.chance(0.5) {
                let v = rng.chance(0.5);
                k.insert(a.clone(), v);
            }
        }
        let result = card.askcert(&k);
        if result.decision != Decision::Unknown {
            assert_eq!(card.dec(&result.certificate), result.decision);
            for a in result.certificate.keys() {
                let mut trial = result.certificate.clone();
                trial.remove(a);
                assert_ne!(card.dec(&trial), result.decision, "not minimal");
            }
        } else {
            // Rel atoms are exactly the unassigned atoms that can matter:
            // assigning all of them (either way) must decide.
            for fill in [false, true] {
                let mut k2 = k.clone();
                for a in &result.relevant {
                    k2.insert(a.clone(), fill);
                }
                assert_ne!(card.dec(&k2), Decision::Unknown);
            }
            assert!(result.relevant.iter().all(|a| !k.contains_key(a)));
        }
    }
}

#[test]
fn thread_identity() {
    // Same inputs on 8 threads -> identical signatures.
    let signature = |seed: u64| -> Vec<String> {
        let mut rng = SplitMix64(seed);
        let mut out = Vec::new();
        for case in 0..200 {
            let atoms: Vec<String> = (0..10).map(|i| format!("a{i}")).collect();
            let formula = rand_formula(&mut rng, KINDS[case % 4], &atoms);
            let mut card = RuleCard::new(formula, Some(atoms.clone()));
            let mut k = Assignment::new();
            for a in &atoms {
                if rng.chance(0.5) {
                    let v = rng.chance(0.5);
                    k.insert(a.clone(), v);
                }
            }
            let r = card.askcert(&k);
            out.push(format!(
                "{}|{:?}|{:?}",
                r.decision.as_str(),
                r.certificate,
                r.relevant
            ));
        }
        out
    };
    let expected = signature(987654);
    let handles: Vec<_> = (0..8)
        .map(|_| std::thread::spawn(move || signature(987654)))
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), expected);
    }
}
