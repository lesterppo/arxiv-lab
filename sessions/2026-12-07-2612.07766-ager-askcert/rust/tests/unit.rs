//! Unit tests per mechanism: Dec/Rel/certificate, Ground, Revise,
//! Commit, pipeline stages, formula parser.

use askcert_rs::*;

fn assign(pairs: &[(&str, bool)]) -> Assignment {
    pairs.iter().map(|(a, v)| (a.to_string(), *v)).collect()
}

fn entries(pairs: &[(&str, bool, &str)]) -> Entries {
    pairs
        .iter()
        .map(|(a, v, q)| (a.to_string(), (*v, q.to_string())))
        .collect()
}

#[test]
fn dec_rel_certificate_hand_checked() {
    // f = (a & b) | (c & !d)
    let f = or(vec![
        and(vec![var("a"), var("b")]),
        and(vec![var("c"), not(var("d"))]),
    ]);
    let mut card = RuleCard::new(f, None);
    let r = card.askcert(&assign(&[("a", true), ("b", true), ("c", false)]));
    assert_eq!(r.decision, Decision::True);
    assert_eq!(r.certificate, assign(&[("a", true), ("b", true)]));
    let r = card.askcert(&assign(&[("a", true)]));
    assert_eq!(r.decision, Decision::Unknown);
    assert_eq!(r.relevant, vec!["b", "c", "d"]);
    assert_eq!(card.dec(&assign(&[("a", false), ("c", false)])), Decision::False);
    let r = card.askcert(&assign(&[("a", false), ("c", false)]));
    assert_eq!(r.certificate, assign(&[("a", false), ("c", false)]));
    // UNKNOWN is not FALSE; empty evidence decides nothing here.
    assert_eq!(card.dec(&Assignment::new()), Decision::Unknown);
}

#[test]
fn irrelevant_atoms_excluded() {
    let f = and(vec![var("employed"), var("licence")]);
    let mut card = RuleCard::new(
        f,
        Some(vec![
            "employed".into(),
            "licence".into(),
            "shoe_size".into(),
        ]),
    );
    let r = card.askcert(&assign(&[
        ("employed", true),
        ("licence", true),
        ("shoe_size", true),
    ]));
    assert_eq!(
        r.certificate,
        assign(&[("employed", true), ("licence", true)])
    );
    assert_eq!(card.relevant(&Assignment::new()), vec!["employed", "licence"]);
}

#[test]
fn ground_rejects_unquoted() {
    let src = "The applicant is employed. The applicant has a licence.";
    let (k, pi, rej) = ground(
        src,
        &entries(&[
            ("employed", true, "The applicant is employed."),
            ("licence", true, "holds a licence"),
            ("resident", false, ""),
        ]),
    );
    assert_eq!(k, assign(&[("employed", true)]));
    assert_eq!(pi["employed"], "quoted");
    assert_eq!(rej, vec!["licence", "resident"]);
    assert!(!k.contains_key("licence")); // unknown, not 0
}

#[test]
fn revise_accepts_only_quoted() {
    let src = "The applicant is employed. The applicant has a licence.";
    let k = assign(&[("employed", true)]);
    let pi: Provenance = [("employed".to_string(), "quoted".to_string())]
        .into_iter()
        .collect();
    let (k2, _, acc, rej) = revise(&k, &pi, src, &entries(&[("employed", false, "paraphrase")]));
    assert_eq!(k2, k);
    assert!(acc.is_empty() && rej == vec!["employed"]);
    let (k3, pi3, acc3, _) = revise(
        &k,
        &pi,
        src,
        &entries(&[("employed", false, "The applicant has a licence.")]),
    );
    assert_eq!(k3, assign(&[("employed", false)]));
    assert_eq!(pi3["employed"], "revised");
    assert_eq!(acc3, vec!["employed"]);
}

#[test]
fn commit_keeps_unquoted_and_defaults_only_q() {
    let src = "The applicant is employed.";
    let q = vec!["employed".to_string(), "licence".to_string()];
    let (k, pi, defaulted) = commit(
        &Assignment::new(),
        &Provenance::new(),
        src,
        &entries(&[("employed", true, "paraphrase")]),
        &q,
    );
    assert_eq!(k, assign(&[("employed", true), ("licence", false)]));
    assert_eq!(pi["employed"], "assumed");
    assert_eq!(pi["licence"], "assumed");
    assert_eq!(defaulted, vec!["licence"]);
    // Atoms outside Q are never defaulted.
    let (k2, _, d2) = commit(
        &assign(&[("resident", true)]),
        &Provenance::new(),
        src,
        &Entries::new(),
        &["employed".to_string()],
    );
    assert_eq!(k2, assign(&[("resident", true), ("employed", false)]));
    assert_eq!(d2, vec!["employed"]);
}

#[test]
fn pipeline_verify_then_flip() {
    let src = "The applicant is employed. The applicant has a licence.";
    let mut card = RuleCard::new(and(vec![var("employed"), var("licence")]), None);
    let ext = entries(&[
        ("employed", true, "The applicant is employed."),
        ("licence", true, "The applicant has a licence."),
    ]);
    let rev = entries(&[("employed", false, "The applicant has a licence.")]);
    let res = run_ager(
        &mut card,
        src,
        &mut |_| ext.clone(),
        &mut |_, _, _| rev.clone(),
        &mut |_, _, _| Entries::new(),
    );
    assert_eq!(res.decision, Decision::False);
    assert_eq!(res.certificate, assign(&[("employed", false)]));
    assert_eq!(res.revisited, vec!["employed", "licence"]);
    assert_eq!(res.provenance["employed"], "revised");
}

#[test]
fn pipeline_resolve_unknown_with_defaults() {
    let src = "q_a q_b";
    let mut card = RuleCard::new(and(vec![var("a"), var("b")]), None);
    let ext = entries(&[("a", true, "q_a")]);
    let res = run_ager(
        &mut card,
        src,
        &mut |_| ext.clone(),
        &mut |_, _, _| Entries::new(),
        &mut |_, _, _| Entries::new(), // resolver silent -> targeted default
    );
    assert_eq!(res.decision, Decision::False);
    assert_eq!(res.certificate, assign(&[("b", false)]));
    assert_eq!(res.revisited, vec!["b"]);
    assert_eq!(res.provenance["b"], "assumed");
}

#[test]
fn formula_parser_roundtrip() {
    let f = parse_formula("or(and(var(a);var(b));and(var(c);not(var(d))))");
    let mut card = RuleCard::new(f.clone(), None);
    assert_eq!(card.dec(&assign(&[("a", true), ("b", true)])), Decision::True);
    let f2 = parse_formula("implies(var(a);iff(var(b);xor(var(c);const(1))))");
    let w = assign(&[("a", true), ("b", true), ("c", false)]);
    assert!(evaluate(&f2, &w));
    assert_eq!(atoms_of(&f), vec!["a", "b", "c", "d"]);
}
