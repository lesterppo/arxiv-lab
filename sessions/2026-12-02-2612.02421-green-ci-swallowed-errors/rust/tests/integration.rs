//! Integration tests for contract-witness (arXiv:2612.02421).
//!
//! Layers, all run live by `cargo test`:
//!  (a) corpus checks — extraction + classification + witness outcomes;
//!  (b) unit tests per mechanism (lattice, classifier, extractor, gates);
//!  (c) property sweeps — random handler chains vs the oracle, random
//!      docstrings, exhaustive small chains;
//!  (d) soak — 100k random functions through detector + gates;
//!  (e) thread identity — the pure functions give identical results
//!      across threads (statelessness check).

use contract_witness::contract::{extract, ExtractError};
use contract_witness::corpus::{corpus, correct_functions, wrong_repairs};
use contract_witness::gate::{self, GateDecision};
use contract_witness::handler::{
    catches, classify, depth, has_broad_handler_warning, known_types, parent_of,
    raise_in, supertypes, FunctionModel, Handler, HandlerAction, PropagationVerdict,
    RaiseOutcome,
};
use contract_witness::witness::{self, WitnessOutcome};
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;

// ---------- (a) corpus ----------

#[test]
fn corpus_extraction_recovers_every_contract() {
    for c in corpus() {
        let ct = extract(c.docstring).unwrap_or_else(|e| {
            panic!("{}: extraction failed {:?}", c.id, e)
        });
        assert_eq!(ct.exception, c.contract_exception, "{}", c.id);
        assert!(ct.explicit_propagate, "{}: not explicit", c.id);
    }
}

#[test]
fn corpus_classifier_matches_ground_truth() {
    for c in corpus() {
        assert_eq!(
            classify(&c.function, c.contract_exception),
            c.ground_truth,
            "{}",
            c.id
        );
    }
}

#[test]
fn corpus_wrong_repairs_fail_witness_correct_pass() {
    for c in wrong_repairs() {
        let ct = extract(c.docstring).unwrap();
        let w = witness::generate(&ct, &c.function.name);
        assert_eq!(
            witness::execute(&w, &c.function),
            WitnessOutcome::FailSwallowed,
            "{}",
            c.id
        );
    }
    for c in correct_functions() {
        let ct = extract(c.docstring).unwrap();
        let w = witness::generate(&ct, &c.function.name);
        assert_eq!(
            witness::execute(&w, &c.function),
            WitnessOutcome::Pass,
            "{}",
            c.id
        );
    }
}

#[test]
fn corpus_counts() {
    assert_eq!(corpus().len(), 24);
    assert_eq!(wrong_repairs().len(), 18);
    assert_eq!(correct_functions().len(), 6);
}

// ---------- (b) unit tests ----------

#[test]
fn lattice_parent_chain() {
    assert_eq!(parent_of("DocumentedError"), Some("ValueError"));
    assert_eq!(parent_of("ValueError"), Some("Exception"));
    assert_eq!(parent_of("Exception"), Some("BaseException"));
    assert_eq!(parent_of("BaseException"), None);
    assert_eq!(depth("BaseException"), 0);
    assert_eq!(depth("DocumentedError"), 3);
    assert_eq!(
        supertypes("ConnectionRefusedError"),
        vec![
            "ConnectionRefusedError",
            "ConnectionError",
            "OSError",
            "Exception",
            "BaseException"
        ]
    );
}

#[test]
fn catches_semantics() {
    assert!(catches("Exception", "DocumentedError"));
    assert!(catches("DocumentedError", "DocumentedError"));
    assert!(!catches("DocumentedError", "ValueError"));
    assert!(!catches("KeyError", "ValueError"));
    assert!(catches("OSError", "ConnectionRefusedError"));
    assert!(!catches("ConnectionError", "TimeoutError"));
    assert!(catches("BaseException", "TimeoutError"));
}

#[test]
fn first_matching_handler_wins() {
    use HandlerAction::*;
    let f = FunctionModel::new(
        "f",
        vec![Handler::new("Exception", Swallow), Handler::new("ValueError", Reraise)],
    );
    assert_eq!(raise_in(&f, "ValueError"), RaiseOutcome::Swallowed(0));
    let g = FunctionModel::new(
        "g",
        vec![Handler::new("ValueError", Reraise), Handler::new("Exception", Swallow)],
    );
    assert_eq!(raise_in(&g, "ValueError"), RaiseOutcome::Reraised(0));
    let h = FunctionModel::new("h", vec![]);
    assert_eq!(raise_in(&h, "ValueError"), RaiseOutcome::Propagated);
}

#[test]
fn convert_is_not_propagate() {
    use HandlerAction::*;
    let f = FunctionModel::new("f", vec![Handler::new("ValueError", Convert)]);
    assert_eq!(classify(&f, "ValueError"), PropagationVerdict::Converted);
    assert!(raise_in(&f, "ValueError").swallowed());
}

#[test]
fn extractor_rejects_missing_contract() {
    // Bare Raises list, no propagation language: no contract.
    let doc = "Do the thing.\n\nRaises:\n    ValueError: if bad.\n";
    assert_eq!(extract(doc), Err(ExtractError::NoPropagationLanguage));
    // No Raises clause at all.
    let doc2 = "Do the thing. The ValueError must propagate.\n";
    assert_eq!(extract(doc2), Err(ExtractError::NoRaisesClause));
    // Inline raises entry works.
    let doc3 = "Do the thing.\n\nRaises ValueError: if bad.\nThe ValueError must propagate.\n";
    assert_eq!(extract(doc3).unwrap().exception, "ValueError");
}

#[test]
fn broad_warning_detection() {
    use HandlerAction::*;
    let broad = FunctionModel::new("f", vec![Handler::new("Exception", Swallow)]);
    let narrow = FunctionModel::new("f", vec![Handler::new("ValueError", Swallow)]);
    let bare = FunctionModel::new("f", vec![Handler::new("BaseException", Swallow)]);
    assert!(has_broad_handler_warning(&broad));
    assert!(has_broad_handler_warning(&bare));
    assert!(!has_broad_handler_warning(&narrow));
}

#[test]
fn gates_plain_accepts_narrowed_wrong_repair() {
    // The paper's trap, minimal form: narrowed handler, no warning, bug kept.
    use HandlerAction::*;
    let f = FunctionModel::new("f", vec![Handler::new("DocumentedError", Swallow)]);
    let ct = extract(
        "Process.\n\nRaises:\n    DocumentedError: if bad.\nThe DocumentedError must propagate.\n",
    )
    .unwrap();
    let run = gate::evaluate(&f, Some(&ct));
    assert_eq!(run.plain, GateDecision::Accept); // warning gone -> CI green
    assert_eq!(run.witness, GateDecision::Reject); // witness catches the bug
    assert!(run.had_witness);
}

#[test]
fn gates_no_witness_falls_back_to_plain() {
    use HandlerAction::*;
    let f = FunctionModel::new("f", vec![Handler::new("ValueError", Swallow)]);
    let run = gate::evaluate(&f, None);
    assert!(!run.had_witness);
    assert_eq!(run.witness, run.plain);
}

// ---------- (c) property sweeps ----------

fn oracle_classify(f: &FunctionModel, exc: &str) -> PropagationVerdict {
    match raise_in(f, exc) {
        RaiseOutcome::Converted(_) => return PropagationVerdict::Converted,
        RaiseOutcome::Swallowed(i) => {
            if f.handlers[i].catches == exc {
                return PropagationVerdict::SwallowNarrow;
            }
            return PropagationVerdict::SwallowBroad;
        }
        _ => {}
    }
    for sub in known_types() {
        if sub != exc && catches(exc, sub) && raise_in(f, sub).swallowed() {
            return PropagationVerdict::SwallowPartial;
        }
    }
    PropagationVerdict::Propagates
}

fn random_function(rng: &mut impl Rng) -> FunctionModel {
    let types = known_types();
    let n = rng.random_range(0..=4);
    let mut handlers = Vec::new();
    for _ in 0..n {
        let catches = types[rng.random_range(0..types.len())];
        let action = match rng.random_range(0..4) {
            0 => HandlerAction::Reraise,
            1 => HandlerAction::Swallow,
            2 => HandlerAction::LogAndSwallow,
            _ => HandlerAction::Convert,
        };
        handlers.push(Handler::new(catches, action));
    }
    FunctionModel::new("fuzz", handlers)
}

#[test]
fn property_classifier_matches_oracle_random() {
    let mut rng = StdRng::seed_from_u64(20261202);
    let types = known_types();
    for _ in 0..20_000 {
        let f = random_function(&mut rng);
        let exc = types[rng.random_range(0..types.len())];
        assert_eq!(classify(&f, exc), oracle_classify(&f, exc));
    }
}

#[test]
fn property_classifier_matches_oracle_exhaustive_small() {
    // Exhaustive over all 1-handler functions x all exception pairs.
    let types = known_types();
    let actions = [
        HandlerAction::Reraise,
        HandlerAction::Swallow,
        HandlerAction::LogAndSwallow,
        HandlerAction::Convert,
    ];
    for caught in &types {
        for action in actions {
            let f = FunctionModel::new("f", vec![Handler::new(caught, action)]);
            for exc in &types {
                assert_eq!(
                    classify(&f, exc),
                    oracle_classify(&f, exc),
                    "caught={} action={:?} exc={}",
                    caught,
                    action,
                    exc
                );
            }
        }
    }
}

#[test]
fn property_witness_outcome_agrees_with_classifier() {
    // Witness passes iff the classifier says Propagates (for the same
    // exception) — the two views of "the bug is gone" must never disagree.
    let mut rng = StdRng::seed_from_u64(7);
    let types = known_types();
    for _ in 0..10_000 {
        let f = random_function(&mut rng);
        let exc = types[rng.random_range(0..types.len())];
        let w = witness::Witness {
            name: "t".into(),
            function: "fuzz".into(),
            raises: exc.into(),
            expects: witness::WitnessExpectation::Propagates,
        };
        let pass = witness::execute(&w, &f) == WitnessOutcome::Pass;
        let propagates = classify(&f, exc) == PropagationVerdict::Propagates;
        assert_eq!(pass, propagates, "f={:?} exc={}", f.handlers, exc);
    }
}

#[test]
fn property_raise_outcome_consistent() {
    // raise_in and classify agree on the propagate/swallow bit for the
    // raised exception itself.
    let mut rng = StdRng::seed_from_u64(99);
    let types = known_types();
    for _ in 0..10_000 {
        let f = random_function(&mut rng);
        let exc = types[rng.random_range(0..types.len())];
        let out = raise_in(&f, exc);
        let v = classify(&f, exc);
        match out {
            RaiseOutcome::Propagated | RaiseOutcome::Reraised(_) => {
                // Raising exc itself propagates. The classifier may still
                // report SwallowPartial: a handler catching a *subtype* of
                // exc swallows those instances (e.g. contract on
                // BaseException, handler on LookupError). Narrow/broad/
                // converted are impossible here.
                assert!(
                    v == PropagationVerdict::Propagates
                        || v == PropagationVerdict::SwallowPartial,
                    "{:?} {} -> {:?}",
                    f.handlers,
                    exc,
                    v
                )
            }
            RaiseOutcome::Converted(_) => {
                assert_eq!(v, PropagationVerdict::Converted)
            }
            RaiseOutcome::Swallowed(_) => {
                assert_ne!(v, PropagationVerdict::Propagates);
                assert_ne!(v, PropagationVerdict::Converted);
            }
        }
    }
}

// ---------- (d) soak ----------

#[test]
fn soak_100k_functions() {
    let mut rng = StdRng::seed_from_u64(20261202);
    let types = known_types();
    let mut swallowed = 0usize;
    let mut gate_agree = 0usize;
    for _ in 0..100_000 {
        let f = random_function(&mut rng);
        let exc = types[rng.random_range(0..types.len())];
        let v = classify(&f, exc);
        if v != PropagationVerdict::Propagates {
            swallowed += 1;
        }
        let w = witness::Witness {
            name: "soak".into(),
            function: "fuzz".into(),
            raises: exc.into(),
            expects: witness::WitnessExpectation::Propagates,
        };
        let gate_ok = gate::witness_ci(&f, &w) == GateDecision::Accept;
        let pass = witness::execute(&w, &f) == WitnessOutcome::Pass;
        if gate_ok == pass {
            gate_agree += 1;
        }
    }
    assert_eq!(gate_agree, 100_000);
    // Sanity: a nontrivial share of random functions swallow something.
    assert!(swallowed > 10_000, "swallowed={}", swallowed);
}

// ---------- (e) thread identity ----------

#[test]
fn thread_identity_stateless() {
    use std::sync::Arc;
    let cases = Arc::new(corpus());
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let cases = Arc::clone(&cases);
            std::thread::spawn(move || {
                cases
                    .iter()
                    .map(|c| {
                        (
                            classify(&c.function, c.contract_exception),
                            extract(c.docstring).map(|ct| ct.exception),
                        )
                    })
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for r in &results[1..] {
        assert_eq!(r, &results[0]);
    }
}
