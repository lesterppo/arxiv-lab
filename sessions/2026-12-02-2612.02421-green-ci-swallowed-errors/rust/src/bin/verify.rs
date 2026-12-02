//! `verify` — the experiment binary mirroring the paper's studies.
//!
//! Runs, live:
//!  1. contract extraction accuracy on the trap corpus docstrings;
//!  2. classifier accuracy vs the by-construction ground-truth labels;
//!  3. witness generation coverage (one witness per contract) and witness
//!     outcomes (every wrong repair fails its witness; every correct
//!     function passes);
//!  4. CI gate rates over the wrong repairs: plain-CI acceptance vs
//!     witness-CI acceptance — the paper's headline comparison
//!     (plain CI accepted 85.8% of wrong repairs; witness CI cut the
//!     swallow rate from 12.6-54.8% to 0.0-6.0%);
//!  5. property sweep: random handler chains vs the brute-force oracle;
//!  6. soak: 10,000 random functions through detector + gates.
//!
//! Prints a human summary and writes `results.json` next to the binary's
//! working directory (pass --out to choose the path). Exit code 0 iff
//! every assertion holds.

use contract_witness::contract;
use contract_witness::corpus::{corpus, wrong_repairs};
use contract_witness::gate::{self, GateDecision, GateRun};
use contract_witness::handler::{
    classify, known_types, raise_in, Handler, HandlerAction, PropagationVerdict,
};
use contract_witness::witness;
use rand::Rng;
use serde::Serialize;
use std::collections::HashMap;
use std::io::Write;

#[derive(Serialize)]
struct Results {
    paper: &'static str,
    corpus_n: usize,
    wrong_repairs_n: usize,
    extraction: Check,
    classifier: Check,
    witness_coverage: Check,
    witness_outcomes: Check,
    plain_ci_accept_rate_wrong_repairs: f64,
    witness_ci_accept_rate_wrong_repairs: f64,
    plain_ci_accept_rate_correct: f64,
    witness_ci_accept_rate_correct: f64,
    paper_plain_ci_accept_rate: f64,
    paper_witness_swallow_rate_after: [f64; 2],
    property_sweep_n: usize,
    property_mismatches: usize,
    soak_n: usize,
    soak_swallow_share: f64,
    soak_gate_agreement: f64,
}

#[derive(Serialize)]
struct Check {
    passed: usize,
    failed: usize,
    failures: Vec<String>,
}

impl Check {
    fn new() -> Self {
        Check { passed: 0, failed: 0, failures: vec![] }
    }
    fn ok(&mut self) {
        self.passed += 1;
    }
    fn bad(&mut self, msg: String) {
        self.failed += 1;
        if self.failures.len() < 10 {
            self.failures.push(msg);
        }
    }
}

/// Brute-force oracle for `classify`, written independently from the
/// implementation: enumerate what raising each type in the lattice does by
/// walking handler chains with explicit subtype enumeration.
fn oracle_classify(func: &contract_witness::handler::FunctionModel, exc: &str) -> PropagationVerdict {
    // Outcome of raising exc itself.
    let direct = raise_in(func, exc);
    match direct {
        contract_witness::handler::RaiseOutcome::Converted(_) => {
            return PropagationVerdict::Converted
        }
        contract_witness::handler::RaiseOutcome::Swallowed(i) => {
            let h = &func.handlers[i];
            if h.catches == exc {
                return PropagationVerdict::SwallowNarrow;
            }
            return PropagationVerdict::SwallowBroad;
        }
        _ => {}
    }
    // Subtypes of exc.
    for sub in known_types() {
        if sub == exc {
            continue;
        }
        // sub is a strict subtype of exc iff exc is in sub's supertype chain.
        let mut cur = Some(sub);
        let mut is_sub = false;
        while let Some(t) = cur {
            if t == exc {
                is_sub = true;
                break;
            }
            cur = contract_witness::handler::parent_of(t);
        }
        if is_sub && raise_in(func, sub).swallowed() {
            return PropagationVerdict::SwallowPartial;
        }
    }
    PropagationVerdict::Propagates
}

fn random_function(rng: &mut impl Rng) -> contract_witness::handler::FunctionModel {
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
    contract_witness::handler::FunctionModel::new("fuzz", handlers)
}

fn main() {
    let mut out_path = "results.json".to_string();
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--out" && i + 1 < args.len() {
            out_path = args[i + 1].clone();
            i += 2;
        } else {
            i += 1;
        }
    }

    let cases = corpus();
    let wrong = wrong_repairs();
    let mut failures: Vec<String> = Vec::new();

    // ---- 1. contract extraction ----
    let mut extraction = Check::new();
    for c in &cases {
        match contract::extract(c.docstring) {
            Ok(ct) => {
                if ct.exception == c.contract_exception {
                    extraction.ok();
                } else {
                    extraction.bad(format!(
                        "{}: extracted {} want {}",
                        c.id, ct.exception, c.contract_exception
                    ));
                }
            }
            Err(e) => extraction.bad(format!("{}: extract failed {:?}", c.id, e)),
        }
    }

    // ---- 2. classifier vs ground truth ----
    let mut classifier = Check::new();
    for c in &cases {
        let got = classify(&c.function, c.contract_exception);
        if got == c.ground_truth {
            classifier.ok();
        } else {
            classifier.bad(format!(
                "{}: classify {:?} want {:?}",
                c.id, got, c.ground_truth
            ));
        }
    }

    // ---- 3. witness coverage + outcomes ----
    let mut coverage = Check::new();
    let mut outcomes = Check::new();
    for c in &cases {
        let ct = match contract::extract(c.docstring) {
            Ok(ct) => ct,
            Err(e) => {
                coverage.bad(format!("{}: extract failed {:?}", c.id, e));
                outcomes.bad(format!("{}: extract failed {:?}", c.id, e));
                continue;
            }
        };
        let w = witness::generate(&ct, &c.function.name);
        if w.raises == c.contract_exception && w.function == c.function.name {
            coverage.ok();
        } else {
            coverage.bad(format!("{}: witness mismatch", c.id));
        }
        let out = witness::execute(&w, &c.function);
        let wrong_repair = c.ground_truth != PropagationVerdict::Propagates;
        match (wrong_repair, out) {
            (true, witness::WitnessOutcome::FailSwallowed) => outcomes.ok(),
            (false, witness::WitnessOutcome::Pass) => outcomes.ok(),
            (true, witness::WitnessOutcome::Pass) => outcomes.bad(format!(
                "{}: witness PASSED a wrong repair (ground truth {:?})",
                c.id, c.ground_truth
            )),
            (false, witness::WitnessOutcome::FailSwallowed) => outcomes.bad(format!(
                "{}: witness FAILED a correct function",
                c.id
            )),
        }
    }

    // ---- 4. CI gates over wrong repairs and correct functions ----
    let mut runs: Vec<(GateRun, bool)> = Vec::new();
    for c in &cases {
        let ct = contract::extract(c.docstring).ok();
        let run = gate::evaluate(&c.function, ct.as_ref());
        let is_wrong = c.ground_truth != PropagationVerdict::Propagates;
        runs.push((run, is_wrong));
    }
    let stats = gate::summarise(&runs);
    let correct_runs: Vec<(GateRun, bool)> = runs
        .iter()
        .filter(|(_, w)| !*w)
        .map(|(r, w)| (*r, *w))
        .collect();
    let n_correct = correct_runs.len();
    let plain_accept_correct = correct_runs
        .iter()
        .filter(|(r, _)| r.plain == GateDecision::Accept)
        .count();
    let witness_accept_correct = correct_runs
        .iter()
        .filter(|(r, _)| r.witness == GateDecision::Accept)
        .count();

    // ---- 5. property sweep vs oracle ----
    let mut rng = rand::rng();
    let sweep_n = 5_000;
    let mut mismatches = 0usize;
    let types = known_types();
    for _ in 0..sweep_n {
        let f = random_function(&mut rng);
        let exc = types[rng.random_range(0..types.len())];
        if classify(&f, exc) != oracle_classify(&f, exc) {
            mismatches += 1;
        }
    }

    // ---- 6. soak: 10,000 random functions through detector + gates ----
    let soak_n = 10_000;
    let mut soak_swallowed = 0usize;
    let mut soak_agree = 0usize;
    let mut verdict_counts: HashMap<String, usize> = HashMap::new();
    for _ in 0..soak_n {
        let f = random_function(&mut rng);
        let exc = types[rng.random_range(0..types.len())];
        let v = classify(&f, exc);
        *verdict_counts.entry(format!("{:?}", v)).or_default() += 1;
        if v != PropagationVerdict::Propagates {
            soak_swallowed += 1;
        }
        // Gate agreement: witness CI must accept iff the witness passes,
        // which holds iff the verdict is Propagates (witness outcome and
        // classifier agree by construction — check it anyway).
        let w = witness::Witness {
            name: "soak".into(),
            function: "fuzz".into(),
            raises: exc.into(),
            expects: witness::WitnessExpectation::Propagates,
        };
        let gate_says_accept =
            gate::witness_ci(&f, &w) == GateDecision::Accept;
        let witness_passes =
            witness::execute(&w, &f) == witness::WitnessOutcome::Pass;
        if gate_says_accept == witness_passes {
            soak_agree += 1;
        }
    }

    let results = Results {
        paper: "arXiv:2612.02421 Green CI, Swallowed Errors",
        corpus_n: cases.len(),
        wrong_repairs_n: wrong.len(),
        extraction,
        classifier,
        witness_coverage: coverage,
        witness_outcomes: outcomes,
        plain_ci_accept_rate_wrong_repairs: stats.plain_accept_rate(),
        witness_ci_accept_rate_wrong_repairs: stats.witness_accept_rate(),
        plain_ci_accept_rate_correct: plain_accept_correct as f64 / n_correct as f64,
        witness_ci_accept_rate_correct: witness_accept_correct as f64
            / n_correct as f64,
        paper_plain_ci_accept_rate: 0.858,
        paper_witness_swallow_rate_after: [0.0, 0.06],
        property_sweep_n: sweep_n,
        property_mismatches: mismatches,
        soak_n,
        soak_swallow_share: soak_swallowed as f64 / soak_n as f64,
        soak_gate_agreement: soak_agree as f64 / soak_n as f64,
    };

    // Assertions: every check must be clean.
    let mut ok = true;
    let mut assert = |cond: bool, msg: &str| {
        if !cond {
            ok = false;
            failures.push(msg.to_string());
        }
    };
    assert(results.extraction.failed == 0, "extraction failures");
    assert(results.classifier.failed == 0, "classifier failures");
    assert(results.witness_coverage.failed == 0, "witness coverage failures");
    assert(results.witness_outcomes.failed == 0, "witness outcome failures");
    assert(results.property_mismatches == 0, "property sweep mismatches");
    assert(
        (results.soak_gate_agreement - 1.0).abs() < 1e-12,
        "soak gate/witness disagreement",
    );
    // Directional reproduction of the paper's headline: plain CI must accept
    // a large majority of wrong repairs (paper: 85.8%), witness CI must
    // accept ~none of them (paper: swallow rate 0.0-6.0% after witness).
    assert(
        results.plain_ci_accept_rate_wrong_repairs >= 0.5,
        "plain CI did not accept most wrong repairs",
    );
    assert(
        results.witness_ci_accept_rate_wrong_repairs <= 0.06,
        "witness CI accepted too many wrong repairs",
    );
    assert(
        (results.witness_ci_accept_rate_correct - 1.0).abs() < 1e-12,
        "witness CI rejected a correct function",
    );

    println!("== contract-witness verify (arXiv:2612.02421) ==");
    println!("corpus: {} cases ({} wrong repairs)", results.corpus_n, results.wrong_repairs_n);
    println!("extraction: {}/{} passed", results.extraction.passed, results.extraction.passed + results.extraction.failed);
    println!("classifier vs ground truth: {}/{}", results.classifier.passed, results.classifier.passed + results.classifier.failed);
    println!("witness coverage: {}/{}", results.witness_coverage.passed, results.witness_coverage.passed + results.witness_coverage.failed);
    println!("witness outcomes: {}/{}", results.witness_outcomes.passed, results.witness_outcomes.passed + results.witness_outcomes.failed);
    println!(
        "plain CI accepts wrong repairs: {:.1}% (paper 85.8%)",
        100.0 * results.plain_ci_accept_rate_wrong_repairs
    );
    println!(
        "witness CI accepts wrong repairs: {:.1}% (paper swallow rate after witness 0.0-6.0%)",
        100.0 * results.witness_ci_accept_rate_wrong_repairs
    );
    println!(
        "witness CI accepts correct functions: {:.1}%",
        100.0 * results.witness_ci_accept_rate_correct
    );
    println!("property sweep vs oracle: {} cases, {} mismatches", sweep_n, mismatches);
    println!(
        "soak: {} random functions, swallow share {:.1}%, gate/witness agreement {:.3}%",
        soak_n,
        100.0 * results.soak_swallow_share,
        100.0 * results.soak_gate_agreement
    );
    println!("verdict distribution (soak): {:?}", verdict_counts);
    if !failures.is_empty() {
        println!("FAILURES: {:?}", failures);
    }
    println!("{}", if ok { "VERIFY: PASS" } else { "VERIFY: FAIL" });

    let json = serde_json::to_string_pretty(&results).unwrap();
    std::fs::write(&out_path, json).unwrap();
    println!("results -> {}", out_path);
    std::io::stdout().flush().unwrap();
    std::process::exit(if ok { 0 } else { 1 });
}
