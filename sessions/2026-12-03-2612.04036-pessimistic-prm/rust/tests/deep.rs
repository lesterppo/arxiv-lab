//! Deep tests for the pessimistic-PRM Rust port: property sweeps,
//! oracle checks, a soak at Python-unreached scale, and
//! thread-identity (the mechanism is stateless, so parallel runs
//! must agree exactly).

use pessimistic_prm_rs::*;
use std::collections::HashSet;

/// Brute-force oracle for the restart rules, written independently
/// of `restart_point`: scans flagged steps directly.
fn oracle_restart(predictions: &[Prediction], tau: f64, rule: &str) -> Option<usize> {
    let mut flagged: Vec<usize> = Vec::new();
    for (t, p) in predictions.iter().enumerate() {
        if p.label_probs[0] < tau {
            flagged.push(t);
        }
    }
    if flagged.is_empty() {
        return None;
    }
    if rule == "first_error" {
        return Some(flagged[0]);
    }
    let t = *flagged.last().unwrap();
    let lp = &predictions[t].label_probs;
    let mut best = 0u8;
    let mut best_p = lp[0];
    for c in [1u8, 2u8] {
        if lp[c as usize] > best_p {
            best = c;
            best_p = lp[c as usize];
        }
    }
    if best == INHERITED {
        let mut bi = 0usize;
        let mut bq = predictions[t].source_probs[0];
        for k in 1..t {
            if predictions[t].source_probs[k] > bq {
                bi = k;
                bq = predictions[t].source_probs[k];
            }
        }
        Some(bi)
    } else {
        Some(t)
    }
}

#[test]
fn property_restart_matches_oracle_on_random_predictions() {
    let mut rng = Rng::new(20261203);
    for _ in 0..5000 {
        let n = rng.randint(1, MAX_STEPS);
        let mut preds = Vec::new();
        for t in 0..n {
            let a = rng.uniform();
            let b = rng.uniform() * (1.0 - a);
            let c = 1.0 - a - b;
            let mut sp = vec![0.0; n];
            for k in 0..t {
                sp[k] = rng.uniform();
            }
            preds.push(Prediction { label_probs: [a, b, c], source_probs: sp });
        }
        let tau = rng.uniform_range(0.2, 0.8);
        for rule in ["predicted_source", "first_error"] {
            assert_eq!(
                restart_point(&preds, tau, rule),
                oracle_restart(&preds, tau, rule),
                "restart mismatch on random predictions, rule={}",
                rule
            );
        }
        // Invariants: restart is None iff nothing flagged; otherwise
        // it is a valid step index.
        let probs: Vec<[f64; 3]> = preds.iter().map(|p| p.label_probs).collect();
        let flagged = flagged_steps(&probs, tau);
        for rule in ["predicted_source", "first_error"] {
            match restart_point(&preds, tau, rule) {
                None => assert!(flagged.is_empty()),
                Some(r) => assert!(r < n, "restart {} out of range for n={}", r, n),
            }
        }
        // Trace score is the min step score.
        let ts = trace_score(&probs);
        for p in &probs {
            assert!(ts <= step_score(p) + 1e-15);
        }
        // SC+RM always picks an answer present in the pool.
        let scores: Vec<f64> = (0..n).map(|_| rng.uniform()).collect();
        let answers: Vec<char> = (0..n).map(|i| (b'A' + (i % 5) as u8) as char).collect();
        let w = scrm_select(&scores, &answers);
        assert!(w.is_none() || answers.contains(&w.unwrap()));
    }
}

#[test]
fn property_metrics_are_bounded_and_consistent() {
    let mut rng = Rng::new(777);
    for _ in 0..2000 {
        let (labels, sources) = generate_trace(&mut rng);
        let preds = simulate_prm(&labels, &sources, &mut rng, 0.5, None);
        let probs: Vec<[f64; 3]> = preds.iter().map(|p| p.label_probs).collect();
        let flagged = flagged_steps(&probs, 0.5);
        let (f1, prec, rec, tp, fp, fn_) = error_detection_f1(&labels, &flagged);
        assert!((0.0..=1.0).contains(&f1));
        assert!((0.0..=1.0).contains(&prec));
        assert!((0.0..=1.0).contains(&rec));
        let positives = labels.iter().filter(|&&c| c == ERROR || c == INHERITED).count() as u64;
        assert_eq!(tp + fn_, positives, "tp+fn must equal the positive count");
        assert!(tp + fp <= labels.len() as u64);
        let pl: Vec<u8> = preds.iter().map(|p| predicted_label(&p.label_probs)).collect();
        let ps: Vec<Option<usize>> = preds
            .iter()
            .enumerate()
            .map(|(t, p)| predicted_source(&p.source_probs, t))
            .collect();
        let mf = macro_f1(&labels, &pl);
        assert!((0.0..=1.0).contains(&mf));
        let ia = inherited_accuracy(&labels, &sources, &pl, &ps);
        assert!((0.0..=1.0).contains(&ia));
        let sa = source_accuracy(&labels, &sources, &ps, None);
        assert!((0.0..=1.0).contains(&sa));
        // Inherited accuracy <= source accuracy (it adds a condition).
        assert!(ia <= sa + 1e-12, "inherited {} vs source {}", ia, sa);
        // Heuristic source accuracy is 0 on the undetected subset for
        // the first-error heuristic (it can only point at a flagged
        // error step) -- check the subset definition, not the value.
        let flagged_set: HashSet<usize> = flagged.iter().copied().collect();
        let und: Vec<bool> = labels
            .iter()
            .enumerate()
            .map(|(t, &c)| {
                c == INHERITED && !flagged_set.contains(&sources[t].unwrap())
            })
            .collect();
        if und.iter().any(|&u| u) {
            let fh = heuristic_source_accuracy(&labels, &sources, &pl, "first", Some(&und));
            assert_eq!(fh, 0.0, "first-error heuristic must be 0 on undetected sources");
        }
    }
}

#[test]
fn property_revision_never_changes_length_or_prefix() {
    let mut rng = Rng::new(31337);
    for _ in 0..3000 {
        let (labels, _) = generate_trace(&mut rng);
        if !labels.contains(&ERROR) {
            continue;
        }
        let restart = rng.below(labels.len());
        let revised = revise_trace(&labels, Some(restart), &mut rng, 0.9, 0.25, 0.06);
        assert_eq!(revised.len(), labels.len(), "revision must preserve length");
        assert_eq!(&revised[..restart], &labels[..restart], "revision must preserve the prefix");
        // If the revision failed, the new error sits at the restart
        // step (the regenerated suffix still carries an error).
        if !trace_is_clean(&revised) && revised[restart] != CORRECT {
            assert_eq!(revised[restart], ERROR);
        }
    }
}

#[test]
fn property_label_derivations() {
    let mut rng = Rng::new(4242);
    for _ in 0..3000 {
        let (labels, _) = generate_trace(&mut rng);
        let binary = derive_binary_labels(&labels);
        let naive = derive_naive_labels(&labels);
        assert_eq!(binary.len(), labels.len());
        assert_eq!(naive.len(), labels.len());
        // Naive is 1 exactly until the first non-correct step.
        let first_bad = labels.iter().position(|&c| c != CORRECT);
        for (t, &y) in naive.iter().enumerate() {
            match first_bad {
                None => assert_eq!(y, 1),
                Some(f) => assert_eq!(y, if t < f { 1 } else { 0 }),
            }
        }
        // Binary is 1 exactly on correct steps.
        for (t, &b) in binary.iter().enumerate() {
            assert_eq!(b, if labels[t] == CORRECT { 1 } else { 0 });
        }
    }
}

#[test]
fn soak_100k_traces() {
    // Scale the Python CPU test does not reach (2,000 traces): 100k
    // generated traces, all mechanism functions exercised, with a
    // timing print so a regression shows up in the test output.
    let mut rng = Rng::new(20261203);
    let t0 = std::time::Instant::now();
    let mut n_err = 0u64;
    let mut n_inh = 0u64;
    let mut restarts = 0u64;
    for _ in 0..100_000 {
        let (labels, sources) = generate_trace(&mut rng);
        let preds = simulate_prm(&labels, &sources, &mut rng, 0.5, None);
        let probs: Vec<[f64; 3]> = preds.iter().map(|p| p.label_probs).collect();
        let flagged = flagged_steps(&probs, 0.5);
        let _ = error_detection_f1(&labels, &flagged);
        let pl: Vec<u8> = preds.iter().map(|p| predicted_label(&p.label_probs)).collect();
        let _ = macro_f1(&labels, &pl);
        if labels.contains(&ERROR) {
            n_err += 1;
            if restart_point(&preds, 0.5, "predicted_source").is_some() {
                restarts += 1;
            }
        }
        n_inh += labels.iter().filter(|&&c| c == INHERITED).count() as u64;
        let _ = trace_score(&probs);
    }
    let dt = t0.elapsed();
    println!(
        "soak: 100k traces in {:.2}s ({} with an error, {} inherited steps, {} restarts)",
        dt.as_secs_f64(),
        n_err,
        n_inh,
        restarts
    );
    assert!(n_err > 30_000, "expected a substantial share of traces with errors");
    assert!(n_inh > 10_000, "expected many inherited steps");
    assert!(dt.as_secs() < 60, "soak must finish well within a minute");
}

#[test]
fn thread_identity_stateless_mechanism() {
    // The mechanism is stateless: the same seeded experiment run on
    // 8 threads must produce byte-identical summaries.
    let run = |seed: u64| -> (u64, u64, u64, u64) {
        let mut rng = Rng::new(seed);
        let mut tp = 0u64;
        let mut fp = 0u64;
        let mut fn_ = 0u64;
        let mut restarts = 0u64;
        for _ in 0..2000 {
            let (labels, sources) = generate_trace(&mut rng);
            let preds = simulate_prm(&labels, &sources, &mut rng, 0.5, None);
            let probs: Vec<[f64; 3]> = preds.iter().map(|p| p.label_probs).collect();
            let flagged = flagged_steps(&probs, 0.5);
            let (_, _, _, a, b, c) = error_detection_f1(&labels, &flagged);
            tp += a;
            fp += b;
            fn_ += c;
            if restart_point(&preds, 0.5, "predicted_source").is_some() {
                restarts += 1;
            }
        }
        (tp, fp, fn_, restarts)
    };
    let expected = run(20261203);
    let handles: Vec<_> = (0..8)
        .map(|_| std::thread::spawn(move || run(20261203)))
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), expected, "thread run must match exactly");
    }
}
