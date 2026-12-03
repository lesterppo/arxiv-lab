//! Unit tests for the pessimistic-PRM Rust port, one per mechanism.

use pessimistic_prm_rs::*;

fn preds_from(probs: &[[f64; 3]]) -> Vec<Prediction> {
    probs
        .iter()
        .enumerate()
        .map(|(t, &p)| Prediction {
            label_probs: p,
            source_probs: (0..probs.len()).map(|k| if k < t { 0.5 } else { 0.0 }).collect(),
        })
        .collect()
}

#[test]
fn step_and_trace_scores() {
    assert_eq!(step_score(&[0.7, 0.2, 0.1]), 0.7);
    assert_eq!(trace_score(&[]), 0.0);
    assert_eq!(trace_score(&[[0.9, 0.05, 0.05], [0.3, 0.4, 0.3], [0.8, 0.1, 0.1]]), 0.3);
}

#[test]
fn flagging_and_labels() {
    let probs = [[0.9, 0.05, 0.05], [0.4, 0.4, 0.2], [0.2, 0.1, 0.7]];
    assert_eq!(flagged_steps(&probs, 0.5), vec![1, 2]);
    assert_eq!(predicted_label(&[0.4, 0.4, 0.2]), CORRECT); // tie -> lowest index
    assert_eq!(predicted_label(&[0.2, 0.1, 0.7]), INHERITED);
    assert_eq!(predicted_label(&[0.2, 0.5, 0.3]), ERROR);
}

#[test]
fn source_argmax_is_masked_to_earlier_steps() {
    assert_eq!(predicted_source(&[0.1, 0.8, 0.05], 2), Some(1));
    assert_eq!(predicted_source(&[0.9, 0.1, 0.0], 1), Some(0));
    assert_eq!(predicted_source(&[0.0], 0), None);
    // A large mass at k >= t must not win.
    assert_eq!(predicted_source(&[0.1, 0.2, 0.99], 2), Some(1));
}

#[test]
fn restart_rules() {
    let preds = vec![
        Prediction { label_probs: [0.9, 0.05, 0.05], source_probs: vec![0.0, 0.0, 0.0, 0.0] },
        Prediction { label_probs: [0.8, 0.15, 0.05], source_probs: vec![0.5, 0.5, 0.0, 0.0] },
        Prediction { label_probs: [0.2, 0.1, 0.7], source_probs: vec![0.7, 0.2, 0.1, 0.0] },
        Prediction { label_probs: [0.3, 0.1, 0.6], source_probs: vec![0.6, 0.3, 0.1, 0.0] },
    ];
    assert_eq!(restart_point(&preds, 0.5, "first_error"), Some(2));
    assert_eq!(restart_point(&preds, 0.5, "predicted_source"), Some(0));
    // Last flagged step predicted ERROR -> restart at that step.
    let preds_err = vec![
        Prediction { label_probs: [0.9, 0.05, 0.05], source_probs: vec![0.0, 0.0, 0.0] },
        Prediction { label_probs: [0.2, 0.7, 0.1], source_probs: vec![0.5, 0.5, 0.0] },
        Prediction { label_probs: [0.9, 0.05, 0.05], source_probs: vec![0.0, 0.0, 0.0] },
    ];
    assert_eq!(restart_point(&preds_err, 0.5, "predicted_source"), Some(1));
    assert_eq!(restart_point(&preds_err, 0.5, "first_error"), Some(1));
    // Nothing flagged -> no restart.
    assert_eq!(restart_point(&preds_from(&[[0.9, 0.05, 0.05]]), 0.5, "predicted_source"), None);
}

#[test]
fn derived_targets() {
    let labels = vec![CORRECT, ERROR, INHERITED, CORRECT, INHERITED];
    assert_eq!(derive_binary_labels(&labels), vec![1, 0, 0, 1, 0]);
    assert_eq!(derive_naive_labels(&labels), vec![1, 0, 0, 0, 0]);
    assert_eq!(derive_naive_labels(&[CORRECT, CORRECT]), vec![1, 1]);
    assert_eq!(derive_naive_labels(&[]), Vec::<u8>::new());
}

#[test]
fn error_detection_f1_counts() {
    // 2 positives (ERROR, INHERITED), both flagged; 1 false positive.
    let labels = vec![CORRECT, ERROR, INHERITED, CORRECT];
    let (f1, prec, rec, tp, fp, fn_) = error_detection_f1(&labels, &[1, 2, 3]);
    assert_eq!((tp, fp, fn_), (2, 1, 0));
    assert!((prec - 2.0 / 3.0).abs() < 1e-12);
    assert_eq!(rec, 1.0);
    assert!((f1 - 0.8).abs() < 1e-12);
    // No positives at all -> F1 0.
    let (f1, _, _, _, _, _) = error_detection_f1(&[CORRECT, CORRECT], &[0]);
    assert_eq!(f1, 0.0);
}

#[test]
fn macro_f1_perfect_and_worst() {
    let labels = vec![CORRECT, ERROR, INHERITED];
    assert_eq!(macro_f1(&labels, &labels), 1.0);
    assert_eq!(macro_f1(&labels, &[ERROR, INHERITED, CORRECT]), 0.0);
}

#[test]
fn inherited_and_source_accuracy() {
    let labels = vec![CORRECT, ERROR, INHERITED, INHERITED];
    let sources = vec![None, None, Some(1), Some(1)];
    let pl = vec![CORRECT, ERROR, INHERITED, CORRECT];
    let ps = vec![None, None, Some(1), Some(1)];
    assert_eq!(inherited_accuracy(&labels, &sources, &pl, &ps), 0.5);
    assert_eq!(source_accuracy(&labels, &sources, &ps, None), 1.0);
    assert_eq!(source_accuracy(&labels, &sources, &ps, Some(&[false, false, true, false])), 1.0);
    assert_eq!(source_accuracy(&labels, &sources, &ps, Some(&[false, false, false, false])), 0.0);
    // No inherited steps -> 0.0, not NaN.
    assert_eq!(inherited_accuracy(&[CORRECT], &[None], &[CORRECT], &[None]), 0.0);
}

#[test]
fn heuristics() {
    let pl = vec![CORRECT, ERROR, CORRECT, ERROR, INHERITED];
    assert_eq!(heuristic_source(&pl, 4, "first"), Some(1));
    assert_eq!(heuristic_source(&pl, 4, "nearest"), Some(3));
    assert_eq!(heuristic_source(&pl, 1, "first"), None);
    assert_eq!(heuristic_source(&pl, 1, "nearest"), None);
    let labels = vec![CORRECT, ERROR, INHERITED];
    let sources = vec![None, None, Some(1)];
    assert_eq!(heuristic_source_accuracy(&labels, &sources, &pl, "first", None), 1.0);
    assert_eq!(heuristic_source_accuracy(&labels, &sources, &pl, "nearest", None), 1.0);
}

#[test]
fn scrm_selection_and_ties() {
    assert_eq!(scrm_select(&[0.9, 0.8, 0.4], &['B', 'A', 'A']), Some('A'));
    assert_eq!(scrm_select(&[0.5, 0.5], &['B', 'A']), Some('B'));
    assert_eq!(scrm_select(&[0.5, 0.5], &['A', 'B']), Some('A'));
    // Tie on total AND best single -> first occurrence wins.
    assert_eq!(scrm_select(&[0.4, 0.4], &['B', 'A']), Some('B'));
    // Best single breaks a total tie.
    assert_eq!(scrm_select(&[0.9, 0.5, 0.5, 0.4], &['A', 'B', 'B', 'A']), Some('A'));
    assert_eq!(scrm_select(&[], &[]), None);
}

#[test]
fn revise_trace_semantics() {
    let mut rng = Rng::new(7);
    let labels = vec![CORRECT, ERROR, INHERITED, INHERITED];
    // No restart -> unchanged.
    assert_eq!(revise_trace(&labels, None, &mut rng, 0.9, 0.25, 0.06), labels);
    // No error in the trace -> unchanged.
    assert_eq!(
        revise_trace(&[CORRECT, CORRECT], Some(0), &mut rng, 0.9, 0.25, 0.06),
        vec![CORRECT, CORRECT]
    );
    // A successful repair at the source yields a clean trace; a
    // failed one keeps the prefix and puts a new error at restart.
    let mut clean = 0;
    for _ in 0..200 {
        let r = revise_trace(&labels, Some(1), &mut rng, 0.9, 0.25, 0.06);
        assert_eq!(r.len(), labels.len());
        assert_eq!(r[0], CORRECT); // prefix preserved
        if trace_is_clean(&r) {
            clean += 1;
        } else {
            assert_eq!(r[1], ERROR);
            assert_eq!(r[2], INHERITED);
        }
    }
    // Repair at the source succeeds far more often than at a step
    // past the source (0.9 vs 0.25 base, before the length penalty).
    assert!(clean > 100, "expected most repairs at the source to succeed, got {}", clean);
    let mut clean_late = 0;
    for _ in 0..200 {
        let r = revise_trace(&labels, Some(3), &mut rng, 0.9, 0.25, 0.06);
        if trace_is_clean(&r) {
            clean_late += 1;
        }
    }
    assert!(clean_late < clean, "late restart must repair less often: {} vs {}", clean_late, clean);
}

#[test]
fn generate_trace_label_invariants() {
    let mut rng = Rng::new(99);
    for _ in 0..500 {
        let (labels, sources) = generate_trace(&mut rng);
        assert!((3..=MAX_STEPS).contains(&labels.len()));
        assert_eq!(labels[0] == INHERITED, false, "first step cannot be inherited");
        for (t, &c) in labels.iter().enumerate() {
            match c {
                INHERITED => {
                    let s = sources[t].expect("inherited step needs a source");
                    assert!(s < t, "source must be an earlier step");
                    assert_eq!(labels[s], ERROR, "source must be an error step");
                }
                _ => assert_eq!(sources[t], None),
            }
        }
    }
}

#[test]
fn simulate_prm_prediction_invariants() {
    let mut rng = Rng::new(5);
    for _ in 0..300 {
        let (labels, sources) = generate_trace(&mut rng);
        let preds = simulate_prm(&labels, &sources, &mut rng, 0.5, None);
        assert_eq!(preds.len(), labels.len());
        let probs: Vec<[f64; 3]> = preds.iter().map(|p| p.label_probs).collect();
        let flagged = flagged_steps(&probs, 0.5);
        for (t, p) in preds.iter().enumerate() {
            let s: f64 = p.label_probs.iter().sum();
            assert!((s - 1.0).abs() < 1e-9, "label probs sum to 1, got {}", s);
            assert!(p.label_probs.iter().all(|&x| x >= 0.0 && x <= 1.0));
            assert_eq!(p.source_probs.len(), labels.len());
            for k in t..labels.len() {
                assert_eq!(p.source_probs[k], 0.0, "source masked to k < t");
            }
            // r_t < tau exactly on flagged steps.
            assert_eq!(step_score(&p.label_probs) < 0.5, flagged.contains(&t));
        }
        let binary = simulate_binary_prm(&labels, &mut rng, 0.5);
        for p in &binary {
            assert_eq!(p.label_probs[2], 0.0, "binary head never predicts inherited");
            assert!((p.label_probs[0] + p.label_probs[1] - 1.0).abs() < 1e-12);
        }
        let naive = simulate_naive_prm(&labels, &mut rng, 0.5);
        // Naive flags are monotone: once flagged, all later flagged.
        let fl: Vec<bool> = naive.iter().map(|p| step_score(&p.label_probs) < 0.5).collect();
        let mut seen = false;
        for f in fl {
            if seen {
                assert!(f, "naive flagging must stay on once started");
            }
            seen |= f;
        }
    }
}
