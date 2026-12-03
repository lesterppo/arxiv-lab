//! Live-test verification for the Rust pessimistic-PRM port.
//!
//! Mirrors the Python CPU test's experiments (tests/
//! test_pessimistic_prm_cpu.py, arXiv:2612.04036) with the Rust RNG:
//!   E1 units/edges, E2 source accuracy, E3 error-detection F1,
//!   E4 macro-F1 + inherited accuracy, E5 iterative revision,
//!   E6 SC+RM answer selection.
//! Usage: pessprm-verify [seed]   (default seed 42)
//! Prints the measured numbers and exits 0 iff every assertion holds.

use pessimistic_prm_rs::*;
use std::process::exit;

const TAU: f64 = 0.5;
const N_TRACES: usize = 2000;

fn check(cond: bool, msg: &str) {
    if !cond {
        eprintln!("FAIL: {}", msg);
        exit(1);
    }
}

fn experiment_1() {
    check(trace_score(&[]) == 0.0, "empty trace scores 0");
    check(flagged_steps(&[], TAU).is_empty(), "empty trace has no flags");
    check(restart_point(&[], TAU, "predicted_source").is_none(), "empty trace: no restart");
    let single = vec![Prediction { label_probs: [0.9, 0.05, 0.05], source_probs: vec![0.0] }];
    check(restart_point(&single, TAU, "predicted_source").is_none(), "clean trace: no restart");
    check(predicted_source(&[0.0], 0).is_none(), "step 0 has no source");
    check(predicted_source(&[0.1, 0.8, 0.05], 2) == Some(1), "source argmax over k<t");
    check(predicted_source(&[0.9, 0.1, 0.0], 1) == Some(0), "source argmax at t=1");
    let labels = vec![CORRECT, ERROR, INHERITED, CORRECT, INHERITED];
    check(derive_binary_labels(&labels) == vec![1, 0, 0, 1, 0], "binary target");
    check(derive_naive_labels(&labels) == vec![1, 0, 0, 0, 0], "naive target");
    check(derive_naive_labels(&[CORRECT, CORRECT]) == vec![1, 1], "naive: clean stays 1");
    let preds = vec![
        Prediction { label_probs: [0.9, 0.05, 0.05], source_probs: vec![0.0, 0.0, 0.0, 0.0] },
        Prediction { label_probs: [0.8, 0.15, 0.05], source_probs: vec![0.5, 0.5, 0.0, 0.0] },
        Prediction { label_probs: [0.2, 0.1, 0.7], source_probs: vec![0.7, 0.2, 0.1, 0.0] },
        Prediction { label_probs: [0.3, 0.1, 0.6], source_probs: vec![0.6, 0.3, 0.1, 0.0] },
    ];
    let probs: Vec<[f64; 3]> = preds.iter().map(|p| p.label_probs).collect();
    check(flagged_steps(&probs, TAU) == vec![2, 3], "flagged steps");
    check(restart_point(&preds, TAU, "first_error") == Some(2), "first-error restart");
    check(restart_point(&preds, TAU, "predicted_source") == Some(0), "predicted-source restart");
    check(scrm_select(&[0.9, 0.8, 0.4], &['B', 'A', 'A']) == Some('A'), "SC+RM sums by answer");
    check(scrm_select(&[0.5, 0.5], &['B', 'A']) == Some('B'), "SC+RM tie by first occurrence");
    check(scrm_select(&[], &[]).is_none(), "empty pool -> None");
    println!("E1 units/edges: OK");
}

struct CorpusItem {
    labels: Vec<u8>,
    sources: Vec<Option<usize>>,
    draws: Vec<f64>,
    ours: Vec<Prediction>,
    binary: Vec<Prediction>,
    naive: Vec<Prediction>,
}

fn build_corpus(n: usize, seed: u64) -> Vec<CorpusItem> {
    let mut rng = Rng::new(seed);
    let mut corpus = Vec::with_capacity(n);
    for _ in 0..n {
        let (labels, sources) = generate_trace(&mut rng);
        let draws: Vec<f64> = (0..labels.len()).map(|_| rng.uniform()).collect();
        let ours = simulate_prm(&labels, &sources, &mut rng, TAU, Some(&draws));
        let binary = simulate_binary_prm(&labels, &mut rng, TAU);
        let naive = simulate_naive_prm(&labels, &mut rng, TAU);
        corpus.push(CorpusItem { labels, sources, draws, ours, binary, naive });
    }
    corpus
}

fn pred_labels(preds: &[Prediction]) -> Vec<u8> {
    preds.iter().map(|p| predicted_label(&p.label_probs)).collect()
}

fn pred_sources(preds: &[Prediction]) -> Vec<Option<usize>> {
    preds.iter().enumerate().map(|(t, p)| predicted_source(&p.source_probs, t)).collect()
}

fn probs_of(preds: &[Prediction]) -> Vec<[f64; 3]> {
    preds.iter().map(|p| p.label_probs).collect()
}

fn experiment_2(corpus: &[CorpusItem]) {
    let (mut n_all, mut n_und) = (0u64, 0u64);
    let (mut prm_ok, mut first_ok, mut near_ok) = (0u64, 0u64, 0u64);
    let (mut prm_u, mut first_u, mut near_u) = (0u64, 0u64, 0u64);
    for item in corpus {
        let pl = pred_labels(&item.ours);
        let ps = pred_sources(&item.ours);
        let flagged = flagged_steps(&probs_of(&item.ours), TAU);
        let flagged_set: Vec<bool> = {
            let mut v = vec![false; item.labels.len()];
            for t in flagged {
                v[t] = true;
            }
            v
        };
        for (t, &c) in item.labels.iter().enumerate() {
            if c != INHERITED {
                continue;
            }
            n_all += 1;
            if ps[t] == item.sources[t] {
                prm_ok += 1;
            }
            if heuristic_source(&pl, t, "first") == item.sources[t] {
                first_ok += 1;
            }
            if heuristic_source(&pl, t, "nearest") == item.sources[t] {
                near_ok += 1;
            }
            if !flagged_set[item.sources[t].unwrap()] {
                n_und += 1;
                if ps[t] == item.sources[t] {
                    prm_u += 1;
                }
                if heuristic_source(&pl, t, "first") == item.sources[t] {
                    first_u += 1;
                }
                if heuristic_source(&pl, t, "nearest") == item.sources[t] {
                    near_u += 1;
                }
            }
        }
    }
    let prm = prm_ok as f64 / n_all as f64;
    let first = first_ok as f64 / n_all as f64;
    let near = near_ok as f64 / n_all as f64;
    let prm_und = prm_u as f64 / n_und as f64;
    let first_und = first_u as f64 / n_und as f64;
    let near_und = near_u as f64 / n_und as f64;
    println!("E2 source accuracy (n={} inherited, {} initially-undetected):", n_all, n_und);
    println!("   PRM argmax-source : {:.3} overall / {:.3} undetected (paper 0.841 / 0.314)", prm, prm_und);
    println!("   first-error heur. : {:.3} overall / {:.3} undetected (paper 0.546 / 0.000)", first, first_und);
    println!("   nearest-error heur: {:.3} overall / {:.3} undetected (paper 0.692 / 0.141)", near, near_und);
    check(prm > first && prm > near, "PRM source accuracy must beat both heuristics");
    check(first_und == 0.0, "first-error heuristic is 0 on undetected sources by construction");
    check(prm_und > near_und && prm_und > 0.15, "PRM must rescue a substantial share of undetected sources");
}

fn pooled_f1(corpus: &[CorpusItem], which: &str) -> f64 {
    let (mut tp, mut fp, mut fn_) = (0u64, 0u64, 0u64);
    for item in corpus {
        let preds = match which {
            "ours" => &item.ours,
            "binary" => &item.binary,
            _ => &item.naive,
        };
        let flagged = flagged_steps(&probs_of(preds), TAU);
        let (_, _, _, a, b, c) = error_detection_f1(&item.labels, &flagged);
        tp += a;
        fp += b;
        fn_ += c;
    }
    let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
    let rec = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
    if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 }
}

fn experiment_3(corpus: &[CorpusItem]) {
    let ours = pooled_f1(corpus, "ours");
    let binary = pooled_f1(corpus, "binary");
    let naive = pooled_f1(corpus, "naive");
    println!("E3 error-detection F1 (pooled, {} traces): ours {:.3}, binary {:.3}, naive {:.3} (paper 0.852 / 0.688 / 0.754)",
             corpus.len(), ours, binary, naive);
    check(ours > naive && naive > binary, "F1 ordering must be ours > naive > binary, as in the paper");
}

fn experiment_4(corpus: &[CorpusItem]) {
    let mut all_ref = Vec::new();
    let mut all_pred = Vec::new();
    let mut inhs = Vec::new();
    for item in corpus {
        let pl = pred_labels(&item.ours);
        let ps = pred_sources(&item.ours);
        all_ref.extend_from_slice(&item.labels);
        all_pred.extend_from_slice(&pl);
        if item.labels.iter().any(|&c| c == INHERITED) {
            inhs.push(inherited_accuracy(&item.labels, &item.sources, &pl, &ps));
        }
    }
    let macro_v = macro_f1(&all_ref, &all_pred);
    let inh = inhs.iter().sum::<f64>() / inhs.len() as f64;
    println!("E4 macro-F1 {:.3} (paper 0.812); inherited accuracy {:.3} (paper 0.798)", macro_v, inh);
    check(macro_v > 0.6, "macro-F1 must clear 0.6 with the stated sim");
    check(inh > 0.6, "inherited accuracy must clear 0.6 with the stated sim");
}

fn iterative_revise(labels: &[u8], sources: &[Option<usize>], rule: &str, rng: &mut Rng, init_draws: &[f64]) -> bool {
    let mut cur_labels = labels.to_vec();
    let mut cur_sources = sources.to_vec();
    let mut draws = init_draws.to_vec();
    for _ in 0..3 {
        if trace_is_clean(&cur_labels) {
            return true;
        }
        let preds = simulate_prm(&cur_labels, &cur_sources, rng, TAU, Some(&draws));
        let restart = restart_point(&preds, TAU, rule);
        let restart = match restart {
            None => return false,
            Some(r) => r,
        };
        let new_labels = revise_trace(&cur_labels, restart.into(), rng, 0.90, 0.25, 0.06);
        let new_sources: Vec<Option<usize>> = if new_labels[restart] == CORRECT {
            let mut ns = cur_sources[..restart].to_vec();
            ns.extend(std::iter::repeat_n(None, new_labels.len() - restart));
            ns
        } else {
            let mut ns = cur_sources[..restart].to_vec();
            ns.push(None);
            ns.extend(std::iter::repeat_n(Some(restart), new_labels.len() - restart - 1));
            ns
        };
        draws = draws[..restart].to_vec();
        draws.extend((0..new_labels.len() - restart).map(|_| rng.uniform()));
        cur_labels = new_labels;
        cur_sources = new_sources;
    }
    trace_is_clean(&cur_labels)
}

fn experiment_5(corpus: &[CorpusItem]) {
    let mut rng = Rng::new(1234);
    let (mut n, mut src_ok, mut first_ok) = (0u64, 0u64, 0u64);
    let (mut n_und, mut src_u, mut first_u) = (0u64, 0u64, 0u64);
    for item in corpus {
        if !item.labels.contains(&ERROR) {
            continue;
        }
        n += 1;
        let flagged = flagged_steps(&probs_of(&item.ours), TAU);
        if iterative_revise(&item.labels, &item.sources, "predicted_source", &mut rng, &item.draws) {
            src_ok += 1;
        }
        if iterative_revise(&item.labels, &item.sources, "first_error", &mut rng, &item.draws) {
            first_ok += 1;
        }
        let first_err = item.labels.iter().position(|&c| c == ERROR).unwrap();
        if !flagged.contains(&first_err) {
            n_und += 1;
            if iterative_revise(&item.labels, &item.sources, "predicted_source", &mut rng, &item.draws) {
                src_u += 1;
            }
            if iterative_revise(&item.labels, &item.sources, "first_error", &mut rng, &item.draws) {
                first_u += 1;
            }
        }
    }
    let src_acc = src_ok as f64 / n as f64;
    let first_acc = first_ok as f64 / n as f64;
    println!("E5 iterative revision success (<=3 attempts) on {} traces with an error: predicted-source {:.3}, first-error {:.3} (paper answer acc 83.03 vs 77.06)",
             n, src_acc, first_acc);
    if n_und > 0 {
        println!("   on {} traces whose error source was initially undetected: predicted-source {:.3}, first-error {:.3}",
                 n_und, src_u as f64 / n_und as f64, first_u as f64 / n_und as f64);
    }
    check(src_acc > first_acc, "predicted-source revision must beat first-error revision");
    check(n_und > 0 && (src_u as f64 / n_und as f64) > (first_u as f64 / n_und as f64),
          "the gain must concentrate on initially-undetected sources");
}

fn experiment_6(seed: u64) {
    let mut rng = Rng::new(seed);
    let n_questions = 2000;
    let n_traces = 4;
    let mut wins = [0u64; 3];
    for _ in 0..n_questions {
        let correct = (b'A' + rng.below(5) as u8) as char;
        let mut pool: [Vec<(f64, char)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for _ in 0..n_traces {
            let (labels, sources) = generate_trace(&mut rng);
            let clean = trace_is_clean(&labels);
            let ans = if rng.uniform() < if clean { 0.8 } else { 0.2 } {
                correct
            } else {
                let mut opts: Vec<char> = "ABCDE".chars().filter(|&a| a != correct).collect();
                let pick = rng.below(opts.len());
                opts.remove(pick)
            };
            for (k, preds) in [
                simulate_prm(&labels, &sources, &mut rng, TAU, None),
                simulate_binary_prm(&labels, &mut rng, TAU),
                simulate_naive_prm(&labels, &mut rng, TAU),
            ]
            .into_iter()
            .enumerate()
            {
                pool[k].push((trace_score(&probs_of(&preds)), ans));
            }
        }
        for k in 0..3 {
            let scores: Vec<f64> = pool[k].iter().map(|(s, _)| *s).collect();
            let answers: Vec<char> = pool[k].iter().map(|(_, a)| *a).collect();
            if scrm_select(&scores, &answers) == Some(correct) {
                wins[k] += 1;
            }
        }
    }
    let rates: Vec<f64> = wins.iter().map(|&w| w as f64 / n_questions as f64).collect();
    println!("E6 SC+RM answer accuracy ({} questions x {} traces): ours {:.3}, binary {:.3}, naive {:.3} (paper MedQA 0.7785 / 0.7376 / 0.7101)",
             n_questions, n_traces, rates[0], rates[1], rates[2]);
    check(rates[0] > rates[1] && rates[0] > rates[2],
          "SC+RM with the pessimistic PRM must pick the correct answer most often");
}

fn main() {
    let seed: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);
    println!("pessimistic PRM Rust verify -- arXiv:2612.04036, tau={:.2}, N={} traces, seed={}",
             TAU, N_TRACES, seed);
    experiment_1();
    let corpus = build_corpus(N_TRACES, seed);
    experiment_2(&corpus);
    experiment_3(&corpus);
    experiment_4(&corpus);
    experiment_5(&corpus);
    experiment_6(777);
    println!("ALL PESSIMISTIC-PRM RUST CHECKS PASSED");
}
