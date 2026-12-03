//! Parity helper: reads explicit cases from a file and prints the
//! mechanism's outputs, one line per case, for the Python parity
//! sweep (tests/parity_sweep.py) to compare against the Python
//! module. No RNG here -- every number comes from the file, so any
//! difference is a real port divergence.
//!
//! Case format (one per line):
//!   T <n> <labels csv> <ref_sources csv, -1=None>
//!     <label_probs flat csv, 3 per step>
//!     <source_probs flat csv, n per step> <tau>
//!   S <n> <scores csv> <answers, one char each, no separator>
//! Output:
//!   T <flagged csv|- > <pred_labels csv> <pred_sources csv, -1=None>
//!     <restart_src|-1> <restart_first|-1> <trace_score:.17g>
//!     <tp> <fp> <fn> <macro_f1:.17g> <inh_num> <inh_den>
//!     <src_num> <src_den>
//!   S <winner char or ->
//! Usage: pessprm-parity <cases.txt>

use pessimistic_prm_rs::*;
use std::env;
use std::fs;
use std::process::exit;

fn parse_floats(s: &str) -> Vec<f64> {
    if s == "-" || s.is_empty() {
        return Vec::new();
    }
    s.split(',').map(|x| x.parse::<f64>().unwrap()).collect()
}

fn parse_ints(s: &str) -> Vec<i64> {
    if s == "-" || s.is_empty() {
        return Vec::new();
    }
    s.split(',').map(|x| x.parse::<i64>().unwrap()).collect()
}

fn join_ints(v: &[usize]) -> String {
    if v.is_empty() {
        "-".to_string()
    } else {
        v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: pessprm-parity <cases.txt>");
        exit(2);
    }
    let text = fs::read_to_string(&args[1]).expect("read cases file");
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(' ').collect();
        match parts[0] {
            "T" => {
                let n: usize = parts[1].parse().unwrap();
                let labels: Vec<u8> = parse_ints(parts[2]).iter().map(|&x| x as u8).collect();
                let ref_sources: Vec<Option<usize>> = parse_ints(parts[3])
                    .iter()
                    .map(|&x| if x >= 0 { Some(x as usize) } else { None })
                    .collect();
                let lp_flat = parse_floats(parts[4]);
                let sp_flat = parse_floats(parts[5]);
                let tau: f64 = parts[6].parse().unwrap();
                assert_eq!(labels.len(), n);
                assert_eq!(ref_sources.len(), n);
                assert_eq!(lp_flat.len(), 3 * n);
                assert_eq!(sp_flat.len(), n * n);
                let probs: Vec<[f64; 3]> = (0..n)
                    .map(|t| [lp_flat[3 * t], lp_flat[3 * t + 1], lp_flat[3 * t + 2]])
                    .collect();
                let preds: Vec<Prediction> = (0..n)
                    .map(|t| Prediction {
                        label_probs: probs[t],
                        source_probs: sp_flat[t * n..(t + 1) * n].to_vec(),
                    })
                    .collect();
                let flagged = flagged_steps(&probs, tau);
                let pl: Vec<u8> = preds.iter().map(|p| predicted_label(&p.label_probs)).collect();
                let ps: Vec<i64> = (0..n)
                    .map(|t| predicted_source(&preds[t].source_probs, t).map(|x| x as i64).unwrap_or(-1))
                    .collect();
                let rs = restart_point(&preds, tau, "predicted_source").map(|x| x as i64).unwrap_or(-1);
                let rf = restart_point(&preds, tau, "first_error").map(|x| x as i64).unwrap_or(-1);
                let ts = trace_score(&probs);
                let (_, _, _, tp, fp, fn_) = error_detection_f1(&labels, &flagged);
                let mf = macro_f1(&labels, &pl);
                let ps_opt: Vec<Option<usize>> = ps.iter().map(|&x| if x >= 0 { Some(x as usize) } else { None }).collect();
                let (mut inh_n, mut inh_ok) = (0u64, 0u64);
                let (mut src_n, mut src_ok) = (0u64, 0u64);
                for (t, &c) in labels.iter().enumerate() {
                    if c != INHERITED {
                        continue;
                    }
                    src_n += 1;
                    inh_n += 1;
                    if ps_opt[t] == ref_sources[t] {
                        src_ok += 1;
                    }
                    if pl[t] == INHERITED && ps_opt[t] == ref_sources[t] {
                        inh_ok += 1;
                    }
                }
                // Cross-check the count loop against the library fns.
                let inh_acc = inherited_accuracy(&labels, &ref_sources, &pl, &ps_opt);
                let src_acc = source_accuracy(&labels, &ref_sources, &ps_opt, None);
                assert!(((inh_ok as f64 / inh_n.max(1) as f64) - inh_acc).abs() < 1e-12
                    || inh_n == 0);
                assert!(((src_ok as f64 / src_n.max(1) as f64) - src_acc).abs() < 1e-12
                    || src_n == 0);
                println!(
                    "T {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
                    join_ints(&flagged),
                    pl.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
                    ps.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
                    rs,
                    rf,
                    ts,
                    tp,
                    fp,
                    fn_,
                    mf,
                    inh_ok,
                    inh_n,
                    src_ok,
                    src_n
                );
            }
            "S" => {
                let n: usize = parts[1].parse().unwrap();
                let scores = parse_floats(parts[2]);
                let answers: Vec<char> = parts[3].chars().collect();
                assert_eq!(scores.len(), n);
                assert_eq!(answers.len(), n);
                let w = scrm_select(&scores, &answers).unwrap_or('-');
                println!("S {}", w);
            }
            _ => {
                eprintln!("unknown case kind: {}", parts[0]);
                exit(2);
            }
        }
    }
}
