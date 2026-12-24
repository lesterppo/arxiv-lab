//! Parity binary: reads parity_cases.json (path arg), prints
//! {"results":[{"L":...,"cover":[[...]]}, ...]} for Python comparison.
use purl_parity::{certificate, parse_json, Case};
use std::process::ExitCode;

fn main() -> ExitCode {
    let path = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: purl-parity <parity_cases.json>");
            return ExitCode::from(2);
        }
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("read {path}: {e}");
            return ExitCode::from(2);
        }
    };
    let doc = match parse_json(&text) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("parse: {e}");
            return ExitCode::from(2);
        }
    };
    let mut out = String::from("{\"results\":[");
    for (i, case_json) in doc.get("cases").as_arr().iter().enumerate() {
        let case = Case::from_json(case_json);
        match certificate(&case) {
            Ok((l, cover)) => {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&format!("{{\"L\":{l:.17e},\"cover\":["));
                for (s, c) in cover.iter().enumerate() {
                    if s > 0 {
                        out.push(',');
                    }
                    out.push('[');
                    for (k, a) in c.iter().enumerate() {
                        if k > 0 {
                            out.push(',');
                        }
                        out.push_str(&a.to_string());
                    }
                    out.push(']');
                }
                out.push_str("]}");
            }
            Err(e) => {
                eprintln!("case {i}: {e}");
                return ExitCode::from(1);
            }
        }
    }
    out.push_str("]}");
    println!("{out}");
    ExitCode::SUCCESS
}
