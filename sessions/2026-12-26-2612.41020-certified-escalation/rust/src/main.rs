//! Parity binary: reads parity_cases.json, prints one JSON array of
//! {selected, value, accepted, valid, queries, optimum, surface_value,
//! pairwise_value} per case.
use certified_escalation::{case_from_json, solve, Parser};

fn main() {
    let path = std::env::args().nth(1).expect("usage: ce-parity <cases.json>");
    let text = std::fs::read_to_string(&path).expect("read cases");
    let cases = Parser::new(&text).parse();
    let mut out = String::from("[");
    for (idx, case) in cases.as_arr().iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let r = solve(&case_from_json(case));
        let sel: Vec<String> = r.selected.iter().map(|b| b.to_string()).collect();
        let q: Vec<String> = r.queries.iter().map(|b| b.to_string()).collect();
        out.push_str(&format!(
            "{{\"selected\":[{}],\"value\":{},\"accepted\":{},\"valid\":{},\"queries\":[{}],\"optimum\":{},\"surface_value\":{},\"pairwise_value\":{}}}",
            sel.join(","),
            r.value,
            r.accepted,
            r.valid,
            q.join(","),
            r.optimum,
            r.surface_value,
            r.pairwise_value
        ));
    }
    out.push(']');
    println!("{out}");
}
