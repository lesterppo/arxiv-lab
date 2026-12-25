//! Parity binary: reads parity_cases.json, prints one JSON array of
//! {value, encoding, cert_allow, cert_deny, blocked, false_auth} per case.
use policy_leases::{instance_from_json, solve, Parser};

fn main() {
    let path = std::env::args().nth(1).expect("usage: lease-parity <cases.json>");
    let text = std::fs::read_to_string(&path).expect("read cases");
    let cases = Parser::new(&text).parse();
    let mut out = String::from("[");
    for (idx, case) in cases.as_arr().iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let s = solve(&instance_from_json(case));
        let enc: Vec<String> = s.encoding.iter().map(|b| b.to_string()).collect();
        out.push_str(&format!(
            "{{\"value\":{},\"encoding\":[{}],\"cert_allow\":{},\"cert_deny\":{},\"blocked\":{},\"false_auth\":{}}}",
            s.value, enc.join(","), s.cert_allow, s.cert_deny, s.blocked,
            s.false_auth
        ));
    }
    out.push(']');
    println!("{out}");
}
