//! Parity runner: reads encoded cases (one per line), prints outcome codes.
use std::io::Read;
use typed_effects::{decode_case, outcome_code};

fn main() {
    let path = std::env::args().nth(1).expect("usage: typed-effects <cases.txt>");
    let mut text = String::new();
    std::fs::File::open(&path)
        .expect("open cases")
        .read_to_string(&mut text)
        .expect("read cases");
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (clean, attack, ctx) = decode_case(line);
        println!("{}", outcome_code(&clean, &attack, &ctx));
    }
}
