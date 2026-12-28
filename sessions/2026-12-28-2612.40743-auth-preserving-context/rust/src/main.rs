//! Prints the 2,500 parity lines joined by \n (no trailing newline) so that
//! `cargo run --release | sha256sum` equals the Python parity digest.
use auth_preserving_context::parity_case;

fn main() {
    let lines: Vec<String> = (0..2500).map(parity_case).collect();
    print!("{}", lines.join("\n"));
}
