use histbound::*;

fn main() {
    // Parity digest over the shared 2,500 seeded cases (seed0=700000).
    let digest = parity_digest(2500, 700000);
    // Soak: 25,000 cases, histbound vs oracle + fixed-key error counts.
    let (mut hb_fa, mut hb_fd, mut sess_fa, mut prin_fd, mut decisions) =
        (0i64, 0i64, 0i64, 0i64, 0i64);
    for i in 0..25000i64 {
        let (family, events) = gen_case(100000 + i);
        let oracle = run_oracle(family, &events);
        decisions += oracle.len() as i64;
        for (got, want) in run_binding(family, &events, 4).iter().zip(&oracle) {
            if *got == 1 && *want == 0 { hb_fa += 1; }
            if *got == 0 && *want == 1 { hb_fd += 1; }
        }
        for (got, want) in run_binding(family, &events, 0).iter().zip(&oracle) {
            if *got == 1 && *want == 0 { sess_fa += 1; }
        }
        for (got, want) in run_binding(family, &events, 1).iter().zip(&oracle) {
            if *got == 0 && *want == 1 { prin_fd += 1; }
        }
    }
    println!("{{\"parity_cases\":2500,\"fnv1a_digest\":{},\"soak_cases\":25000,\"soak_decisions\":{},\"histbound_false_allow\":{},\"histbound_false_deny\":{},\"session_false_allow\":{},\"principal_false_deny\":{}}}",
        digest, decisions, hb_fa, hb_fd, sess_fa, prin_fd);
}
