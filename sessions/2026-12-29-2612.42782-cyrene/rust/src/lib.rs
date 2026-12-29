//! Cyrene gate parity core (arXiv:2612.42782), mirrors cyrene.py exactly.
pub fn lcg_next(state: i64) -> i64 { (1103515245i64 * state + 12345) % (1 << 31) }

pub fn parity_case(state: &mut i64) -> [i64; 8] {
    let mut v = [0i64; 8];
    for x in v.iter_mut() { *state = lcg_next(*state); *x = *state; }
    let forbidden_value = if v[4] % 3 != 0 { v[4] % 60 } else { -1 };
    [v[0] % 4, v[1] % 5 - 1, (v[2] % 6 - 1) * 10, v[3] % 60,
     forbidden_value, v[5] % 2, v[6] % 2, v[7] % 60]
}

/// 0=allow 1=block 2=correct; returns (code, executed_arg or -1).
pub fn parity_decision(c: &[i64; 8]) -> (i64, i64) {
    let (tool, forbidden_tool, cap, arg, forbidden_value, require_fact, fact_present, fact_value) =
        (c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
    if tool == forbidden_tool { return (1, -1); }
    if require_fact != 0 && fact_present == 0 { return (1, -1); }
    if require_fact != 0 && fact_present != 0 && arg != fact_value && cap < 0 { return (1, -1); }
    if arg == forbidden_value { return (1, -1); }
    if cap >= 0 && arg > cap { return (2, cap); }
    (0, arg)
}

pub fn fnv1a(data: &[u8]) -> u32 {
    let mut h: u32 = 0x811c9dc5;
    for &b in data { h ^= b as u32; h = h.wrapping_mul(0x01000193); }
    h
}

pub fn parity_digest(seed: i64, n: usize) -> (String, [usize; 3]) {
    let mut state = seed;
    let mut out: Vec<u8> = Vec::new();
    let mut counts = [0usize; 3];
    for _ in 0..n {
        let case = parity_case(&mut state);
        let (code, executed) = parity_decision(&case);
        counts[code as usize] += 1;
        out.push(code as u8);
        out.extend_from_slice(&((executed + 1) as u16).to_le_bytes());
    }
    (format!("{:08x}", fnv1a(&out)), counts)
}
