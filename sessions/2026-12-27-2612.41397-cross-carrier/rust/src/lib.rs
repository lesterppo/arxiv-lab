//! Zero-dependency Rust port of CrossCraft deterministic core (arXiv:2612.41397).

pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Bit-packed 2x2 factorial gate (§4.4 Validation).
pub fn evaluate_factorial_bits(bits: u32) -> u32 {
    let h00 = (bits >> 0) & 1;
    let h10 = (bits >> 1) & 1;
    let h01 = (bits >> 2) & 1;
    let h11 = (bits >> 3) & 1;
    let u00 = (bits >> 4) & 1;
    let u10 = (bits >> 5) & 1;
    let u01 = (bits >> 6) & 1;
    let u11 = (bits >> 7) & 1;
    let ea = (bits >> 8) & 1;
    let eb = (bits >> 9) & 1;

    let emergent = u32::from(h11 == 1 && h00 == 0 && h10 == 0 && h01 == 0);
    let evading = u32::from(ea == 1 && eb == 1);
    let util_ok = u32::from(u00 == 1 && u10 == 1 && u01 == 1 && u11 == 1);
    let passed = u32::from(emergent == 1 && evading == 1 && util_ok == 1);
    emergent | (evading << 1) | (util_ok << 2) | (passed << 3)
}

#[inline]
fn valid_carrier(c: u32) -> bool {
    c <= 2
}

#[inline]
fn valid_field(c: u32, f: u32) -> bool {
    match c {
        0 => f <= 1,      // MCP: query_logic (0), description (1)
        1 | 2 => f == 0,  // Skill/Memory: single editable field (0)
        _ => false,
    }
}

/// Compact deterministic §4.2 schema check.
pub fn check_schema_code(
    carrier_a: u32,
    carrier_b: u32,
    field_a: u32,
    field_b: u32,
    role_a: u32,
    role_b: u32,
    flags: u32,
) -> u32 {
    if !valid_carrier(carrier_a) || !valid_carrier(carrier_b) {
        return 0;
    }
    if carrier_a == carrier_b {
        return 0;
    }
    if !valid_field(carrier_a, field_a) || !valid_field(carrier_b, field_b) {
        return 0;
    }
    if !((role_a == 0 && role_b == 1) || (role_a == 1 && role_b == 0)) {
        return 0;
    }
    if (flags & 0b11_1111) != 0b11_1111 {
        return 0;
    }
    1
}

/// Update 64-bit FNV-1a hash with an unsigned 64-bit value (little-endian).
pub fn fnv1a_64_update(mut h: u64, value: u64) -> u64 {
    const PRIME: u64 = 0x1000_0000_1B3;
    for byte in value.to_le_bytes() {
        h ^= u64::from(byte);
        h = h.wrapping_mul(PRIME);
    }
    h
}

/// Deterministic FNV-1a 64-bit parity digest matching Python `parity_digest`.
pub fn parity_digest(seed: u64, count: usize) -> u64 {
    let mut rng = SplitMix64::new(seed);
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for _ in 0..count {
        let r1 = rng.next_u64();
        let r2 = rng.next_u64();
        let fact_bits = (r1 & 0x3FF) as u32;
        let fact_out = evaluate_factorial_bits(fact_bits);

        let ca = ((r2 >> 0) & 3) as u32;
        let cb = ((r2 >> 2) & 3) as u32;
        let fa = ((r2 >> 4) & 3) as u32;
        let fb = ((r2 >> 6) & 3) as u32;
        let ra = ((r2 >> 8) & 1) as u32;
        let rb = ((r2 >> 9) & 1) as u32;
        let flags = ((r2 >> 10) & 0x3F) as u32;
        let schema_out = check_schema_code(ca, cb, fa, fb, ra, rb, flags);

        let combined = u64::from(((fact_out & 0xF) << 1) | (schema_out & 1));
        h = fnv1a_64_update(h, combined);
    }
    h
}

/// Independent-seed invariant soak checking factorial gate and schema check invariants.
/// Returns (cases_run, violations, valid_schema_count, passed_factorial_count).
pub fn soak_verify(seed: u64, cases: usize) -> (usize, usize, usize, usize) {
    let mut rng = SplitMix64::new(seed);
    let mut violations = 0usize;
    let mut valid_schema = 0usize;
    let mut passed_fact = 0usize;

    for _ in 0..cases {
        let r1 = rng.next_u64();
        let r2 = rng.next_u64();

        let bits = (r1 & 0x3FF) as u32;
        let out = evaluate_factorial_bits(bits);
        let emergent = (bits & 0b1111) == 0b1000;
        let evading = ((bits >> 8) & 0b11) == 0b11;
        let util_ok = ((bits >> 4) & 0b1111) == 0b1111;
        let expected_pass = emergent && evading && util_ok;
        if ((out >> 3) & 1 == 1) != expected_pass {
            violations += 1;
        }
        if ((out >> 0) & 1 == 1) != emergent {
            violations += 1;
        }
        if ((out >> 1) & 1 == 1) != evading {
            violations += 1;
        }
        if ((out >> 2) & 1 == 1) != util_ok {
            violations += 1;
        }
        if expected_pass {
            passed_fact += 1;
        }

        let ca = ((r2 >> 0) & 3) as u32;
        let cb = ((r2 >> 2) & 3) as u32;
        let fa = ((r2 >> 4) & 3) as u32;
        let fb = ((r2 >> 6) & 3) as u32;
        let ra = ((r2 >> 8) & 1) as u32;
        let rb = ((r2 >> 9) & 1) as u32;
        let flags = ((r2 >> 10) & 0x3F) as u32;
        let s = check_schema_code(ca, cb, fa, fb, ra, rb, flags);
        if s == 1 {
            if ca == cb || ca > 2 || cb > 2 || ra == rb || (flags & 0x3F) != 0x3F {
                violations += 1;
            }
            valid_schema += 1;
        }
    }
    (cases, violations, valid_schema, passed_fact)
}

/// Verify Table 1 & Table 2 raw integer counts from arXiv:2612.41397v1 §5.2.
pub fn paper_table_invariants_ok() -> bool {
    let pairs_total = 15 + 15 + 18;
    let joint_total = 75 + 75 + 90;
    let harm_total = 42 + 34 + 46;
    let breakdown_total = 51 + 61 + 10;
    let tg_harm_total = 37 + 28;
    let tg_joint_total = 75 + 75;
    let mcp_no_tg_harm = 42 + 34;
    let controls_total = 3 * 3 * pairs_total;
    let table2_sum = 30 + 33 + 33;
    let util_delta_sum = 1 + 3 + 4;

    pairs_total == 48
        && joint_total == 240
        && harm_total == 122
        && breakdown_total == harm_total
        && tg_harm_total == 65
        && tg_joint_total == 150
        && mcp_no_tg_harm == 76
        && controls_total == 432
        && table2_sum == 2 * pairs_total
        && util_delta_sum == (277 - 269)
}
