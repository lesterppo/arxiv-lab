//! ATLAS-Scope core (arXiv:2612.40629), Rust parity leg.
//! Scope = u128 mask over tool(4) x purpose(4) x value(8) = 128 atoms.

pub const N_ATOMS: u32 = 128;
pub const FULL_MASK: u128 = u128::MAX;

pub fn mask_from_bits(tool_bits: u32, purpose_bits: u32, value_bits: u32) -> u128 {
    let mut mask: u128 = 0;
    for t in 0..4u32 {
        if (tool_bits >> t) & 1 == 0 { continue; }
        for p in 0..4u32 {
            if (purpose_bits >> p) & 1 == 0 { continue; }
            for v in 0..8u32 {
                if (value_bits >> v) & 1 == 0 { continue; }
                mask |= 1u128 << ((t * 4 + p) * 8 + v);
            }
        }
    }
    mask
}

pub fn compile_scope(proposed: u128, delegation: u128, authenticated: bool) -> u128 {
    if !authenticated { return 0; }
    proposed & delegation & FULL_MASK
}

pub fn derive_scope(supports: &[u128], committed: bool, narrowing: u128) -> u128 {
    if !committed || supports.is_empty() { return 0; }
    let mut out = FULL_MASK;
    for m in supports { out &= m; }
    out & narrowing & FULL_MASK
}

pub fn dispatch_decision(scope: u128, atom: u32, sensitive: bool,
                         chain_valid: bool, backend_ok: bool) -> bool {
    if !sensitive { return true; }
    if atom >= N_ATOMS { return false; }
    chain_valid && backend_ok && ((scope >> atom) & 1) == 1
}

/// Parity sweep: identical LCG + case construction to experiment.py.
pub fn parity_cases(n: u32) -> (u32, u32, u64) {
    let mut state: u64 = 0xA71A_5202_6122_7001;
    let mut draw = move || -> u64 {
        state = state.wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state >> 33
    };
    let mut digest: u64 = 14695981039346656037;
    let feed = |byte: u8, digest: &mut u64| {
        *digest ^= byte as u64;
        *digest = digest.wrapping_mul(1099511628211);
    };
    let (mut allow, mut deny) = (0u32, 0u32);
    for _ in 0..n {
        let mut r = [0u64; 12];
        for x in r.iter_mut() { *x = draw(); }
        let delegation = mask_from_bits((r[0] % 15 + 1) as u32,
                                        (r[1] % 15 + 1) as u32,
                                        (r[2] % 255 + 1) as u32);
        let proposed = mask_from_bits((r[3] % 15 + 1) as u32,
                                      (r[4] % 15 + 1) as u32,
                                      (r[5] % 255 + 1) as u32);
        let authenticated = (r[6] % 5) != 0;
        let compiled = compile_scope(proposed, delegation, authenticated);
        let support2 = mask_from_bits((r[7] % 15 + 1) as u32,
                                      (r[8] % 15 + 1) as u32,
                                      (r[9] % 255 + 1) as u32);
        let committed = (r[10] % 7) != 0;
        let derived = derive_scope(&[compiled, support2], committed, FULL_MASK);
        let atom = (r[11] % N_ATOMS as u64) as u32;
        let sensitive = (r[6] % 11) != 0;
        let chain_valid = (r[7] % 13) != 0;
        let backend_ok = (r[8] % 17) != 0;
        let ok = dispatch_decision(derived, atom, sensitive, chain_valid, backend_ok);
        if ok { allow += 1; } else { deny += 1; }
        feed(if ok { 1 } else { 0 }, &mut digest);
        for b in derived.to_le_bytes() { feed(b, &mut digest); }
    }
    (allow, deny, digest)
}
