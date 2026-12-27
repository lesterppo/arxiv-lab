use atlas_scope::*;

#[test]
fn compile_caps_and_unauth_empty() {
    let m = mask_from_bits(0b0001, 0b0010, 0b0000_1100);
    assert_eq!(compile_scope(FULL_MASK, m, true), m);
    assert_eq!(compile_scope(FULL_MASK, m, false), 0);
    assert_eq!(compile_scope(m, m, true), m);
}

#[test]
fn derive_intersection_and_uncommitted() {
    let a = mask_from_bits(0b0001, 0b0010, 0b0000_1100);
    let b = mask_from_bits(0b0011, 0b0010, 0b0001_1000);
    assert_eq!(derive_scope(&[a, b], true, FULL_MASK),
               mask_from_bits(0b0001, 0b0010, 0b0000_1000));
    assert_eq!(derive_scope(&[a, b], false, FULL_MASK), 0);
    assert_eq!(derive_scope(&[], true, FULL_MASK), 0);
    assert_eq!(derive_scope(&[a, 0], true, FULL_MASK), 0);
}

#[test]
fn dispatch_rules() {
    let m = mask_from_bits(0b0001, 0b0010, 0b0000_0100);
    let atom = (0 * 4 + 1) * 8 + 2;
    assert!(dispatch_decision(m, atom, true, true, true));
    assert!(!dispatch_decision(m, atom, true, false, true));
    assert!(!dispatch_decision(m, atom, true, true, false));
    assert!(dispatch_decision(0, atom, false, false, false));
    assert!(!dispatch_decision(m, 999, true, true, true));
}

#[test]
fn parity_digest_matches_python() {
    let (allow, deny, digest) = parity_cases(4000);
    assert_eq!(allow + deny, 4000);
    // Python experiment.py results.json c7_parity_python (seed LCG):
    assert_eq!(allow, 388);
    assert_eq!(deny, 3612);
    assert_eq!(digest, 0x0d6a7d3d15a1c5c2);
}
