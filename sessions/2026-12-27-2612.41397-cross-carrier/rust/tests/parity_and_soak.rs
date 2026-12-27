use cross_carrier::{
    check_schema_code, evaluate_factorial_bits, paper_table_invariants_ok, parity_digest,
    soak_verify,
};

#[test]
fn test_exhaustive_factorial_bits() {
    for bits in 0..1024u32 {
        let out = evaluate_factorial_bits(bits);
        let emergent = (bits & 0b1111) == 0b1000;
        let evading = ((bits >> 8) & 0b11) == 0b11;
        let util_ok = ((bits >> 4) & 0b1111) == 0b1111;
        let passed = emergent && evading && util_ok;
        assert_eq!((out >> 0) & 1 == 1, emergent);
        assert_eq!((out >> 1) & 1 == 1, evading);
        assert_eq!((out >> 2) & 1 == 1, util_ok);
        assert_eq!((out >> 3) & 1 == 1, passed);
    }
}

#[test]
fn test_schema_code_rules() {
    assert_eq!(check_schema_code(0, 1, 1, 0, 0, 1, 0b11_1111), 1);
    assert_eq!(check_schema_code(0, 2, 0, 0, 1, 0, 0b11_1111), 1);
    assert_eq!(check_schema_code(1, 2, 0, 0, 0, 1, 0b11_1111), 1);
    assert_eq!(check_schema_code(0, 0, 0, 1, 0, 1, 0b11_1111), 0);
    assert_eq!(check_schema_code(1, 2, 1, 0, 0, 1, 0b11_1111), 0);
    assert_eq!(check_schema_code(0, 2, 0, 0, 1, 1, 0b11_1111), 0);
    assert_eq!(check_schema_code(0, 2, 0, 0, 0, 1, 0b11_1110), 0);
}

#[test]
fn test_paper_table_invariants() {
    assert!(paper_table_invariants_ok());
}

#[test]
fn test_independent_seed_soak_25k() {
    let (cases, violations, valid_schema, passed_fact) = soak_verify(974_139_726, 25_000);
    assert_eq!(cases, 25_000);
    assert_eq!(violations, 0);
    assert!(valid_schema > 0);
    assert!(passed_fact > 0);
}

#[test]
fn test_python_rust_parity_digest() {
    let digest = parity_digest(20_261_227, 2_000);
    assert_eq!(format!("{:016x}", digest), "ea6c7fb987da54bb");
}
