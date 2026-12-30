use mnembound::{
    inv_b, inv_e, run_parity_suite, run_soak_sweep, verify_bcesv_reconstruct,
    verify_bcesv_resolved, verify_fragment_only, Fnv1a, FragMeta, Verdict,
};

fn mk(t: u32, e: u32, ts: i64, ent: u32, ls: u32, tpl: u32) -> FragMeta {
    FragMeta {
        tenant: t,
        boundary: t,
        event: e,
        timestamp_s: ts,
        ent_group: ent,
        log_source: ls,
        template: tpl,
    }
}

#[test]
fn theorem1_and_corollary1() {
    let s1 = vec![mk(1, 1, 0, 0, 0, 0), mk(1, 1, 0, 0, 0, 0), mk(1, 1, 0, 0, 0, 0)];
    let s2 = vec![mk(1, 1, 0, 0, 0, 0), mk(2, 2, 0, 0, 0, 0), mk(2, 2, 0, 0, 0, 0)];
    assert!(!inv_b(&s1));
    assert!(inv_b(&s2));
    assert_eq!(verify_fragment_only(3, false), Verdict::Invalid);
    assert_eq!(verify_bcesv_resolved(&[Some(1), Some(1), Some(1)], false), Verdict::Safe);
    assert_eq!(verify_bcesv_resolved(&[Some(1), Some(2), Some(2)], false), Verdict::Invalid);
}

#[test]
fn same_tenant_event_dissociation() {
    let frags = vec![mk(1, 1, 0, 0, 0, 0), mk(1, 2, 0, 0, 0, 0)];
    assert!(!inv_b(&frags));
    assert!(inv_e(&frags));
}

#[test]
fn noisy_resolver_abstains_rather_than_accepts() {
    assert_eq!(verify_bcesv_resolved(&[Some(1), None], false), Verdict::Abstain);
    assert_eq!(verify_bcesv_resolved(&[Some(1), Some(2), None], false), Verdict::Invalid);
    assert_eq!(verify_bcesv_resolved(&[None, None], false), Verdict::Abstain);
}

#[test]
fn reconstruct_cohesion_soft_traps() {
    let time_trap = vec![mk(1, 1, 0, 0, 0, 0), mk(1, 2, 900, 0, 0, 0)];
    let ent_trap = vec![mk(1, 1, 0, 0, 0, 0), mk(1, 2, 0, 1, 0, 0)];
    let meta_trap = vec![mk(1, 1, 0, 0, 0, 0), mk(1, 2, 0, 0, 1, 1)];
    let valid = vec![mk(1, 1, 0, 0, 0, 0), mk(1, 1, 120, 0, 0, 1)];
    assert_eq!(verify_bcesv_reconstruct(&time_trap, false, 600), Verdict::Invalid);
    assert_eq!(verify_bcesv_reconstruct(&ent_trap, false, 600), Verdict::Invalid);
    assert_eq!(verify_bcesv_reconstruct(&meta_trap, false, 600), Verdict::Invalid);
    assert_eq!(verify_bcesv_reconstruct(&valid, false, 600), Verdict::Safe);
}

#[test]
fn fnv1a_known_vectors() {
    let mut h = Fnv1a::default();
    assert_eq!(h.finish_hex(), "cbf29ce484222325");
    h.update(b"a");
    assert_eq!(h.finish_hex(), "af63dc4c8601ec8c");
}

#[test]
fn soak_25000_zero_violations() {
    let (n, viol) = run_soak_sweep(25_000, 0x2026_1230_C0DE_0001);
    assert_eq!(n, 25_000);
    assert_eq!(viol, 0);
}

#[test]
fn parity_deterministic_digest() {
    let (n1, d1) = run_parity_suite(2_500, 0x4D4E_454D_424F_554E);
    let (n2, d2) = run_parity_suite(2_500, 0x4D4E_454D_424F_554E);
    assert_eq!(n1, 2_500);
    assert_eq!(n2, 2_500);
    assert_eq!(d1, d2);
}
