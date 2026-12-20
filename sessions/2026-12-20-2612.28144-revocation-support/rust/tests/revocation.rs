use revocation_rs::{run_sweep, revocation_errors, Store, StoreKind};
use std::collections::{BTreeMap, BTreeSet};

fn build(kind: StoreKind) -> Store {
    let mut s = Store::new(kind);
    s.add_claim(0, &[0, 1]); s.add_claim(1, &[0]); s.add_claim(2, &[1]);
    s.add_record(0, 0, vec![0, 2]);
    s.add_record(1, 1, vec![1, 0]);
    s
}
fn support() -> BTreeMap<usize, BTreeSet<usize>> {
    [(0, [0, 1].into_iter().collect()), (1, [0].into_iter().collect()),
     (2, [1].into_iter().collect())].into_iter().collect()
}
#[test]
fn writer_only_errs_both_ways() {
    let mut s = build(StoreKind::WriterOnly); s.revoke(0);
    let (ret, red, _, _) = revocation_errors(&s.visible_claims(), &support(), 0);
    assert_eq!((ret, red), (1, 1));
}
#[test]
fn support_set_exact() {
    let mut s = build(StoreKind::SupportSet); s.revoke(0);
    assert_eq!(s.visible_claims(), [0, 2].into_iter().collect());
}
#[test]
fn fused_leaks_only() {
    let mut s = build(StoreKind::FusedRecord); s.revoke(0);
    let (ret, red, _, _) = revocation_errors(&s.visible_claims(), &support(), 0);
    assert_eq!((ret, red), (1, 0));
}
#[test]
fn sweep_support_set_never_errs() {
    let (_, agg) = run_sweep(500, 100_000);
    assert_eq!(agg[1][0] + agg[1][1], 0);
    assert!(agg[0][0] > 0 && agg[0][1] > 0 && agg[2][0] > 0 && agg[2][1] == 0);
}
#[test]
fn thread_identity() {
    let handles: Vec<_> = (0..8).map(|_| std::thread::spawn(|| run_sweep(200, 7))).collect();
    let first = handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>();
    assert!(first.windows(2).all(|w| w[0] == w[1]));
}
