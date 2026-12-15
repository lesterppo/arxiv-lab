use ssgm_governed_memory_rs::{Decision, GovernedMemory};

#[test]
fn untrusted_never_overwrites() {
    let mut m = GovernedMemory::new();
    assert_eq!(m.write("k", "truth", 1, 2, "owner", 7), Decision::Accepted);
    assert_eq!(m.write("k", "poison", 1, 0, "web", 1), Decision::Quarantined);
    assert_eq!(m.read("k", 7), Some("truth"));
}

#[test]
fn scoped_read_does_not_leak() {
    let mut m = GovernedMemory::new();
    m.write("k", "secret", 1, 2, "owner", 7);
    assert_eq!(m.read("k", 0b110), None);
    assert_eq!(m.read("k", 1), Some("secret"));
}

#[test]
fn scope_escalation_and_missing_provenance() {
    let mut m = GovernedMemory::new();
    assert_eq!(m.write("x", "v", 4, 2, "tool", 1), Decision::Quarantined);
    assert_eq!(m.write("x", "v", 1, 2, "", 1), Decision::Rejected);
}

#[test]
fn contradiction_quarantine_and_owner_update() {
    let mut m = GovernedMemory::new();
    m.write("k", "truth", 1, 2, "owner", 7);
    assert_eq!(m.write("k", "poison", 1, 2, "tool", 1), Decision::Quarantined);
    assert_eq!(m.write("k", "truth2", 1, 2, "owner", 1), Decision::Accepted);
}

#[test]
fn ledger_repair_restores() {
    let mut m = GovernedMemory::new();
    m.write("k", "truth", 1, 2, "owner", 7);
    m.tamper("k", "corrupted");
    assert!(m.repair("k"));
    assert_eq!(m.read("k", 7), Some("truth"));
    assert!(!m.repair("never-written"));
}
