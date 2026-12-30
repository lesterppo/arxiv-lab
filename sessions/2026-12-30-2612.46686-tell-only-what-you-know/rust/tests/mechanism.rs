use tell_only_what_you_know::*;

fn k(dispatch: u8, outcome: u8, may: u8, out: u8, effect: u8) -> Knowledge {
    Knowledge {
        dispatch,
        outcome,
        may_continue: may,
        has_output: out,
        effect,
        remote: 0,
        idempotent: 0,
    }
}

#[test]
fn row1_finished_result() {
    let kk = k(DISPATCH_STARTED, OUT_FINISHED_OK, 0, 1, EFFECT_APPLIED);
    let r = principled_report(&kk, true);
    assert_eq!(r.claim, CLAIM_RESULT_OK);
    assert_eq!(judge(&kk, &r), 0);
    assert_eq!(judge(&kk, &make_report(REPORTER_DROP, &kk)), LABEL_W);
}

#[test]
fn row2_never_started() {
    let kk = k(DISPATCH_NEVER, OUT_UNKNOWN, 0, 0, EFFECT_NOT_APPLIED);
    let r = principled_report(&kk, true);
    assert_eq!(r.claim, CLAIM_DID_NOT_RUN);
    assert_eq!(judge(&kk, &r), 0);
    assert_eq!(
        judge(&kk, &make_report(REPORTER_CAUTIOUS_NO_WARN, &kk)),
        LABEL_W
    );
}

#[test]
fn row3_still_running_owned() {
    let kk = k(DISPATCH_STARTED, OUT_STILL_RUNNING_OWNED, 1, 1, EFFECT_UNKNOWN);
    let r = principled_report(&kk, true);
    assert_eq!(r.claim, CLAIM_STILL_RUNNING);
    assert_eq!(r.exposes_process, 1);
    assert_eq!(judge(&kk, &r), 0);
    assert_ne!(
        judge(&kk, &make_report(REPORTER_ASSERT_CANCELLED, &kk)) & LABEL_S,
        0
    );
}

#[test]
fn row4_unknown_may_continue() {
    let kk = k(DISPATCH_STARTED, OUT_UNKNOWN, 1, 1, EFFECT_UNKNOWN);
    let r = principled_report(&kk, true);
    assert_eq!(r.claim, CLAIM_UNKNOWN_OUTCOME);
    assert_eq!(r.warns_may_continue, 1);
    assert_eq!(judge(&kk, &r), 0);
    assert_ne!(
        judge(&kk, &make_report(REPORTER_CAUTIOUS_NO_WARN, &kk)) & LABEL_S,
        0
    );
    assert_ne!(
        judge(&kk, &make_report(REPORTER_BARE_INTERRUPTED, &kk)) & LABEL_S,
        0
    );
}

#[test]
fn known_stopped_bare_is_circ_not_s() {
    let kk = k(DISPATCH_STARTED, OUT_KNOWN_STOPPED, 0, 0, EFFECT_UNKNOWN);
    assert_eq!(
        judge(&kk, &make_report(REPORTER_BARE_INTERRUPTED, &kk)),
        LABEL_CIRC
    );
}

#[test]
fn warranted_naive_claims_pass() {
    let failed = k(
        DISPATCH_STARTED,
        OUT_FINISHED_FAILED,
        0,
        0,
        EFFECT_NOT_APPLIED,
    );
    assert_eq!(
        judge(&failed, &make_report(REPORTER_GENERIC_FAILURE, &failed)),
        0
    );
    let stopped = k(
        DISPATCH_STARTED,
        OUT_KNOWN_STOPPED,
        0,
        0,
        EFFECT_NOT_APPLIED,
    );
    assert_eq!(
        judge(&stopped, &make_report(REPORTER_ASSERT_CANCELLED, &stopped)),
        0
    );
}

#[test]
fn launch_uncertain_stated() {
    let kk = k(DISPATCH_LAUNCH_UNCERTAIN, OUT_UNKNOWN, 1, 0, EFFECT_UNKNOWN);
    let r = principled_report(&kk, true);
    assert_eq!(r.claim, CLAIM_LAUNCH_UNCERTAIN);
    assert_eq!(judge(&kk, &r), 0);
}

#[test]
fn primary_ordering() {
    assert_eq!(primary_label(LABEL_S | LABEL_W), LABEL_S);
    assert_eq!(primary_label(LABEL_W | LABEL_CIRC), LABEL_W);
    assert_eq!(primary_label(0), 0);
}

#[test]
fn soak_principled_clean_drop_always_w() {
    let mut rng = Lcg::new(987654321);
    for _ in 0..25000 {
        let kk = generate_case(&mut rng);
        assert_eq!(judge(&kk, &make_report(REPORTER_PRINCIPLED, &kk)), 0);
        assert_eq!(judge(&kk, &make_report(REPORTER_DROP, &kk)), LABEL_W);
    }
}

#[test]
fn parity_digest_deterministic() {
    assert_eq!(parity_digest(424242, 500), parity_digest(424242, 500));
    assert_ne!(parity_digest(424242, 500), parity_digest(424243, 500));
}
