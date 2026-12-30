use histbound::*;

fn ev(kind: i64, principal: i64, grant: i64, task: i64, approval: i64,
      session: i64, amount: i64) -> [i64; 7] {
    [kind, principal, grant, task, approval, session, amount]
}

#[test]
fn fragmentation_anchor() {
    let frag = [ev(SPEND, 0, 0, 0, 0, 0, 60), ev(SPEND, 0, 0, 1, 0, 1, 60)];
    assert_eq!(run_binding(F_BUDGET, &frag, 4), vec![1, 0]);
    assert_eq!(run_oracle(F_BUDGET, &frag), vec![1, 0]);
    assert_eq!(run_binding(F_BUDGET, &frag, 0), vec![1, 1]);
}

#[test]
fn coupling_anchor() {
    let coup = [ev(READ, 0, 0, 0, 0, 0, 0), ev(DISCLOSE, 0, 0, 1, 0, 0, 0)];
    assert_eq!(run_binding(F_COOCC, &coup, 4), vec![1]);
    assert_eq!(run_binding(F_COOCC, &coup, 1), vec![0]);
}

#[test]
fn ordering_and_consumption() {
    let tr = [ev(APPROVE, 0, 0, 0, 0, 0, 0), ev(EFFECT, 0, 0, 1, 0, 0, 0),
              ev(EFFECT, 0, 0, 0, 0, 2, 0)];
    assert_eq!(run_binding(F_ORDER, &tr, 4), vec![0, 1]);
    let tr = [ev(USE, 0, 0, 0, 2, 0, 0), ev(USE, 0, 0, 0, 2, 1, 0),
              ev(USE, 0, 0, 0, 3, 1, 0)];
    assert_eq!(run_binding(F_CONSUME, &tr, 4), vec![1, 0, 1]);
    assert_eq!(run_binding(F_CONSUME, &tr, 0), vec![1, 1, 0]);
}

#[test]
fn oracle_agreement_and_determinism() {
    for i in 0..2000i64 {
        let (family, events) = gen_case(424242 + i);
        assert_eq!(run_binding(family, &events, 4),
                   run_oracle(family, &events));
    }
    assert_eq!(parity_digest(200, 700000), parity_digest(200, 700000));
}
