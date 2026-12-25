//! Integration tests: account invariant soak + selector bound sweep.
use lastplace41406::{selector_gain_bound, PrepaidAccount};

#[test]
fn soak_dirty_stream_keeps_invariant() {
    let mut s: u64 = 0x20261225;
    let mut rnd = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as f64 / (1u64 << 31) as f64
    };
    for budget in [0.0, 2.05, 5.0, 10.0] {
        let mut acc = PrepaidAccount::new(budget);
        let mut pending: Vec<(u64, f64)> = Vec::new();
        for _ in 0..4000 {
            let r = rnd();
            if !pending.is_empty() && r < 0.35 {
                let (aid, d) = pending.remove(0);
                acc.assess(aid, d + [0.0, 1.0, -1.0][(rnd() * 3.0) as usize % 3]);
            } else if r < 0.4 {
                acc.external_harm(0.1);
            } else if let Some(aid) = acc.try_start(0.05, 2.0) {
                let returned = rnd() < 0.6;
                let d = [-3.0, -2.0, -1.0, 0.0, 1.0][(rnd() * 5.0) as usize % 5];
                let e = [0.02, 0.05, 0.2][(rnd() * 3.0) as usize % 3];
                acc.end_attempt(aid, e, returned,
                                if returned { Some(d) } else { None });
                if returned {
                    pending.push((aid, d));
                }
            }
            assert!(acc.u >= -1e-12, "U negative");
            assert!(acc.invariant_error() < 1e-9, "Lemma 1 broken");
            assert!(acc.bound_slack() >= -1e-9, "Theorem 7 broken");
        }
    }
}

#[test]
fn selector_bound_random_sweep() {
    let mut s: u64 = 0x41406;
    let mut rnd = move || {
        s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
        (s >> 33) as f64 / (1u64 << 31) as f64
    };
    for _ in 0..20000 {
        let att = |r: f64| {
            if r < 0.4 {
                (false, 0.0, 0.02)
            } else if r < 0.8 {
                (true, 1.0, 0.02)
            } else {
                (true, -2.0, 0.05)
            }
        };
        let (gain, bound) = selector_gain_bound(
            if rnd() < 0.5 { 0.0 } else { 1.0 },
            att(rnd()),
            att(rnd()),
        );
        assert!(gain - bound <= 1e-12);
    }
}

#[test]
fn missing_assessment_suspends() {
    let mut acc = PrepaidAccount::new(5.0);
    for _ in 0..2 {
        let aid = acc.try_start(0.05, 2.0).unwrap();
        acc.end_attempt(aid, 0.02, true, Some(-1.0));
    }
    assert!(acc.try_start(0.05, 2.0).is_none());
    assert!(acc.n >= -5.0);
}
