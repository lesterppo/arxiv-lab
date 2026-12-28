//! Authorization-preserving context core (arXiv:2612.40743), Rust port.
//! Meet algebra + proof-carrying transform checker + deterministic parity
//! case generator shared byte-for-byte with the Python module. Zero deps.

pub fn meet_role(a: i64, b: i64) -> i64 { a.min(b) }
pub fn meet_purpose(a: i64, b: i64) -> i64 { a & b }
pub fn meet_obligations(a: i64, b: i64) -> i64 { a | b }

/// Half-open [t0,t1) intersection; None when empty.
pub fn meet_validity(a: (i64, i64), b: (i64, i64)) -> Option<(i64, i64)> {
    let (lo, hi) = (a.0.max(b.0), a.1.min(b.1));
    if lo < hi { Some((lo, hi)) } else { None }
}

/// Exact scope meet: itself if equal, else bottom (None).
pub fn meet_scope(a: Option<i64>, b: Option<i64>) -> Option<i64> {
    match (a, b) {
        (Some(x), Some(y)) if x == y => Some(x),
        _ => None,
    }
}

/// Merge handle->value maps; false on conflicting values (INDETERMINATE).
pub fn merge_ok(maps: &[Vec<(i64, i64)>]) -> bool {
    let mut seen: Vec<(i64, i64)> = Vec::new();
    for m in maps {
        for &(k, v) in m {
            if let Some(&(_, old)) = seen.iter().find(|&&(kk, _)| kk == k) {
                if old != v { return false; }
            } else {
                seen.push((k, v));
            }
        }
    }
    true
}

#[derive(Clone, Debug, PartialEq)]
pub struct Capsule {
    pub role: i64,
    pub purpose: i64,
    pub validity: (i64, i64),
    pub obligations: i64,
    pub scope: i64,
}

/// Canonical meet of parents + transform profile; None if inadmissible
/// (cross-scope, empty purpose/validity intersection, map conflict).
/// Each entry: (role, purpose, t0, tlen, obligations, scope, pol, epoch)
/// where pol/epoch are single (handle, value) pairs.
#[allow(clippy::type_complexity)]
pub fn meet_capsule(
    parents: &[(i64, i64, i64, i64, i64, i64, (i64, i64), (i64, i64))],
    tau: (i64, i64, i64, i64, i64, i64, (i64, i64), (i64, i64)),
) -> Option<Capsule> {
    if parents.is_empty() || parents.iter().any(|p| p.5 != tau.5) {
        return None;
    }
    let mut role = tau.0;
    let mut purpose = tau.1;
    let mut validity = Some((tau.2, tau.2 + tau.3));
    let mut obligations = tau.4;
    for p in parents {
        role = meet_role(role, p.0);
        purpose = meet_purpose(purpose, p.1);
        validity = validity.and_then(|v| meet_validity(v, (p.2, p.2 + p.3)));
        obligations = meet_obligations(obligations, p.4);
    }
    let validity = validity?;
    if purpose == 0 {
        return None;
    }
    let pol: Vec<Vec<(i64, i64)>> =
        std::iter::once(vec![tau.6]).chain(parents.iter().map(|p| vec![p.6])).collect();
    let ep: Vec<Vec<(i64, i64)>> =
        std::iter::once(vec![tau.7]).chain(parents.iter().map(|p| vec![p.7])).collect();
    if !merge_ok(&pol) || !merge_ok(&ep) {
        return None;
    }
    Some(Capsule { role, purpose, validity, obligations, scope: tau.5 })
}

/// Independent checker: narrowing allowed for role/purpose/validity,
/// obligations must match the meet exactly (no drop, no invention).
pub fn check_claimed(claimed: &Capsule, meet: &Capsule) -> bool {
    claimed.scope == meet.scope
        && (0..=meet.role).contains(&claimed.role)
        && claimed.purpose != 0
        && claimed.purpose & !meet.purpose == 0
        && meet.validity.0 <= claimed.validity.0
        && claimed.validity.0 < claimed.validity.1
        && claimed.validity.1 <= meet.validity.1
        && claimed.obligations == meet.obligations
}

fn lcg(state: i64) -> i64 {
    (1103515245i64.wrapping_mul(state).wrapping_add(12345)) & 0x7FFF_FFFF
}

/// Deterministic parity case; byte-identical spec to Python parity_case.
pub fn parity_case(seed: i64) -> String {
    let mut state = seed + 12345;
    let mut draws: Vec<i64> = Vec::new();
    let nxt = |state: &mut i64, draws: &mut Vec<i64>, modulo: i64| -> i64 {
        *state = lcg(*state);
        draws.push(*state % modulo);
        *state % modulo
    };
    let npar = 1 + nxt(&mut state, &mut draws, 4);
    let mut parents = Vec::new();
    for _ in 0..npar {
        parents.push((
            nxt(&mut state, &mut draws, 5),
            1 + nxt(&mut state, &mut draws, 15),
            nxt(&mut state, &mut draws, 6),
            1 + nxt(&mut state, &mut draws, 5),
            nxt(&mut state, &mut draws, 16),
            nxt(&mut state, &mut draws, 3),
            (nxt(&mut state, &mut draws, 3), nxt(&mut state, &mut draws, 3)),
            (nxt(&mut state, &mut draws, 3), nxt(&mut state, &mut draws, 3)),
        ));
    }
    let tau = (
        nxt(&mut state, &mut draws, 5),
        1 + nxt(&mut state, &mut draws, 15),
        nxt(&mut state, &mut draws, 6),
        1 + nxt(&mut state, &mut draws, 5),
        nxt(&mut state, &mut draws, 16),
        nxt(&mut state, &mut draws, 3),
        (nxt(&mut state, &mut draws, 3), nxt(&mut state, &mut draws, 3)),
        (nxt(&mut state, &mut draws, 3), nxt(&mut state, &mut draws, 3)),
    );
    let role = parents.iter().map(|p| p.0).chain([tau.0]).min().unwrap();
    let mut purpose = tau.1;
    let mut validity = Some((tau.2, tau.2 + tau.3));
    let mut oblig = tau.4;
    for p in &parents {
        purpose &= p.1;
        validity = validity.and_then(|v| meet_validity(v, (p.2, p.2 + p.3)));
        oblig |= p.4;
    }
    let scope_ok = parents.iter().all(|p| p.5 == tau.5) as i64;
    let pol: Vec<Vec<(i64, i64)>> =
        std::iter::once(vec![tau.6]).chain(parents.iter().map(|p| vec![p.6])).collect();
    let ep: Vec<Vec<(i64, i64)>> =
        std::iter::once(vec![tau.7]).chain(parents.iter().map(|p| vec![p.7])).collect();
    let pol_ok = merge_ok(&pol) as i64;
    let ep_ok = merge_ok(&ep) as i64;
    let (v0, v1) = validity.unwrap_or((-1, -1));
    let admissible =
        (scope_ok == 1 && pol_ok == 1 && ep_ok == 1 && purpose != 0 && validity.is_some())
            as i64;
    let draws_s: Vec<String> = draws.iter().map(|d| d.to_string()).collect();
    format!(
        "{seed}|{npar}|{role}|{purpose}|{v0}|{v1}|{oblig}|{scope_ok}|{pol_ok}|{ep_ok}|{admissible}|{}",
        draws_s.join(",")
    )
}
