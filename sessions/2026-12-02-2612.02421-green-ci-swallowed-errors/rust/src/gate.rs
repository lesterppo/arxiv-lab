//! CI gate simulation: plain CI vs witness CI.
//!
//! Plain CI (the paper's baseline) accepts a repair iff the build is green
//! and no static-analysis warning remains — i.e. no broad `except
//! Exception:` handler. A narrowed handler clears the warning, so plain CI
//! accepts wrong repairs (paper: 85.8% of them).
//!
//! Witness CI additionally runs the contract witness: the repair is
//! accepted iff the witness passes. A narrowed-but-swallowing handler
//! fails the witness, so witness CI rejects the wrong repair (paper:
//! swallow rate 12.6-54.8% -> 0.0-6.0% on witnessed units).

use crate::contract::Contract;
use crate::handler::{has_broad_handler_warning, FunctionModel};
use crate::witness::{self, Witness};
use serde::{Deserialize, Serialize};

/// Outcome of one gate decision on one (function, contract) pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GateDecision {
    Accept,
    Reject,
}

/// Plain CI: accept iff no broad-handler warning. (Build is modelled as
/// always green — the paper's traps are warning-clearing repairs, not
/// build breakers.)
pub fn plain_ci(func: &FunctionModel) -> GateDecision {
    if has_broad_handler_warning(func) {
        GateDecision::Reject
    } else {
        GateDecision::Accept
    }
}

/// Witness CI: accept iff the witness passes. The witness is generated
/// from the contract; if the contract cannot be extracted there is no
/// witness, and the gate falls back to plain CI — recorded explicitly by
/// the caller via the `had_witness` flag in `GateRun`.
pub fn witness_ci(func: &FunctionModel, witness: &Witness) -> GateDecision {
    if witness::repair_accepted(witness, func) {
        GateDecision::Accept
    } else {
        GateDecision::Reject
    }
}

/// One gate evaluation, with provenance about whether a witness existed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateRun {
    pub plain: GateDecision,
    pub witness: GateDecision,
    pub had_witness: bool,
}

/// Evaluate both gates on a (function, contract) pair.
pub fn evaluate(func: &FunctionModel, contract: Option<&Contract>) -> GateRun {
    let plain = plain_ci(func);
    match contract {
        Some(c) => {
            let w = witness::generate(c, &func.name);
            GateRun { plain, witness: witness_ci(func, &w), had_witness: true }
        }
        None => GateRun { plain, witness: plain, had_witness: false },
    }
}

/// Aggregate gate statistics over a set of wrong repairs (functions whose
/// contract is violated, i.e. the documented exception is swallowed).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GateStats {
    pub n_wrong_repairs: usize,
    pub plain_accepted: usize,
    pub witness_accepted: usize,
    pub witness_available: usize,
}

impl GateStats {
    pub fn plain_accept_rate(&self) -> f64 {
        if self.n_wrong_repairs == 0 {
            f64::NAN
        } else {
            self.plain_accepted as f64 / self.n_wrong_repairs as f64
        }
    }
    pub fn witness_accept_rate(&self) -> f64 {
        if self.n_wrong_repairs == 0 {
            f64::NAN
        } else {
            self.witness_accepted as f64 / self.n_wrong_repairs as f64
        }
    }
}

/// Summarise both gates over wrong repairs.
pub fn summarise(runs: &[(GateRun, bool)]) -> GateStats {
    // runs: (gate run, is_wrong_repair)
    let mut s = GateStats::default();
    for (run, wrong) in runs {
        if !*wrong {
            continue;
        }
        s.n_wrong_repairs += 1;
        if run.plain == GateDecision::Accept {
            s.plain_accepted += 1;
        }
        if run.witness == GateDecision::Accept {
            s.witness_accepted += 1;
        }
        if run.had_witness {
            s.witness_available += 1;
        }
    }
    s
}
