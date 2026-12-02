//! Executable contract witnesses.
//!
//! A witness is a test derived from a docstring contract: raise the
//! documented exception inside the function and assert it propagates.
//! "Executing" a witness means simulating the raise against the function's
//! handler model (see [`crate::handler::raise_in`]) — the trap is defined
//! at exactly that level, so the model-level execution is the executable
//! check, not a metaphor for one.

use crate::contract::Contract;
use crate::handler::{FunctionModel, RaiseOutcome};
use serde::{Deserialize, Serialize};

/// A witness test generated from a contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Witness {
    /// Human-readable test name, e.g. `test_load_config_propagates_ConfigError`.
    pub name: String,
    /// Function under test.
    pub function: String,
    /// Exception the witness raises inside the function.
    pub raises: String,
    /// What the witness asserts: the exception reaches the caller.
    pub expects: WitnessExpectation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WitnessExpectation {
    Propagates,
}

/// Outcome of running a witness against a function model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WitnessOutcome {
    /// The exception propagated: the contract holds.
    Pass,
    /// The exception was swallowed or converted: the witness caught the bug.
    FailSwallowed,
}

/// Generate one witness per contract. Every contract yields exactly one
/// witness — a contract with no witness is a silent hole in the gate.
pub fn generate(contract: &Contract, function_name: &str) -> Witness {
    Witness {
        name: format!(
            "test_{}_propagates_{}",
            function_name,
            contract.exception
        ),
        function: function_name.to_string(),
        raises: contract.exception.clone(),
        expects: WitnessExpectation::Propagates,
    }
}

/// Execute a witness against a function model.
///
/// The witness raises the documented exception **and every known subtype
/// of it**: in Python, a contract on `ValueError` covers all `ValueError`
/// subclasses, so a handler that swallows a subtype (e.g. `ConfigError`)
/// violates the contract even though raising `ValueError` itself
/// propagates. The witness passes iff every case propagates — this is
/// what makes witness outcomes agree with [`crate::handler::classify`]
/// (Pass ⟺ `PropagationVerdict::Propagates`) on every input.
pub fn execute(witness: &Witness, func: &FunctionModel) -> WitnessOutcome {
    let mut cases = vec![witness.raises.clone()];
    for sub in crate::handler::known_types() {
        if sub != witness.raises && crate::handler::catches(&witness.raises, sub) {
            cases.push(sub.to_string());
        }
    }
    for exc in cases {
        match crate::handler::raise_in(func, &exc) {
            RaiseOutcome::Propagated | RaiseOutcome::Reraised(_) => {}
            RaiseOutcome::Swallowed(_) | RaiseOutcome::Converted(_) => {
                return WitnessOutcome::FailSwallowed;
            }
        }
    }
    WitnessOutcome::Pass
}

/// A repaired function is one whose witness passes. This is the paper's
/// acceptance criterion under witness CI: the repair is accepted iff the
/// witness passes, regardless of whether the static-analysis warning is gone.
pub fn repair_accepted(witness: &Witness, func: &FunctionModel) -> bool {
    execute(witness, func) == WitnessOutcome::Pass
}
