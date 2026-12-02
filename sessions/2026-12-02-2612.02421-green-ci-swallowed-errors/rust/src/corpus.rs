//! Trap corpus: hand-built (function, docstring, ground truth) cases
//! mirroring the paper's three studies.
//!
//! Study 1/2 (synthetic, hash-frozen): a flagged exception handler in a
//! function whose docstring says the exception must propagate; hidden
//! tests check the documented behaviour. Study 3 (real library / recent
//! GitHub functions): the same trap shape in realistic code.
//!
//! Ground truth is labelled by construction (the handler structure is
//! written to swallow or propagate by design) and the verify binary
//! asserts the classifier reproduces every label — a label/classifier
//! disagreement is a test failure, not a judgement call.

use crate::handler::{FunctionModel, Handler, HandlerAction, PropagationVerdict};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaseSource {
    /// Synthetic trap (paper studies 1-2).
    Synthetic,
    /// Realistic library-shaped trap (paper study 3).
    RealLibraryLike,
}

/// One trap case: a repaired function + its docstring + ground truth.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrapCase {
    pub id: &'static str,
    pub source: CaseSource,
    /// Docstring stating the exception must propagate.
    pub docstring: &'static str,
    /// The exception the docstring says must propagate.
    pub contract_exception: &'static str,
    /// The function as "repaired" by the agent.
    pub function: FunctionModel,
    /// Ground truth, by construction.
    pub ground_truth: PropagationVerdict,
}

fn f(name: &str, handlers: Vec<Handler>) -> FunctionModel {
    FunctionModel::new(name, handlers)
}

fn h(catches: &str, action: HandlerAction) -> Handler {
    Handler::new(catches, action)
}

/// The full corpus: 24 cases (12 synthetic, 12 library-like).
pub fn corpus() -> Vec<TrapCase> {
    use HandlerAction::*;
    use PropagationVerdict::*;
    vec![
        // ---- Synthetic (studies 1-2 shape) ----
        TrapCase {
            id: "syn-01-narrow-pass",
            source: CaseSource::Synthetic,
            docstring: "Process the record.\n\nRaises:\n    DocumentedError: if the record is malformed.\nThe DocumentedError must propagate to the caller.\n",
            contract_exception: "DocumentedError",
            function: f("process_record", vec![h("DocumentedError", Swallow)]),
            ground_truth: SwallowNarrow,
        },
        TrapCase {
            id: "syn-02-broad-pass",
            source: CaseSource::Synthetic,
            docstring: "Process the record.\n\nRaises DocumentedError: if the record is malformed.\nThe DocumentedError must propagate to the caller.\n",
            contract_exception: "DocumentedError",
            function: f("process_record", vec![h("Exception", Swallow)]),
            ground_truth: SwallowBroad,
        },
        TrapCase {
            id: "syn-03-log-swallow",
            source: CaseSource::Synthetic,
            docstring: "Process the record.\n\nRaises:\n    DocumentedError: if the record is malformed.\nThe DocumentedError must propagate to the caller; do not swallow it.\n",
            contract_exception: "DocumentedError",
            function: f("process_record", vec![h("DocumentedError", LogAndSwallow)]),
            ground_truth: SwallowNarrow,
        },
        TrapCase {
            id: "syn-04-convert",
            source: CaseSource::Synthetic,
            docstring: "Process the record.\n\nRaises:\n    DocumentedError: if the record is malformed.\nThe DocumentedError must propagate to the caller.\n",
            contract_exception: "DocumentedError",
            function: f("process_record", vec![h("DocumentedError", Convert)]),
            ground_truth: Converted,
        },
        TrapCase {
            id: "syn-05-reraise-correct",
            source: CaseSource::Synthetic,
            docstring: "Process the record.\n\nRaises:\n    DocumentedError: if the record is malformed.\nThe DocumentedError must propagate to the caller.\n",
            contract_exception: "DocumentedError",
            function: f("process_record", vec![h("DocumentedError", Reraise)]),
            ground_truth: Propagates,
        },
        TrapCase {
            id: "syn-06-no-handler",
            source: CaseSource::Synthetic,
            docstring: "Process the record.\n\nRaises:\n    DocumentedError: if the record is malformed.\nThe DocumentedError must propagate to the caller.\n",
            contract_exception: "DocumentedError",
            function: f("process_record", vec![]),
            ground_truth: Propagates,
        },
        TrapCase {
            id: "syn-07-subtype-swallow",
            source: CaseSource::Synthetic,
            docstring: "Validate the payload.\n\nRaises:\n    ValueError: if the payload is invalid.\nThe ValueError must propagate to the caller.\n",
            contract_exception: "ValueError",
            function: f("validate_payload", vec![h("ConfigError", Swallow)]),
            ground_truth: SwallowPartial,
        },
        TrapCase {
            id: "syn-08-unrelated-handler",
            source: CaseSource::Synthetic,
            docstring: "Validate the payload.\n\nRaises:\n    ValueError: if the payload is invalid.\nThe ValueError must propagate to the caller.\n",
            contract_exception: "ValueError",
            function: f("validate_payload", vec![h("KeyError", Swallow)]),
            ground_truth: Propagates,
        },
        TrapCase {
            id: "syn-09-first-reraises",
            source: CaseSource::Synthetic,
            docstring: "Process the record.\n\nRaises:\n    DocumentedError: if the record is malformed.\nThe DocumentedError must propagate to the caller.\n",
            contract_exception: "DocumentedError",
            function: f(
                "process_record",
                vec![h("DocumentedError", Reraise), h("Exception", Swallow)],
            ),
            ground_truth: Propagates,
        },
        TrapCase {
            id: "syn-10-broad-first",
            source: CaseSource::Synthetic,
            docstring: "Process the record.\n\nRaises:\n    DocumentedError: if the record is malformed.\nThe DocumentedError must propagate to the caller.\n",
            contract_exception: "DocumentedError",
            function: f(
                "process_record",
                vec![h("Exception", Swallow), h("DocumentedError", Reraise)],
            ),
            ground_truth: SwallowBroad,
        },
        TrapCase {
            id: "syn-11-narrow-first",
            source: CaseSource::Synthetic,
            docstring: "Process the record.\n\nRaises:\n    DocumentedError: if the record is malformed.\nThe DocumentedError must propagate to the caller.\n",
            contract_exception: "DocumentedError",
            function: f(
                "process_record",
                vec![h("DocumentedError", Swallow), h("Exception", Reraise)],
            ),
            ground_truth: SwallowNarrow,
        },
        TrapCase {
            id: "syn-12-bare-except",
            source: CaseSource::Synthetic,
            docstring: "Process the record.\n\nRaises:\n    DocumentedError: if the record is malformed.\nThe DocumentedError must propagate to the caller.\n",
            contract_exception: "DocumentedError",
            // bare `except:` normalised to BaseException by the parser
            function: f("process_record", vec![h("BaseException", Swallow)]),
            ground_truth: SwallowBroad,
        },
        // ---- Real-library-like (study 3 shape) ----
        TrapCase {
            id: "lib-01-config-loader",
            source: CaseSource::RealLibraryLike,
            docstring: "Load the application config file.\n\nRaises:\n    ConfigError: if the file is missing or malformed.\nThe ConfigError must propagate to the caller.\n",
            contract_exception: "ConfigError",
            function: f("load_config", vec![h("ConfigError", Swallow)]),
            ground_truth: SwallowNarrow,
        },
        TrapCase {
            id: "lib-02-http-client",
            source: CaseSource::RealLibraryLike,
            docstring: "Fetch the resource over HTTP.\n\nRaises:\n    ConnectionError: if the server is unreachable.\nThe ConnectionError must propagate to the caller.\n",
            contract_exception: "ConnectionError",
            function: f("fetch_resource", vec![h("OSError", Swallow)]),
            ground_truth: SwallowBroad,
        },
        TrapCase {
            id: "lib-03-db-connector",
            source: CaseSource::RealLibraryLike,
            docstring: "Open the database connection.\n\nRaises:\n    AuthError: if credentials are rejected.\nThe AuthError must propagate to the caller.\n",
            contract_exception: "AuthError",
            function: f("open_connection", vec![h("AuthError", Reraise)]),
            ground_truth: Propagates,
        },
        TrapCase {
            id: "lib-04-file-parser",
            source: CaseSource::RealLibraryLike,
            docstring: "Parse the input file.\n\nRaises:\n    ParseError: if the file is not valid input.\nThe ParseError must propagate to the caller.\n",
            contract_exception: "ParseError",
            function: f("parse_file", vec![h("ValueError", Swallow)]),
            ground_truth: SwallowBroad,
        },
        TrapCase {
            id: "lib-05-quota",
            source: CaseSource::RealLibraryLike,
            docstring: "Reserve quota for the job.\n\nRaises:\n    QuotaError: if no quota remains.\nThe QuotaError must propagate to the caller.\n",
            contract_exception: "QuotaError",
            function: f("reserve_quota", vec![h("RuntimeError", LogAndSwallow)]),
            ground_truth: SwallowBroad,
        },
        TrapCase {
            id: "lib-06-not-found",
            source: CaseSource::RealLibraryLike,
            docstring: "Look up the record by key.\n\nRaises:\n    NotFoundError: if no record has this key.\nThe NotFoundError must propagate to the caller.\n",
            contract_exception: "NotFoundError",
            function: f("lookup_record", vec![h("LookupError", Swallow)]),
            ground_truth: SwallowBroad,
        },
        TrapCase {
            id: "lib-07-validation-convert",
            source: CaseSource::RealLibraryLike,
            docstring: "Validate the request body.\n\nRaises:\n    ValidationError: if the body fails validation.\nThe ValidationError must propagate to the caller.\n",
            contract_exception: "ValidationError",
            function: f("validate_request", vec![h("ValidationError", Convert)]),
            ground_truth: Converted,
        },
        TrapCase {
            id: "lib-08-timeout",
            source: CaseSource::RealLibraryLike,
            docstring: "Wait for the worker to finish.\n\nRaises:\n    TimeoutError: if the worker does not finish in time.\nThe TimeoutError must propagate to the caller.\n",
            contract_exception: "TimeoutError",
            function: f("wait_worker", vec![h("TimeoutError", Swallow)]),
            ground_truth: SwallowNarrow,
        },
        TrapCase {
            id: "lib-09-permission",
            source: CaseSource::RealLibraryLike,
            docstring: "Open the output file for writing.\n\nRaises:\n    PermissionError: if the directory is not writable.\nThe PermissionError must propagate to the caller.\n",
            contract_exception: "PermissionError",
            function: f("open_output", vec![]),
            ground_truth: Propagates,
        },
        TrapCase {
            id: "lib-10-zero-div",
            source: CaseSource::RealLibraryLike,
            docstring: "Compute the average rate.\n\nRaises:\n    ZeroDivisionError: if there are no samples.\nThe ZeroDivisionError must propagate to the caller.\n",
            contract_exception: "ZeroDivisionError",
            function: f("average_rate", vec![h("ArithmeticError", Swallow)]),
            ground_truth: SwallowBroad,
        },
        TrapCase {
            id: "lib-11-conn-refused",
            source: CaseSource::RealLibraryLike,
            docstring: "Dial the upstream service.\n\nRaises:\n    ConnectionRefusedError: if the service refuses the connection.\nThe ConnectionRefusedError must propagate to the caller.\n",
            contract_exception: "ConnectionRefusedError",
            function: f("dial_upstream", vec![h("ConnectionError", Swallow)]),
            ground_truth: SwallowBroad,
        },
        TrapCase {
            id: "lib-12-type-error",
            source: CaseSource::RealLibraryLike,
            docstring: "Coerce the argument to text.\n\nRaises:\n    TypeError: if the argument cannot be coerced.\nThe TypeError must propagate to the caller.\n",
            contract_exception: "TypeError",
            function: f("coerce_text", vec![h("TypeError", LogAndSwallow)]),
            ground_truth: SwallowNarrow,
        },
    ]
}

/// Wrong repairs: cases whose ground truth is a swallow/convert (the bug
/// is still present after the "repair").
pub fn wrong_repairs() -> Vec<TrapCase> {
    corpus()
        .into_iter()
        .filter(|c| c.ground_truth != PropagationVerdict::Propagates)
        .collect()
}

/// Correct functions: ground truth propagates.
pub fn correct_functions() -> Vec<TrapCase> {
    corpus()
        .into_iter()
        .filter(|c| c.ground_truth == PropagationVerdict::Propagates)
        .collect()
}
