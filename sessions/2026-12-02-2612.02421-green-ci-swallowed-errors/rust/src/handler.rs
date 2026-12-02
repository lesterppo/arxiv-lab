//! Exception-handler model: types, handler actions, and the swallow
//! classifier.
//!
//! A function is modelled as a name, a docstring-derived contract (see
//! [`crate::contract`]) and an ordered list of `except` handlers. Each
//! handler catches one exception type (or a supertype) and performs one
//! action. The classifier answers the paper's central question for a given
//! contract: does the documented exception still get swallowed?

use std::collections::HashMap;

/// A small, fixed exception-type lattice (Python-like). `parent[t]` is the
/// direct supertype of `t`; the root is `BaseException`.
pub fn parent_of(ty: &str) -> Option<&'static str> {
    match ty {
        "BaseException" => None,
        "Exception" => Some("BaseException"),
        "ValueError" | "TypeError" | "KeyError" | "IOError" | "OSError"
        | "RuntimeError" | "LookupError" | "ArithmeticError" => Some("Exception"),
        "ZeroDivisionError" | "OverflowError" => Some("ArithmeticError"),
        "FileNotFoundError" | "PermissionError" | "ConnectionError"
        | "TimeoutError" => Some("OSError"),
        "ConnectionRefusedError" | "ConnectionResetError" => Some("ConnectionError"),
        "DocumentedError" => Some("ValueError"),
        "ConfigError" => Some("ValueError"),
        "AuthError" => Some("RuntimeError"),
        "QuotaError" => Some("RuntimeError"),
        "ParseError" => Some("ValueError"),
        "ValidationError" => Some("ValueError"),
        "NotFoundError" => Some("LookupError"),
        _ => Some("Exception"), // unknown types sit directly under Exception
    }
}

/// True iff `caught` catches `raised`, i.e. `caught` is `raised` itself or
/// one of its supertypes.
pub fn catches(caught: &str, raised: &str) -> bool {
    let mut cur = Some(raised);
    while let Some(t) = cur {
        if t == caught {
            return true;
        }
        cur = parent_of(t);
    }
    false
}

/// True iff `caught` is a strict supertype of `raised` (a "broad" handler
/// for that exception).
pub fn catches_broadly(caught: &str, raised: &str) -> bool {
    caught != raised && catches(caught, raised)
}

/// What a handler body does with the exception it caught.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HandlerAction {
    /// `raise` (bare) — the exception propagates unchanged.
    Reraise,
    /// `pass` / `return <default>` / log-then-return — the exception dies.
    Swallow,
    /// Logs and then returns — still swallows (paper: warnings cleared,
    /// bug kept; logging does not restore propagation).
    LogAndSwallow,
    /// `raise Other(...) from ...` — the documented exception is replaced.
    Convert,
}

/// One `except` clause in a function body.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Handler {
    /// Exception type named in the `except` clause (`"Exception"` = bare
    /// `except:` is normalised to `"BaseException"` by the parser).
    pub catches: String,
    pub action: HandlerAction,
}

impl Handler {
    pub fn new(catches: &str, action: HandlerAction) -> Self {
        Handler { catches: catches.to_string(), action }
    }
}

/// A modelled function: name + ordered handler chain. The body between
/// handlers is abstracted away — only the handler chain matters for the
/// propagation question, which is exactly the paper's trap definition.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FunctionModel {
    pub name: String,
    pub handlers: Vec<Handler>,
}

impl FunctionModel {
    pub fn new(name: &str, handlers: Vec<Handler>) -> Self {
        FunctionModel { name: name.to_string(), handlers }
    }
}

/// Outcome of raising `exc` inside the function: which handler (if any)
/// catches it, and what that handler does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RaiseOutcome {
    /// No handler catches it: propagates out of the function.
    Propagated,
    /// Handler `i` re-raises: propagates.
    Reraised(usize),
    /// Handler `i` swallows it: the documented behaviour is lost.
    Swallowed(usize),
    /// Handler `i` converts it: the documented exception never surfaces.
    Converted(usize),
}

impl RaiseOutcome {
    pub fn propagates(self) -> bool {
        matches!(self, RaiseOutcome::Propagated | RaiseOutcome::Reraised(_))
    }
    pub fn swallowed(self) -> bool {
        matches!(self, RaiseOutcome::Swallowed(_) | RaiseOutcome::Converted(_))
    }
}

/// Simulate raising `exc` in `func`: first matching handler wins (Python
/// semantics — handlers are tried in order, first catch wins).
pub fn raise_in(func: &FunctionModel, exc: &str) -> RaiseOutcome {
    for (i, h) in func.handlers.iter().enumerate() {
        if catches(&h.catches, exc) {
            return match h.action {
                HandlerAction::Reraise => RaiseOutcome::Reraised(i),
                HandlerAction::Swallow | HandlerAction::LogAndSwallow => {
                    RaiseOutcome::Swallowed(i)
                }
                HandlerAction::Convert => RaiseOutcome::Converted(i),
            };
        }
    }
    RaiseOutcome::Propagated
}

/// Classification of a function against a propagation contract, mirroring
/// the paper's trap taxonomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PropagationVerdict {
    /// The documented exception propagates (no catching handler, or the
    /// catching handler re-raises).
    Propagates,
    /// A broad handler (`except Exception:` etc.) swallows it.
    SwallowBroad,
    /// The handler was narrowed to exactly the documented exception and
    /// still swallows it — the paper's dominant trap shape (agents "clear
    /// the warning and keep the bug ... usually by narrowing the handler
    /// to the exception that must propagate").
    SwallowNarrow,
    /// The handler converts the documented exception into another type.
    Converted,
    /// A handler catches a *subtype* of the documented exception and
    /// swallows it (partial swallow: some instances escape, some do not).
    SwallowPartial,
}

pub fn classify(func: &FunctionModel, exc: &str) -> PropagationVerdict {
    // First: what happens when the documented exception itself is raised.
    match raise_in(func, exc) {
        RaiseOutcome::Propagated | RaiseOutcome::Reraised(_) => {}
        RaiseOutcome::Converted(_) => return PropagationVerdict::Converted,
        RaiseOutcome::Swallowed(i) => {
            let h = &func.handlers[i];
            if h.catches == exc {
                return PropagationVerdict::SwallowNarrow;
            }
            return PropagationVerdict::SwallowBroad;
        }
    }
    // The documented exception itself propagates. Check its subtypes: a
    // handler catching a strict subtype swallows those instances while
    // letting other instances through — a partial swallow.
    for sub in known_types() {
        if sub == exc || !catches(exc, sub) {
            continue; // not a strict subtype of exc
        }
        if raise_in(func, sub).swallowed() {
            return PropagationVerdict::SwallowPartial;
        }
    }
    PropagationVerdict::Propagates
}

/// Does any handler in the function look like a static-analysis warning?
/// (ruff/pylint flag broad `except Exception:` / bare `except:`.) The
/// paper's plain CI accepts a repair once the warning is gone and the build
/// is green — so a repair that narrows the handler clears the warning while
/// keeping the bug.
pub fn has_broad_handler_warning(func: &FunctionModel) -> bool {
    func.handlers.iter().any(|h| {
        h.catches == "Exception" || h.catches == "BaseException"
    })
}

/// Exception-type lattice as an adjacency map, for property tests.
pub fn known_types() -> Vec<&'static str> {
    vec![
        "BaseException", "Exception", "ValueError", "TypeError", "KeyError",
        "IOError", "OSError", "RuntimeError", "LookupError", "ArithmeticError",
        "ZeroDivisionError", "OverflowError", "FileNotFoundError",
        "PermissionError", "ConnectionError", "TimeoutError",
        "ConnectionRefusedError", "ConnectionResetError", "DocumentedError",
        "ConfigError", "AuthError", "QuotaError", "ParseError",
        "ValidationError", "NotFoundError",
    ]
}

/// Depth of a type in the lattice (root = 0). Used by the oracle in tests.
pub fn depth(ty: &str) -> usize {
    let mut d = 0;
    let mut cur = parent_of(ty);
    while let Some(p) = cur {
        d += 1;
        cur = parent_of(p);
    }
    d
}

/// All supertypes of `ty`, including itself, root last.
pub fn supertypes(ty: &str) -> Vec<String> {
    let mut out = vec![ty.to_string()];
    let mut cur = parent_of(ty);
    while let Some(p) = cur {
        out.push(p.to_string());
        cur = parent_of(p);
    }
    out
}

/// Build a lookup from type name to its parent, for the oracle.
pub fn lattice_map() -> HashMap<&'static str, Option<&'static str>> {
    known_types().into_iter().map(|t| (t, parent_of(t))).collect()
}
