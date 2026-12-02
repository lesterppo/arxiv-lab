//! Docstring contract extraction.
//!
//! The paper's trap is defined by the docstring: it states an exception
//! must propagate (e.g. "Raises DocumentedError: ..." plus "must propagate"
//! / "must not be swallowed"). The CI check and the witness are both
//! derived from this contract, so extraction must be exact and explicit
//! about what it cannot parse.

use serde::{Deserialize, Serialize};

/// A propagation contract extracted from a docstring.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contract {
    /// Exception type the docstring says must propagate.
    pub exception: String,
    /// The docstring explicitly says it must propagate / must not be
    /// swallowed (as opposed to merely listing it under `Raises:`).
    pub explicit_propagate: bool,
    /// The raw docstring line the contract came from (provenance).
    pub source_line: String,
}

/// Failure modes of extraction, kept explicit so a missed contract is a
/// visible miss, not a silent pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtractError {
    /// No `Raises:`-style line naming an exception.
    NoRaisesClause,
    /// A raises line names an exception but no propagation language is
    /// present anywhere in the docstring.
    NoPropagationLanguage,
}

fn clean_token(tok: &str) -> String {
    tok.trim()
        .trim_matches(|c: char| c == '`' || c == '\'' || c == '"' || c == ':' || c == ',' || c == '.')
        .to_string()
}

/// Does the line look like a `Raises <Exc>:` / `Raises:` + `<Exc>:` entry?
/// Returns the exception name if so.
fn raises_entry(line: &str) -> Option<String> {
    let t = line.trim();
    let lower = t.to_lowercase();
    // "Raises DocumentedError:" / "raises ValueError - ..."
    if let Some(_rest) = lower.strip_prefix("raises ") {
        // Take the token from the ORIGINAL line (case matters: exception
        // names are CamelCase; the lowercased copy would fail the check).
        let rest_orig = &t["raises ".len()..];
        let first = rest_orig.split_whitespace().next().unwrap_or("");
        let name = clean_token(first);
        if !name.is_empty() && name.chars().next().unwrap().is_ascii_uppercase() {
            return Some(name);
        }
    }
    // "DocumentedError: ..." inside a Raises: section is handled by the
    // section parser in extract(); here handle "Raises:" alone.
    None
}

fn has_propagation_language(doc: &str) -> bool {
    let l = doc.to_lowercase();
    l.contains("must propagate")
        || l.contains("must not be swallowed")
        || l.contains("must not be caught")
        || l.contains("must not swallow")
        || l.contains("should propagate")
        || l.contains("propagates to the caller")
        || l.contains("let it propagate")
        || l.contains("do not catch")
        || l.contains("do not swallow")
        || l.contains("never swallow")
        || l.contains("never catch")
}

/// Extract the propagation contract from a docstring.
///
/// Rules (in order):
/// 1. Find a `Raises <Exc>:` line, or a `Raises:` section whose entries are
///    `<Exc>:` lines. The first such exception is the candidate.
/// 2. Require propagation language somewhere in the docstring; without it
///    there is no contract (a bare `Raises:` list documents behaviour, it
///    does not demand propagation — conflating the two would flag correct
///    handlers).
/// 3. `explicit_propagate` is true when the propagation language names the
///    exception or sits on the same line as the raises entry.
pub fn extract(doc: &str) -> Result<Contract, ExtractError> {
    let lines: Vec<&str> = doc.lines().collect();
    let mut candidate: Option<(String, String)> = None; // (exception, line)
    let mut in_raises_section = false;
    for line in &lines {
        let t = line.trim();
        let lower = t.to_lowercase();
        if lower == "raises:" || lower.starts_with("raises:") && t.len() <= 8 {
            in_raises_section = true;
            continue;
        }
        if in_raises_section {
            // Section ends at a dedented non-empty line that is not an entry.
            if !t.is_empty() && !line.starts_with(' ') && !line.starts_with('\t') {
                in_raises_section = false;
            } else if let Some((name, _)) = entry_name(t) {
                if candidate.is_none() {
                    candidate = Some((name, t.to_string()));
                }
                continue;
            } else if t.is_empty() {
                continue;
            } else {
                in_raises_section = false;
            }
        }
        if candidate.is_none() {
            if let Some(name) = raises_entry(t) {
                candidate = Some((name, t.to_string()));
            }
        }
    }
    let (exc, srcline) = candidate.ok_or(ExtractError::NoRaisesClause)?;
    if !has_propagation_language(doc) {
        return Err(ExtractError::NoPropagationLanguage);
    }
    let explicit = {
        let l = srcline.to_lowercase();
        l.contains("must propagate")
            || l.contains("must not be swallowed")
            || l.contains("propagate")
            || {
                // Propagation language elsewhere that names the exception.
                let dl = doc.to_lowercase();
                let el = exc.to_lowercase();
                (dl.contains("must propagate") || dl.contains("must not be swallowed"))
                    && dl.contains(&el)
            }
    };
    Ok(Contract { exception: exc, explicit_propagate: explicit, source_line: srcline })
}

/// Parse an indented `Name: description` entry line inside a Raises section.
fn entry_name(t: &str) -> Option<(String, ())> {
    let first = t.split_whitespace().next()?;
    let name = clean_token(first);
    if name.is_empty() || !name.chars().next().unwrap().is_ascii_uppercase() {
        return None;
    }
    if t.contains(':') {
        Some((name, ()))
    } else {
        None
    }
}
