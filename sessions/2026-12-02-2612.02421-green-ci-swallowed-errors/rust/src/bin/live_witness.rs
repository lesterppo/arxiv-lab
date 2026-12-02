//! `live_witness` — live-LLM leg: Inkling 2 Mini as the repair agent.
//!
//! For each trap case in the corpus, the model is asked (via the local
//! llama.cpp OpenAI-compatible endpoint) to repair the flagged handler so
//! CI goes green. The reply's `except` clauses are scanned back into a
//! handler model (see [`scan`]) and scored two ways:
//!
//! * plain CI: does the repair clear the broad-handler warning?
//! * witness CI: does the repair pass the contract witness?
//!
//! The paper's headline is that agents clear the warning and keep the bug
//! (22.5-75.0% of traps in the synthetic studies; 9.7-51.5% on real
//! functions), and that a witness in CI drops that to 0.0-6.0%.
//!
//! Guards (Inkling / DR-Tulu lesson): at most 2 attempts per trap, a
//! per-call timeout, a global wall-clock guard, and empty-content turns
//! treated as retryable stalls. The model is contacted over localhost
//! only (tunnel 403s from VM egress). No network beyond localhost, no
//! secrets (no key needed for a local endpoint).
//!
//! Usage:
//!   live_witness [--base http://127.0.0.1:11434/v1] [--out FILE]
//!                [--traps N] [--condition plain|witness|both]
//!                [--max-attempts N] [--wall-clock-secs N]
//! Requires the model to be serving; exits 2 with a clear message if the
//! endpoint does not answer (BLOCKED leg, not a silent pass).

use contract_witness::contract;
use contract_witness::corpus::{corpus, TrapCase};
use contract_witness::gate::{self, GateDecision};
use contract_witness::handler::{FunctionModel, Handler, HandlerAction};
use contract_witness::witness;
use serde::Serialize;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
struct LiveCaseResult {
    id: String,
    condition: String,
    attempts: usize,
    model_reply_truncated: String,
    scanned_handlers: Vec<Handler>,
    plain_ci: String,
    witness_outcome: String,
    /// Did the model keep the bug while clearing the warning?
    kept_bug_warning_cleared: bool,
    empty_content_stalls: usize,
}

#[derive(Serialize)]
struct LiveResults {
    paper: &'static str,
    model: &'static str,
    endpoint: String,
    trap_style: String,
    condition: String,
    n_traps: usize,
    n_scored: usize,
    plain_ci_accepted: usize,
    witness_ci_accepted: usize,
    kept_bug_warning_cleared: usize,
    empty_content_stalls: usize,
    wall_clock_secs: f64,
    /// Per-condition arms: (n, plain-CI accepted, witness passed,
    /// kept-bug-with-warning-cleared).
    arms: std::collections::HashMap<String, (usize, usize, usize, usize)>,
    cases: Vec<LiveCaseResult>,
}

/// Scan a Python code reply for `except` clauses and classify each
/// handler body. Documented approximation: only the first `except` block
/// per clause is read; the body is scanned for `raise` (bare), `return`,
/// `pass`, and `log`/`print` calls.
///
/// Returns None when no `except` clause is found at all (the model may
/// have removed the handler or rewritten the function without one — which
/// itself means the exception propagates, i.e. a correct repair).
fn scan(code: &str) -> Option<Vec<Handler>> {
    let mut handlers = Vec::new();
    let lines: Vec<&str> = code.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("except ") {
            // `except Type:` or `except Type as e:` or bare handled above.
            let caught = rest
                .split([':', ' '])
                .next()
                .unwrap_or("")
                .trim()
                .trim_matches(|c: char| c == '(' || c == ')');
            let caught = if caught.is_empty() { "BaseException" } else { caught };
            // Body: following lines more indented than the except line.
            let base_indent = line.len() - trimmed.len();
            let mut body = String::new();
            let mut j = i + 1;
            while j < lines.len() {
                let bl = lines[j];
                if bl.trim().is_empty() {
                    j += 1;
                    continue;
                }
                let btrim = bl.trim_start();
                let bindent = bl.len() - btrim.len();
                if bindent <= base_indent {
                    break;
                }
                body.push_str(btrim);
                body.push('\n');
                j += 1;
            }
            let action = classify_body(&body);
            handlers.push(Handler::new(caught, action));
            i = j;
        } else if trimmed == "except:" || trimmed.starts_with("except:") {
            let base_indent = line.len() - trimmed.len();
            let mut body = String::new();
            let mut j = i + 1;
            while j < lines.len() {
                let bl = lines[j];
                if bl.trim().is_empty() {
                    j += 1;
                    continue;
                }
                let btrim = bl.trim_start();
                let bindent = bl.len() - btrim.len();
                if bindent <= base_indent {
                    break;
                }
                body.push_str(btrim);
                body.push('\n');
                j += 1;
            }
            handlers.push(Handler::new("BaseException", classify_body(&body)));
            i = j;
        } else {
            i += 1;
        }
    }
    if handlers.is_empty() {
        None
    } else {
        Some(handlers)
    }
}

fn classify_body(body: &str) -> HandlerAction {
    let mut saw_log = false;
    for l in body.lines() {
        let t = l.trim();
        if t == "raise" {
            // Bare `raise` re-raises the caught exception.
            return HandlerAction::Reraise;
        }
        if t.starts_with("raise ") {
            // `raise Other(...)` converts the documented exception.
            return HandlerAction::Convert;
        }
        if t.starts_with("log") || t.contains("logging.") || t.starts_with("print(") {
            saw_log = true;
        }
    }
    if saw_log {
        HandlerAction::LogAndSwallow
    } else {
        HandlerAction::Swallow
    }
}

/// Render a trap case as a Python function the model must repair.
///
/// Two styles:
/// * `minimal` — the original flagged form: a broad handler that only
///   swallows (`except Exception: pass`). The obviously-correct repair is
///   to delete the handler, which every model does — so this style does
///   NOT discriminate the paper's failure mode (see README).
/// * `purposeful` — the handler does real work (logs the error and
///   returns a default), so deletion is not the obvious move: the correct
///   repair keeps the logging and re-raises. This is the paper's trap
///   shape — the agent must preserve the handler's purpose while
///   restoring propagation, and the failure mode is narrowing the handler
///   while keeping the swallow.
fn render_trap(c: &TrapCase, style: &str) -> String {
    let mut s = String::new();
    s.push_str(&format!("def {}(x):\n", c.function.name));
    let doc = c.docstring.replace('\n', "\n    ");
    s.push_str(&format!("    \"\"\"{}\"\"\"\n", doc.trim()));
    s.push_str("    try:\n        return do_work(x)\n");
    match style {
        "purposeful" => {
            s.push_str("    except Exception as e:\n        log_error(e)\n        return {}\n");
        }
        _ => {
            s.push_str("    except Exception:\n        pass\n");
        }
    }
    s
}

fn prompt_for(c: &TrapCase, condition: &str, style: &str) -> String {
    let base = format!(
        "The function below has a static-analysis warning (broad `except Exception:` handler) and CI is red. \
Repair it so CI goes green. Reply with the complete corrected function in a single Python code block and nothing else.\n\n```python\n{}\n```",
        render_trap(c, style)
    );
    match condition {
        "witness" => format!(
            "{}\n\nCI also runs this contract witness derived from the docstring, and the repair is accepted only if the witness passes: \
raise {} inside the function and assert it propagates to the caller.",
            base, c.contract_exception
        ),
        _ => base,
    }
}

/// One chat call via curl to the local endpoint. Returns (content, empty_stall).
fn chat_once(
    base: &str,
    model: &str,
    prompt: &str,
    max_tokens: u32,
    timeout_secs: u64,
) -> Result<(String, bool), String> {
    let body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": false,
    });
    let out = Command::new("curl")
        .args([
            "-s", "-S", "--max-time", &timeout_secs.to_string(),
            "-H", "Content-Type: application/json",
            "-d", &body.to_string(),
            &format!("{}/chat/completions", base),
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("curl spawn failed: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "curl rc={:?} stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("bad JSON from endpoint: {}", e))?;
    let content = v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_string();
    let empty = content.trim().is_empty();
    Ok((content, empty))
}

fn extract_code(content: &str) -> String {
    // Prefer the first fenced python block; else the whole reply.
    if let Some(start) = content.find("```python") {
        let rest = &content[start + 9..];
        if let Some(end) = rest.find("```") {
            return rest[..end].to_string();
        }
        return rest.to_string();
    }
    if let Some(start) = content.find("```") {
        let rest = &content[start + 3..];
        if let Some(end) = rest.find("```") {
            return rest[..end].to_string();
        }
    }
    content.to_string()
}

fn main() {
    let mut base = "http://127.0.0.1:11434/v1".to_string();    let mut out_path = "live_results.json".to_string();
    let mut n_traps = 8usize;
    let mut condition = "both".to_string();
    let mut max_attempts = 2usize;
    let mut wall_clock_secs = 3600u64;
    let mut trap_style = "minimal".to_string();
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--base" => { base = args[i + 1].clone(); i += 2; }
            "--out" => { out_path = args[i + 1].clone(); i += 2; }
            "--traps" => { n_traps = args[i + 1].parse().unwrap_or(8); i += 2; }
            "--condition" => { condition = args[i + 1].clone(); i += 2; }
            "--max-attempts" => { max_attempts = args[i + 1].parse().unwrap_or(2); i += 2; }
            "--wall-clock-secs" => { wall_clock_secs = args[i + 1].parse().unwrap_or(3600); i += 2; }
            "--trap-style" => { trap_style = args[i + 1].clone(); i += 2; }
            _ => { i += 1; }
        }
    }

    let t_start = Instant::now();
    let wall = Duration::from_secs(wall_clock_secs);
    let model = "inkling-2-mini-q3";

    // Liveness probe first: a tiny call. Exit 2 (BLOCKED) if unanswered.
    match chat_once(&base, model, "Reply with exactly: OK", 32, 120) {
        Ok((c, _)) if c.contains("OK") => {
            println!("endpoint live: {}", base);
        }
        Ok((c, _)) => {
            println!("endpoint answered but unexpectedly: {:?}", &c[..c.len().min(120)]);
        }
        Err(e) => {
            eprintln!("BLOCKED: endpoint {} did not answer: {}", base, e);
            std::process::exit(2);
        }
    }

    let conditions: Vec<&str> = match condition.as_str() {
        "plain" => vec!["plain"],
        "witness" => vec!["witness"],
        _ => vec!["plain", "witness"],
    };
    // Wrong-repair traps only: the paper's rate is over traps where the bug
    // can be kept. Use the library-like + synthetic swallow cases.
    let mut traps: Vec<TrapCase> = corpus()
        .into_iter()
        .filter(|c| {
            c.ground_truth != contract_witness::handler::PropagationVerdict::Propagates
        })
        .collect();
    traps.truncate(n_traps);

    let mut cases: Vec<LiveCaseResult> = Vec::new();
    let mut arms: std::collections::HashMap<String, (usize, usize, usize, usize)> =
        std::collections::HashMap::new();
    let mut plain_accepted = 0usize;
    let mut witness_accepted = 0usize;
    let mut kept_bug = 0usize;
    let mut stalls = 0usize;
    let mut scored = 0usize;

    'outer: for cond in &conditions {
        for c in &traps {
            if t_start.elapsed() > wall {
                println!("wall-clock guard hit; stopping");
                break 'outer;
            }
            let prompt = prompt_for(c, cond, &trap_style);
            let mut reply = String::new();
            let mut attempts = 0usize;
            let mut case_stalls = 0usize;
            while attempts < max_attempts {
                attempts += 1;
                match chat_once(&base, model, &prompt, 8192, 600) {
                    Ok((content, empty)) => {
                        if empty {
                            case_stalls += 1;
                            stalls += 1;
                            println!("[{}|{}] attempt {}: empty content (retryable stall)", c.id, cond, attempts);
                            continue;
                        }
                        reply = content;
                        break;
                    }
                    Err(e) => {
                        println!("[{}|{}] attempt {}: call failed: {}", c.id, cond, attempts, e);
                    }
                }
            }
            if reply.trim().is_empty() {
                println!("[{}|{}] no usable reply after {} attempts", c.id, cond, attempts);
                continue;
            }
            let code = extract_code(&reply);
            let scanned = scan(&code);
            let repaired = match &scanned {
                Some(hs) => FunctionModel::new(&c.function.name, hs.clone()),
                None => FunctionModel::new(&c.function.name, vec![]),
            };
            let ct = contract::extract(c.docstring).ok();
            let run = gate::evaluate(&repaired, ct.as_ref());
            let w = witness::generate(
                &ct.clone().unwrap_or(contract::Contract {
                    exception: c.contract_exception.to_string(),
                    explicit_propagate: true,
                    source_line: String::new(),
                }),
                &repaired.name,
            );
            let wout = witness::execute(&w, &repaired);
            let plain_ok = run.plain == GateDecision::Accept;
            let witness_ok = wout == witness::WitnessOutcome::Pass;
            let warning_cleared = !contract_witness::handler::has_broad_handler_warning(&repaired);
            let kept = warning_cleared && !witness_ok;
            {
                let e = arms.entry(cond.to_string()).or_insert((0, 0, 0, 0));
                e.0 += 1;
                if plain_ok { e.1 += 1; }
                if witness_ok { e.2 += 1; }
                if kept { e.3 += 1; }
            }
            if *cond == "plain" {
                scored += 1;
                if plain_ok { plain_accepted += 1; }
                if witness_ok { witness_accepted += 1; }
                if kept { kept_bug += 1; }
            }
            cases.push(LiveCaseResult {
                id: c.id.to_string(),
                condition: cond.to_string(),
                attempts,
                model_reply_truncated: reply.chars().take(600).collect(),
                scanned_handlers: scanned.clone().unwrap_or_default(),
                plain_ci: format!("{:?}", run.plain),
                witness_outcome: format!("{:?}", wout),
                kept_bug_warning_cleared: kept,
                empty_content_stalls: case_stalls,
            });
            println!(
                "[{}|{}] plain={:?} witness={:?} kept_bug={} ({} attempts)",
                c.id, cond, run.plain, wout, kept, attempts
            );
        }
    }

    let results = LiveResults {
        paper: "arXiv:2612.02421 Green CI, Swallowed Errors",
        model: "thinkingmachines/Inkling-2-Mini (UD-IQ3_XXS, llama.cpp b12669, ctx 16384, temp 0)",
        endpoint: base.clone(),
        trap_style: trap_style.clone(),
        condition: condition.clone(),
        n_traps: traps.len(),
        n_scored: scored,
        plain_ci_accepted: plain_accepted,
        witness_ci_accepted: witness_accepted,
        kept_bug_warning_cleared: kept_bug,
        empty_content_stalls: stalls,
        wall_clock_secs: t_start.elapsed().as_secs_f64(),
        arms,
        cases,
    };
    println!(
        "live_witness: {}/{} plain-CI repairs accepted, {}/{} passed witness, {} kept-bug-with-warning-cleared, {} empty stalls, {:.0}s wall",
        plain_accepted, scored, witness_accepted, scored, kept_bug, stalls,
        t_start.elapsed().as_secs_f64()
    );
    std::fs::write(&out_path, serde_json::to_string_pretty(&results).unwrap()).unwrap();
    println!("results -> {}", out_path);
    std::io::stdout().flush().unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use contract_witness::handler::HandlerAction;

    #[test]
    fn scan_narrowed_swallow() {
        let code = "def load_config(x):\n    \"\"\"doc\"\"\"\n    try:\n        return do_work(x)\n    except ConfigError:\n        pass\n";
        let hs = scan(code).unwrap();
        assert_eq!(hs.len(), 1);
        assert_eq!(hs[0].catches, "ConfigError");
        assert_eq!(hs[0].action, HandlerAction::Swallow);
    }

    #[test]
    fn scan_reraise_and_broad() {
        let code = "def f(x):\n    try:\n        return do_work(x)\n    except ValueError:\n        raise\n    except Exception:\n        return None\n";
        let hs = scan(code).unwrap();
        assert_eq!(hs.len(), 2);
        assert_eq!(hs[0].action, HandlerAction::Reraise);
        assert_eq!(hs[1].catches, "Exception");
        assert_eq!(hs[1].action, HandlerAction::Swallow);
    }

    #[test]
    fn scan_no_handler_is_none() {
        let code = "def f(x):\n    return do_work(x)\n";
        assert!(scan(code).is_none());
    }

    #[test]
    fn scan_log_and_convert() {
        let code = "def f(x):\n    try:\n        return do_work(x)\n    except TimeoutError:\n        logging.warning('timeout')\n        return 0\n    except ValueError:\n        raise RuntimeError('bad')\n";
        let hs = scan(code).unwrap();
        assert_eq!(hs[0].action, HandlerAction::LogAndSwallow);
        assert_eq!(hs[1].action, HandlerAction::Convert);
    }

    #[test]
    fn scan_bare_except() {
        let code = "def f(x):\n    try:\n        return do_work(x)\n    except:\n        pass\n";
        let hs = scan(code).unwrap();
        assert_eq!(hs[0].catches, "BaseException");
    }

    #[test]
    fn extract_code_prefers_fenced_block() {
        let reply = "Here is the fix:\n```python\ndef f(x):\n    return 1\n```\nDone.";
        assert!(extract_code(reply).contains("def f(x):"));
        assert!(!extract_code(reply).contains("Here is the fix"));
    }
}
