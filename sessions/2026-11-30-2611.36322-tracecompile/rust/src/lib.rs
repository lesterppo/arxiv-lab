//! Rust port of the tracecompile mechanism (arXiv 2611.36322).
//!
//! Mirrors `src/arxiv_lab/agent/tracecompile.py`:
//! a deterministic calendar/messaging world, trace alignment, argument
//! -derivation inference, compilation of successful agent traces into
//! typed workflows (EXECUTE / DECIDE / GENERATE), and an engine that
//! runs a compiled workflow on a new task instance, calling the model
//! only for DECIDE / GENERATE nodes.
//!
//! Deliberate divergences from Python (see rust/README.md):
//! * No numpy (the Python module is stdlib-only too); no dynamic typing:
//!   values are the `Value` enum, bindings the `Binding` enum.
//! * `Engine::run` stops at the first failing node (Python continues
//!   appending results and reports ok=false at the end); the returned
//!   `ok` and `model_calls` are identical either way, and the step log
//!   of a failed run is a prefix of Python's.
//! * GENERATE prompts are built from `task_text` when given, else from
//!   family + parameters, exactly as in Python.

use std::collections::HashMap;
use std::fmt;

// ---------------------------------------------------------------------------
// Values (Python's dynamic JSON-ish values, typed)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Str(String),
    Int(i64),
    Bool(bool),
    List(Vec<Value>),
    Map(Vec<(String, Value)>),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            _ => None,
        }
    }
    /// Compact canonical rendering, used in parity signatures.
    pub fn canon(&self) -> String {
        match self {
            Value::Str(s) => format!("\"{}\"", s),
            Value::Int(i) => i.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::List(v) => {
                let inner: Vec<String> = v.iter().map(|x| x.canon()).collect();
                format!("[{}]", inner.join(","))
            }
            Value::Map(m) => {
                let inner: Vec<String> = m
                    .iter()
                    .map(|(k, v)| format!("{}:{}", k, v.canon()))
                    .collect();
                format!("{{{}}}", inner.join(","))
            }
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.canon())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum PathSeg {
    Key(String),
    Idx(usize),
}

/// Owned path lookup.
pub fn get_path_owned(obj: &Value, path: &[PathSeg]) -> Option<Value> {
    let mut cur = obj.clone();
    for seg in path {
        cur = match (&cur, seg) {
            (Value::Map(m), PathSeg::Key(k)) => {
                m.iter().find(|(kk, _)| kk == k)?.1.clone()
            }
            (Value::List(l), PathSeg::Idx(i)) => l.get(*i)?.clone(),
            _ => return None,
        };
    }
    Some(cur)
}

// ---------------------------------------------------------------------------
// Time helpers
// ---------------------------------------------------------------------------

pub fn time_to_min(t: &str) -> Result<i64, String> {
    let t = t.trim();
    let mut parts = t.split(':');
    let h: i64 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("bad time {:?}", t))?;
    let m: i64 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("bad time {:?}", t))?;
    if !(0..24).contains(&h) || !(0..60).contains(&m) {
        return Err(format!("bad time {:?}", t));
    }
    Ok(h * 60 + m)
}

pub fn min_to_time(mins: i64) -> String {
    let mins = ((mins % (24 * 60)) + 24 * 60) % (24 * 60);
    format!("{:02}:{:02}", mins / 60, mins % 60)
}

pub fn add_minutes(t: &str, delta: i64) -> Result<String, String> {
    Ok(min_to_time(time_to_min(t)? + delta))
}

pub fn is_time(v: &Value) -> bool {
    match v {
        Value::Str(s) => time_to_min(s).is_ok(),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// World
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub id: String,
    pub title: String,
    pub day: String,
    pub start: String,
    pub duration_min: i64,
    pub participants: Vec<String>,
    pub kind: String,
}

impl Event {
    pub fn end(&self) -> String {
        min_to_time(time_to_min(&self.start).unwrap_or(0) + self.duration_min)
    }
    pub fn to_value(&self) -> Value {
        Value::Map(vec![
            ("id".into(), Value::Str(self.id.clone())),
            ("title".into(), Value::Str(self.title.clone())),
            ("day".into(), Value::Str(self.day.clone())),
            ("start".into(), Value::Str(self.start.clone())),
            ("end".into(), Value::Str(self.end())),
            (
                "duration_min".into(),
                Value::Int(self.duration_min),
            ),
            (
                "participants".into(),
                Value::List(
                    self.participants
                        .iter()
                        .map(|p| Value::Str(p.clone()))
                        .collect(),
                ),
            ),
            ("kind".into(), Value::Str(self.kind.clone())),
        ])
    }
}

#[derive(Clone, Debug)]
pub struct World {
    pub events: Vec<Event>,
    pub contacts: HashMap<String, String>, // name -> phone
    pub messages: Vec<(String, String)>,   // (to, text)
}

impl World {
    pub fn new(events: Vec<Event>, contacts: HashMap<String, String>) -> Self {
        World {
            events,
            contacts,
            messages: Vec::new(),
        }
    }

    pub fn list_events(&self, day: &str) -> Value {
        let mut evs: Vec<&Event> = self
            .events
            .iter()
            .filter(|e| e.day == day)
            .collect();
        evs.sort_by(|a, b| (a.day.clone(), a.start.clone()).cmp(&(b.day.clone(), b.start.clone())));
        Value::List(evs.iter().map(|e| e.to_value()).collect())
    }

    pub fn find_free_slots(
        &self,
        day: &str,
        after: &str,
        duration_min: i64,
        n: i64,
    ) -> Value {
        let busy: Vec<(i64, i64)> = self
            .events
            .iter()
            .filter(|e| e.day == day)
            .map(|e| {
                (
                    time_to_min(&e.start).unwrap_or(0),
                    time_to_min(&e.end()).unwrap_or(0),
                )
            })
            .collect();
        let mut out = Vec::new();
        let mut t = time_to_min(after).unwrap_or(0);
        t = ((t + 29) / 30) * 30;
        while t + duration_min <= 22 * 60 && (out.len() as i64) < n {
            if busy
                .iter()
                .all(|(b0, b1)| t + duration_min <= *b0 || t >= *b1)
            {
                out.push(Value::Str(min_to_time(t)));
            }
            t += 30;
        }
        Value::List(out)
    }

    pub fn move_event(&mut self, event_id: &str, new_start: &str) -> Value {
        match self.events.iter_mut().find(|e| e.id == event_id) {
            Some(e) => {
                e.start = new_start.to_string();
                Value::Map(vec![
                    ("ok".into(), Value::Bool(true)),
                    ("event".into(), e.to_value()),
                ])
            }
            None => Value::Map(vec![
                ("ok".into(), Value::Bool(false)),
                (
                    "error".into(),
                    Value::Str(format!("no event {}", event_id)),
                ),
            ]),
        }
    }

    pub fn create_event(
        &mut self,
        title: &str,
        day: &str,
        start: &str,
        duration_min: i64,
        participants: Vec<String>,
    ) -> Value {
        let eid = format!("ev{:03}", self.events.len() + 1);
        let e = Event {
            id: eid.clone(),
            title: title.to_string(),
            day: day.to_string(),
            start: start.to_string(),
            duration_min,
            participants,
            kind: "meeting".into(),
        };
        self.events.push(e.clone());
        Value::Map(vec![
            ("ok".into(), Value::Bool(true)),
            ("event".into(), e.to_value()),
        ])
    }

    pub fn send_message(&mut self, recipient: &str, text: &str) -> Value {
        self.messages
            .push((recipient.to_string(), text.to_string()));
        Value::Map(vec![
            ("ok".into(), Value::Bool(true)),
            ("sent_to".into(), Value::Str(recipient.to_string())),
        ])
    }

    pub fn get_contact(&self, name: &str) -> Value {
        match self.contacts.get(name) {
            Some(phone) => Value::Map(vec![
                ("ok".into(), Value::Bool(true)),
                (
                    "contact".into(),
                    Value::Map(vec![
                        ("name".into(), Value::Str(name.to_string())),
                        ("phone".into(), Value::Str(phone.clone())),
                    ]),
                ),
            ]),
            None => Value::Map(vec![
                ("ok".into(), Value::Bool(false)),
                (
                    "error".into(),
                    Value::Str(format!("no contact {}", name)),
                ),
            ]),
        }
    }

    /// Generic dispatch (what the engine / agent call).
    pub fn call(&mut self, tool: &str, args: &HashMap<String, Value>) -> Result<Value, String> {
        let get_str = |k: &str| -> Result<String, String> {
            args.get(k)
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .ok_or_else(|| format!("missing/invalid arg {:?}", k))
        };
        let get_int = |k: &str| -> Result<i64, String> {
            args.get(k)
                .and_then(|v| v.as_int())
                .ok_or_else(|| format!("missing/invalid arg {:?}", k))
        };
        match tool {
            "list_events" => Ok(self.list_events(&get_str("day")?)),
            "find_free_slots" => Ok(self.find_free_slots(
                &get_str("day")?,
                &get_str("after")?,
                get_int("duration_min")?,
                args.get("n").and_then(|v| v.as_int()).unwrap_or(5),
            )),
            "move_event" => Ok(self.move_event(&get_str("event_id")?, &get_str("new_start")?)),
            "create_event" => {
                let parts = match args.get("participants") {
                    Some(Value::List(l)) => l
                        .iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect(),
                    _ => Vec::new(),
                };
                Ok(self.create_event(
                    &get_str("title")?,
                    &get_str("day")?,
                    &get_str("start")?,
                    args.get("duration_min").and_then(|v| v.as_int()).unwrap_or(60),
                    parts,
                ))
            }
            "send_message" => Ok(self.send_message(&get_str("recipient")?, &get_str("text")?)),
            "get_contact" => Ok(self.get_contact(&get_str("name")?)),
            other => Err(format!("unknown tool {:?}", other)),
        }
    }
}

pub const TOOLS: [&str; 6] = [
    "list_events",
    "find_free_slots",
    "move_event",
    "create_event",
    "send_message",
    "get_contact",
];

// ---------------------------------------------------------------------------
// Traces
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ToolStep {
    pub tool: String,
    pub args: HashMap<String, Value>,
    pub result: Option<Value>,
}

#[derive(Clone, Debug)]
pub struct Trace {
    pub family: String,
    pub params: HashMap<String, Value>,
    pub steps: Vec<ToolStep>,
    pub success: bool,
}

impl Trace {
    pub fn skeleton(&self) -> Vec<String> {
        self.steps.iter().map(|s| s.tool.clone()).collect()
    }
}

// ---------------------------------------------------------------------------
// Bindings
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum Binding {
    Const(Value),
    Param(String),
    ParamTimeAdd(String, i64),
    ParamTimeAddParam(String, String),
    ResultField(usize, Vec<PathSeg>),
    FirstOf(usize),
    Decide(usize),
    Generate,
    Unknown,
}

impl Binding {
    /// Canonical rendering, used in parity signatures.
    pub fn canon(&self) -> String {
        match self {
            Binding::Const(v) => format!("const:{}", v.canon()),
            Binding::Param(p) => format!("param:{}", p),
            Binding::ParamTimeAdd(p, d) => format!("param_time_add:{}:{}", p, d),
            Binding::ParamTimeAddParam(p, d) => {
                format!("param_time_add_param:{}:{}", p, d)
            }
            Binding::ResultField(j, path) => {
                let segs: Vec<String> = path
                    .iter()
                    .map(|s| match s {
                        PathSeg::Key(k) => k.clone(),
                        PathSeg::Idx(i) => format!("[{}]", i),
                    })
                    .collect();
                format!("result_field:{}:{}", j, segs.join("."))
            }
            Binding::FirstOf(j) => format!("first_of:{}", j),
            Binding::Decide(j) => format!("decide:{}", j),
            Binding::Generate => "generate".to_string(),
            Binding::Unknown => "unknown".to_string(),
        }
    }
}

fn leaf_paths(obj: &Value, path: &mut Vec<PathSeg>, out: &mut Vec<Vec<PathSeg>>) {
    match obj {
        Value::Map(m) => {
            for (k, v) in m {
                path.push(PathSeg::Key(k.clone()));
                leaf_paths(v, path, out);
                path.pop();
            }
        }
        Value::List(l) => {
            if let Some(first) = l.first() {
                path.push(PathSeg::Idx(0));
                leaf_paths(first, path, out);
                path.pop();
            }
        }
        _ => out.push(path.clone()),
    }
}

fn result_lists(step: &ToolStep) -> Vec<Vec<Value>> {
    match &step.result {
        Some(Value::List(l)) if !l.is_empty() => vec![l.clone()],
        Some(Value::Map(m)) => m
            .iter()
            .filter_map(|(_, v)| match v {
                Value::List(l) if !l.is_empty() => Some(l.clone()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

pub fn infer_binding(
    values: &[Value],
    traces: &[Trace],
    step_idx: usize,
) -> Binding {
    // 1. constant across traces
    if values.iter().all(|v| *v == values[0]) {
        return Binding::Const(values[0].clone());
    }
    // 2. equals a task parameter in every trace
    for pname in traces[0].params.keys() {
        if values
            .iter()
            .zip(traces.iter())
            .all(|(v, t)| t.params.get(pname) == Some(v))
        {
            return Binding::Param(pname.clone());
        }
    }
    // 3. time arithmetic on a task parameter
    if values.iter().all(|v| is_time(v)) {
        for (pname, pval) in &traces[0].params {
            if !is_time(pval) {
                continue;
            }
            let deltas: Vec<i64> = values
                .iter()
                .zip(traces.iter())
                .map(|(v, t)| {
                    time_to_min(v.as_str().unwrap()).unwrap()
                        - time_to_min(t.params[pname].as_str().unwrap()).unwrap()
                })
                .collect();
            if deltas.iter().all(|d| *d == deltas[0]) {
                return Binding::ParamTimeAdd(pname.clone(), deltas[0]);
            }
        }
        // delta itself a task parameter
        for (pname, pval) in &traces[0].params {
            if !is_time(pval) {
                continue;
            }
            for (dname, dval) in &traces[0].params {
                if let Value::Int(_) = dval {
                    let ok = values.iter().zip(traces.iter()).all(|(v, t)| {
                        time_to_min(v.as_str().unwrap()).unwrap()
                            == time_to_min(t.params[pname].as_str().unwrap())
                                .unwrap()
                                + t.params[dname].as_int().unwrap()
                    });
                    if ok {
                        return Binding::ParamTimeAddParam(
                            pname.clone(),
                            dname.clone(),
                        );
                    }
                }
            }
        }
    }
    // 4. field of a prior step's result
    for j in 0..step_idx {
        if let Some(r0) = &traces[0].steps[j].result {
            let mut paths = Vec::new();
            leaf_paths(r0, &mut Vec::new(), &mut paths);
            for path in paths {
                let ok = values.iter().zip(traces.iter()).all(|(v, t)| {
                    t.steps[j]
                        .result
                        .as_ref()
                        .and_then(|r| get_path_owned(r, &path))
                        .as_ref()
                        == Some(v)
                });
                if ok {
                    return Binding::ResultField(j, path);
                }
            }
        }
    }
    // 5. first element of a prior list result
    for j in 0..step_idx {
        let ok = values.iter().zip(traces.iter()).all(|(v, t)| {
            match &t.steps[j].result {
                Some(Value::List(l)) => l.first() == Some(v),
                _ => false,
            }
        });
        if ok {
            return Binding::FirstOf(j);
        }
    }
    // 6. bounded choice among candidates a prior step listed
    for j in 0..step_idx {
        let mut all_in = true;
        for (v, t) in values.iter().zip(traces.iter()) {
            let cands: Vec<Value> = result_lists(&t.steps[j]).into_iter().flatten().collect();
            if !cands.contains(v) {
                all_in = false;
                break;
            }
        }
        if all_in {
            return Binding::Decide(j);
        }
    }
    // 7. free text (multi-word strings only — see Python docstring)
    if values.iter().all(|v| match v {
        Value::Str(s) => s.contains(' '),
        _ => false,
    }) {
        return Binding::Generate;
    }
    Binding::Unknown
}

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Node {
    pub kind: String, // EXECUTE | DECIDE | GENERATE
    pub tool: String,
    pub bindings: Vec<(String, Binding)>,
}

impl Node {
    pub fn canon(&self) -> String {
        let b: Vec<String> = self
            .bindings
            .iter()
            .map(|(k, v)| format!("{}={}", k, v.canon()))
            .collect();
        format!("{}:{}:{}", self.kind, self.tool, b.join(";"))
    }
}

#[derive(Clone, Debug)]
pub struct Workflow {
    pub family: String,
    pub nodes: Vec<Node>,
    pub source_traces: usize,
}

impl Workflow {
    pub fn model_calls_per_run(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| n.kind == "DECIDE" || n.kind == "GENERATE")
            .count()
    }
    pub fn canon(&self) -> String {
        self.nodes
            .iter()
            .map(|n| n.canon())
            .collect::<Vec<_>>()
            .join("|")
    }
}

pub fn compile_traces(traces: &[Trace]) -> Result<Workflow, String> {
    if traces.is_empty() {
        return Err("no traces to compile".into());
    }
    if traces.iter().any(|t| !t.success) {
        return Err("a trace failed — compile from successful traces only".into());
    }
    let skel = traces[0].skeleton();
    if traces.iter().any(|t| t.skeleton() != skel) {
        return Err(format!(
            "mismatched skeletons: {:?}",
            traces.iter().map(|t| t.skeleton()).collect::<Vec<_>>()
        ));
    }
    let family = traces[0].family.clone();
    if traces.iter().any(|t| t.family != family) {
        return Err("traces span multiple families".into());
    }
    let mut nodes = Vec::new();
    for (i, tool) in skel.iter().enumerate() {
        // argument names in first-seen order (HashMap order is random, so
        // sort for determinism)
        let mut arg_names: Vec<String> =
            traces[0].steps[i].args.keys().cloned().collect();
        arg_names.sort();
        let mut bindings = Vec::new();
        let mut kind = "EXECUTE".to_string();
        for name in arg_names {
            let values: Vec<Value> = traces
                .iter()
                .map(|t| t.steps[i].args[&name].clone())
                .collect();
            let b = infer_binding(&values, traces, i);
            if b == Binding::Unknown {
                return Err(format!(
                    "step {} ({}) arg {:?}: no derivation found across values {:?}",
                    i, tool, name, values
                ));
            }
            if b.clone().canon().starts_with("decide") {
                kind = "DECIDE".to_string();
            } else if b == Binding::Generate {
                kind = "GENERATE".to_string();
            }
            bindings.push((name, b));
        }
        nodes.push(Node {
            kind,
            tool: tool.clone(),
            bindings,
        });
    }
    Ok(Workflow {
        family,
        nodes,
        source_traces: traces.len(),
    })
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

pub fn resolve_binding(
    binding: &Binding,
    params: &HashMap<String, Value>,
    prior_results: &[Option<Value>],
) -> Result<Value, String> {
    match binding {
        Binding::Const(v) => Ok(v.clone()),
        Binding::Param(p) => params
            .get(p)
            .cloned()
            .ok_or_else(|| format!("missing param {:?}", p)),
        Binding::ParamTimeAdd(p, d) => {
            let base = params
                .get(p)
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("missing time param {:?}", p))?;
            Ok(Value::Str(add_minutes(base, *d)?))
        }
        Binding::ParamTimeAddParam(p, d) => {
            let base = params
                .get(p)
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("missing time param {:?}", p))?;
            let delta = params
                .get(d)
                .and_then(|v| v.as_int())
                .ok_or_else(|| format!("missing delta param {:?}", d))?;
            Ok(Value::Str(add_minutes(base, delta)?))
        }
        Binding::ResultField(j, path) => prior_results
            .get(*j)
            .and_then(|r| r.as_ref())
            .and_then(|r| get_path_owned(r, path))
            .ok_or_else(|| "result_field: no such path".to_string()),
        Binding::FirstOf(j) => match prior_results.get(*j).and_then(|r| r.as_ref()) {
            Some(Value::List(l)) => l
                .first()
                .cloned()
                .ok_or_else(|| "first_of: empty list".to_string()),
            _ => Err("first_of: prior result is not a list".to_string()),
        },
        other => Err(format!(
            "binding {:?} is not directly resolvable (DECIDE/GENERATE need a model call)",
            other.canon()
        )),
    }
}

pub struct EngineOutcome {
    pub ok: bool,
    pub model_calls: usize,
    pub log: Vec<(String, HashMap<String, Value>, Value)>,
}

pub struct Engine<'a> {
    pub workflow: &'a Workflow,
    pub world: &'a mut World,
    pub decide_fn: Box<dyn Fn(&[Value], &HashMap<String, Value>) -> Result<Value, String> + 'a>,
    pub generate_fn: Box<dyn Fn(&str) -> Result<Value, String> + 'a>,
    pub task_text: Option<String>,
    pub model_calls: usize,
}

impl<'a> Engine<'a> {
    pub fn run(
        &mut self,
        params: &HashMap<String, Value>,
    ) -> EngineOutcome {
        let mut prior_results: Vec<Option<Value>> = Vec::new();
        let mut log = Vec::new();
        for (idx, node) in self.workflow.nodes.iter().enumerate() {
            let mut args: HashMap<String, Value> = HashMap::new();
            let step_result: Result<Value, String> = (|| {
                for (name, b) in &node.bindings {
                    match b {
                        Binding::Decide(j) => {
                            let src = prior_results
                                .get(*j)
                                .and_then(|r| r.clone())
                                .ok_or_else(|| "DECIDE: no prior result".to_string())?;
                            let cands: Vec<Value> = match &src {
                                Value::List(l) => l.clone(),
                                Value::Map(m) => m
                                    .iter()
                                    .find_map(|(_, v)| match v {
                                        Value::List(l) if !l.is_empty() => {
                                            Some(l.clone())
                                        }
                                        _ => None,
                                    })
                                    .ok_or_else(|| {
                                        "DECIDE: no candidate list in prior result"
                                            .to_string()
                                    })?,
                                _ => {
                                    return Err(
                                        "DECIDE: prior result is not a list"
                                            .to_string(),
                                    )
                                }
                            };
                            let mut ctx: HashMap<String, Value> =
                                HashMap::new();
                            ctx.insert(
                                "family".into(),
                                Value::Str(self.workflow.family.clone()),
                            );
                            ctx.insert(
                                "step".into(),
                                Value::Int(idx as i64),
                            );
                            ctx.insert(
                                "tool".into(),
                                Value::Str(node.tool.clone()),
                            );
                            ctx.insert(
                                "arg".into(),
                                Value::Str(name.clone()),
                            );
                            self.model_calls += 1;
                            let chosen = (self.decide_fn)(&cands, &ctx)?;
                            args.insert(name.clone(), chosen);
                        }
                        Binding::Generate => {
                            let prompt = match &self.task_text {
                                Some(tt) => format!(
                                    "{}\nWrite the {} for a {} call.",
                                    tt, name, node.tool
                                ),
                                None => format!(
                                    "Task {} with parameters {:?}: produce the {} for a {} call.",
                                    self.workflow.family, params, name, node.tool
                                ),
                            };
                            self.model_calls += 1;
                            let text = (self.generate_fn)(&prompt)?;
                            args.insert(name.clone(), text);
                        }
                        _ => {
                            let v =
                                resolve_binding(b, params, &prior_results)?;
                            args.insert(name.clone(), v);
                        }
                    }
                }
                self.world.call(&node.tool, &args)
            })();
            match step_result {
                Ok(result) => {
                    log.push((node.tool.clone(), args.clone(), result.clone()));
                    prior_results.push(Some(result));
                }
                Err(e) => {
                    let err = Value::Map(vec![
                        ("ok".into(), Value::Bool(false)),
                        ("error".into(), Value::Str(e)),
                    ]);
                    log.push((node.tool.clone(), args, err.clone()));
                    return EngineOutcome {
                        ok: false,
                        model_calls: self.model_calls,
                        log,
                    };
                }
            }
        }
        let ok = prior_results.iter().all(|r| match r {
            Some(Value::Map(m)) => m
                .iter()
                .find(|(k, _)| k == "ok")
                .map(|(_, v)| *v != Value::Bool(false))
                .unwrap_or(true),
            _ => true,
        });
        EngineOutcome {
            ok,
            model_calls: self.model_calls,
            log,
        }
    }
}

// ---------------------------------------------------------------------------
// Cost accounting
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct RunRecord {
    pub success: bool,
    pub model_calls: usize,
    pub tokens: usize,
    pub seconds: f64,
}

pub fn summarize_runs(runs: &[RunRecord]) -> Option<(usize, f64, f64, f64, f64)> {
    let n = runs.len();
    if n == 0 {
        return None;
    }
    let succ = runs.iter().filter(|r| r.success).count() as f64 / n as f64;
    let mc = runs.iter().map(|r| r.model_calls as f64).sum::<f64>() / n as f64;
    let tk = runs.iter().map(|r| r.tokens as f64).sum::<f64>() / n as f64;
    let sec = runs.iter().map(|r| r.seconds).sum::<f64>() / n as f64;
    Some((n, succ, mc, tk, sec))
}

// ---------------------------------------------------------------------------
// Unit tests (run with `cargo test`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn v_str(s: &str) -> Value {
        Value::Str(s.to_string())
    }
    fn v_int(i: i64) -> Value {
        Value::Int(i)
    }

    #[test]
    fn time_helpers() {
        assert_eq!(time_to_min("07:00").unwrap(), 420);
        assert_eq!(add_minutes("07:00", 30).unwrap(), "07:30");
        assert_eq!(add_minutes("23:50", 30).unwrap(), "00:20");
        assert_eq!(min_to_time(0), "00:00");
        assert!(time_to_min("25:00").is_err());
        assert!(time_to_min("nope").is_err());
    }

    #[test]
    fn world_free_slots_and_move() {
        let mut w = World::new(
            vec![
                Event {
                    id: "ev001".into(),
                    title: "Standup".into(),
                    day: "2026-12-01".into(),
                    start: "09:00".into(),
                    duration_min: 30,
                    participants: vec![],
                    kind: "meeting".into(),
                },
                Event {
                    id: "ev002".into(),
                    title: "Review".into(),
                    day: "2026-12-01".into(),
                    start: "10:30".into(),
                    duration_min: 60,
                    participants: vec![],
                    kind: "meeting".into(),
                },
            ],
            HashMap::new(),
        );
        let slots = w.find_free_slots("2026-12-01", "09:00", 60, 5);
        // 09:30-10:30 free; 10:00/10:30/11:00 overlap the 10:30-11:30
        // review; 11:30, 12:00, 12:30, 13:00 free.
        assert_eq!(
            slots,
            Value::List(vec![
                v_str("09:30"),
                v_str("11:30"),
                v_str("12:00"),
                v_str("12:30"),
                v_str("13:00")
            ])
        );
        let r = w.move_event("ev001", "11:00");
        assert_eq!(r, Value::Map(vec![
            ("ok".into(), Value::Bool(true)),
            ("event".into(), w.events[0].to_value()),
        ]));
        assert_eq!(w.events[0].start, "11:00");
        assert!(matches!(w.move_event("nope", "11:00"),
                         Value::Map(_)));
    }

    #[test]
    fn binding_forms() {
        // const
        let traces = vec![Trace {
            family: "f".into(),
            params: [("x".to_string(), v_int(1))].into_iter().collect(),
            steps: vec![],
            success: true,
        }];
        assert_eq!(
            infer_binding(&[v_int(5), v_int(5)], &traces, 0)
                .canon(),
            "const:5"
        );
        // param
        let traces = vec![
            Trace {
                family: "f".into(),
                params: [("x".to_string(), v_str("a"))].into_iter().collect(),
                steps: vec![],
                success: true,
            },
            Trace {
                family: "f".into(),
                params: [("x".to_string(), v_str("b"))].into_iter().collect(),
                steps: vec![],
                success: true,
            },
        ];
        assert_eq!(
            infer_binding(&[v_str("a"), v_str("b")], &traces, 0).canon(),
            "param:x"
        );
        // param_time_add_param
        let mk = |start: &str, d: i64| Trace {
            family: "f".into(),
            params: [
                ("start".to_string(), v_str(start)),
                ("delta_min".to_string(), v_int(d)),
            ]
            .into_iter()
            .collect(),
            steps: vec![],
            success: true,
        };
        let traces = vec![mk("07:00", 30), mk("06:30", 45)];
        assert_eq!(
            infer_binding(&[v_str("07:30"), v_str("07:15")], &traces, 0)
                .canon(),
            "param_time_add_param:start:delta_min"
        );
        // generate only for multi-word strings; bare times are unknown
        let traces = vec![mk("07:00", 30), mk("06:30", 45)];
        assert_eq!(
            infer_binding(&[v_str("07:13"), v_str("08:47")], &traces, 0),
            Binding::Unknown
        );
        assert_eq!(
            infer_binding(
                &[v_str("hello world"), v_str("goodbye world")],
                &traces,
                0
            ),
            Binding::Generate
        );
    }

    #[test]
    fn compile_rejects_bad_inputs() {
        assert!(compile_traces(&[]).is_err());
        let bad = Trace {
            family: "f".into(),
            params: HashMap::new(),
            steps: vec![],
            success: false,
        };
        assert!(compile_traces(std::slice::from_ref(&bad)).is_err());
    }

    #[test]
    fn resolve_bindings() {
        let mut params = HashMap::new();
        params.insert("start".to_string(), v_str("07:00"));
        params.insert("delta_min".to_string(), v_int(30));
        let prior: Vec<Option<Value>> = vec![];
        assert_eq!(
            resolve_binding(
                &Binding::ParamTimeAddParam("start".into(), "delta_min".into()),
                &params,
                &prior
            )
            .unwrap(),
            v_str("07:30")
        );
        assert!(resolve_binding(&Binding::Generate, &params, &prior).is_err());
    }

    #[test]
    fn summarize() {
        let runs = vec![
            RunRecord { success: true, model_calls: 4, tokens: 1000, seconds: 5.0 },
            RunRecord { success: false, model_calls: 4, tokens: 2000, seconds: 7.0 },
        ];
        let (n, s, mc, tk, _sec) = summarize_runs(&runs).unwrap();
        assert_eq!(n, 2);
        assert!((s - 0.5).abs() < 1e-9);
        assert!((mc - 4.0).abs() < 1e-9);
        assert!((tk - 1500.0).abs() < 1e-9);
    }
}
