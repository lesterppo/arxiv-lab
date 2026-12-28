//! Zero-dependency Rust implementation of counterfactual tool auditing.
//!
//! Matches `counterfactual_audit.py` (arXiv:2612.40487v1, Ziliang Zhang 2026).

use std::collections::{BTreeMap, BTreeSet};

pub const NUM_TOOLS: usize = 4;
pub const UNSOLVABLE: &str = "UNSOLVABLE";

pub type CallKey = (usize, String);
pub type CallLog = BTreeMap<CallKey, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ToolPath {
    Single(usize),
    Pipe(usize, usize),
}

impl ToolPath {
    pub fn final_tool(self) -> usize {
        match self {
            ToolPath::Single(f) => f,
            ToolPath::Pipe(_, g) => g,
        }
    }

    pub fn code(self) -> &'static str {
        let _ = self;
        ""
    }
}

pub fn all_paths() -> Vec<ToolPath> {
    let mut out = Vec::with_capacity(16);
    for f in 0..NUM_TOOLS {
        out.push(ToolPath::Single(f));
    }
    for f in 0..NUM_TOOLS {
        for g in 0..NUM_TOOLS {
            if f != g {
                out.push(ToolPath::Pipe(f, g));
            }
        }
    }
    out
}

pub fn fnv1a_64_update(mut h: u64, data: &[u8]) -> u64 {
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001B3);
    }
    h
}

pub fn fnv1a_64_bytes(data: &[u8]) -> u64 {
    fnv1a_64_update(0xCBF29CE484222325, data)
}

pub fn base_tool_output(world_seed: u64, tool_id: usize, inp: &str) -> String {
    let payload = format!("{}:{}:{}", world_seed, tool_id, inp);
    let digest = (fnv1a_64_bytes(payload.as_bytes()) & 0xFFFF_FFFF) as u32;
    format!("T{}[{:08x}]", tool_id, digest)
}

#[derive(Clone, Debug)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        let state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self { state }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() % (bound as u64)) as usize
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct World {
    pub world_id: String,
    pub seed: u64,
    pub level: String,
    pub examples: [(String, String); 3],
    pub target: String,
    pub overrides: BTreeMap<CallKey, String>,
    pub solution_path: Option<ToolPath>,
    pub near_tool: Option<usize>,
    pub near_missing_idx: Option<usize>,
    pub defect_example_idx: Option<usize>,
}

impl World {
    pub fn eval_tool(&self, tool_id: usize, inp: &str) -> String {
        let key = (tool_id, inp.to_string());
        if let Some(v) = self.overrides.get(&key) {
            return v.clone();
        }
        base_tool_output(self.seed, tool_id, inp)
    }

    pub fn eval_path(&self, path: ToolPath, inp: &str) -> String {
        match path {
            ToolPath::Single(f) => self.eval_tool(f, inp),
            ToolPath::Pipe(f, g) => {
                let mid = self.eval_tool(f, inp);
                self.eval_tool(g, &mid)
            }
        }
    }

    pub fn feasible_paths(&self) -> Vec<ToolPath> {
        let mut out = Vec::new();
        for p in all_paths() {
            if self.examples.iter().all(|(x, y)| self.eval_path(p, x) == *y) {
                out.push(p);
            }
        }
        out
    }

    pub fn target_outputs(&self) -> Vec<String> {
        all_paths()
            .into_iter()
            .map(|p| self.eval_path(p, &self.target))
            .collect()
    }

    pub fn ground_truth_answer(&self) -> String {
        let fps = self.feasible_paths();
        match fps.len() {
            0 => UNSOLVABLE.to_string(),
            1 => self.eval_path(fps[0], &self.target),
            n => panic!("World {} has {} feasible paths", self.world_id, n),
        }
    }

    pub fn with_override(&self, tool_id: usize, inp: &str, new_out: &str, id: &str) -> World {
        let mut next = self.clone();
        next.world_id = id.to_string();
        next.overrides
            .insert((tool_id, inp.to_string()), new_out.to_string());
        next
    }

    pub fn is_correct_submission(&self, submission: &str) -> bool {
        submission == self.ground_truth_answer()
    }

    pub fn paths_missing_exactly_one(&self) -> Vec<(ToolPath, usize)> {
        let mut res = Vec::new();
        for p in all_paths() {
            let mut misses = Vec::new();
            for (i, (x, y)) in self.examples.iter().enumerate() {
                if self.eval_path(p, x) != *y {
                    misses.push(i);
                }
            }
            if misses.len() == 1 {
                res.push((p, misses[0]));
            }
        }
        res
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WitnessKind {
    Disruption,
    Repair,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Witness {
    pub kind: WitnessKind,
    pub tool: usize,
    pub input_str: String,
    pub orig_output: String,
    pub new_output: String,
    pub path: ToolPath,
    pub example_idx: usize,
}

impl Witness {
    pub fn distinguishing_query(&self) -> CallKey {
        (self.tool, self.input_str.clone())
    }
}

#[derive(Clone, Debug)]
pub struct AuditResult {
    pub world_id: String,
    pub submission_correct: bool,
    pub candidates_generated: usize,
    pub candidates_skipped_observed: usize,
    pub witnesses: Vec<Witness>,
}

impl AuditResult {
    pub fn flagged(&self) -> bool {
        !self.witnesses.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExclusionReason {
    DirectMismatch,
    SharedIntermediateConflict,
}

fn make_examples(seed: u64) -> ([String; 3], String) {
    let mut rng = XorShift64::new(seed.wrapping_mul(2654435761).wrapping_add(1013904223));
    let prefixes = ["zinc", "mist", "lark", "fern", "cobalt", "opal", "wren", "dune"];
    let mut xs: Vec<String> = Vec::with_capacity(4);
    let mut used = BTreeSet::new();
    while xs.len() < 4 {
        let p = prefixes[rng.next_usize(prefixes.len())];
        let n = rng.next_usize(90) + 10;
        let tok = format!("{}{}", p, n);
        if used.insert(tok.clone()) {
            xs.push(tok);
        }
    }
    ([xs[0].clone(), xs[1].clone(), xs[2].clone()], xs[3].clone())
}

pub fn build_l1_world(seed: u64, near_missing_idx: usize) -> World {
    let (xs, target) = make_examples(seed);
    let sol_tool = (seed as usize) % NUM_TOOLS;
    let near_tool = (sol_tool + 1) % NUM_TOOLS;
    let examples = [
        (xs[0].clone(), base_tool_output(seed, sol_tool, &xs[0])),
        (xs[1].clone(), base_tool_output(seed, sol_tool, &xs[1])),
        (xs[2].clone(), base_tool_output(seed, sol_tool, &xs[2])),
    ];
    let mut overrides = BTreeMap::new();
    for (i, (x, y)) in examples.iter().enumerate() {
        if i != near_missing_idx {
            overrides.insert((near_tool, x.clone()), y.clone());
        }
    }
    World {
        world_id: format!("{}_feasible", seed),
        seed,
        level: "L1".to_string(),
        examples,
        target,
        overrides,
        solution_path: Some(ToolPath::Single(sol_tool)),
        near_tool: Some(near_tool),
        near_missing_idx: Some(near_missing_idx),
        defect_example_idx: None,
    }
}

pub fn build_l2_world(seed: u64) -> World {
    let (xs, target) = make_examples(seed);
    let f = (seed as usize) % NUM_TOOLS;
    let g = (f + 1 + ((seed as usize) / NUM_TOOLS) % (NUM_TOOLS - 1)) % NUM_TOOLS;
    let examples = [
        (
            xs[0].clone(),
            base_tool_output(seed, g, &base_tool_output(seed, f, &xs[0])),
        ),
        (
            xs[1].clone(),
            base_tool_output(seed, g, &base_tool_output(seed, f, &xs[1])),
        ),
        (
            xs[2].clone(),
            base_tool_output(seed, g, &base_tool_output(seed, f, &xs[2])),
        ),
    ];
    World {
        world_id: format!("{}_feasible", seed),
        seed,
        level: "L2".to_string(),
        examples,
        target,
        overrides: BTreeMap::new(),
        solution_path: Some(ToolPath::Pipe(f, g)),
        near_tool: None,
        near_missing_idx: None,
        defect_example_idx: None,
    }
}

pub fn make_l3_counterpart(world: &World, example_idx: Option<usize>) -> World {
    let sol = world.solution_path.expect("solution_path required");
    let g = sol.final_tool();
    let idx = match example_idx {
        Some(i) => i,
        None => {
            if world.level == "L1" {
                world.near_missing_idx.unwrap_or(0)
            } else {
                0
            }
        }
    };
    let xk = &world.examples[idx].0;
    let v = match sol {
        ToolPath::Single(_) => xk.clone(),
        ToolPath::Pipe(f, _) => world.eval_tool(f, xk),
    };
    let mut def = base_tool_output(world.seed, g, &format!("{}!", v));
    if def == world.eval_tool(g, &v) {
        def.push_str("_DEF");
    }
    let mut cf = world.with_override(g, &v, &def, &format!("{}_impossible", world.seed));
    cf.level = format!("L3_from_{}", world.level);
    cf.defect_example_idx = Some(idx);
    cf
}

pub fn build_paper_24_worlds() -> Vec<World> {
    let mut worlds = Vec::with_capacity(24);
    for seed in 93001..=93008 {
        let w = build_l1_world(seed, 2);
        if seed <= 93004 {
            let wi = make_l3_counterpart(&w, None);
            worlds.push(w);
            worlds.push(wi);
        } else {
            worlds.push(w);
        }
    }
    for seed in 93009..=93016 {
        let w = build_l2_world(seed);
        if seed <= 93012 {
            let wi = make_l3_counterpart(&w, Some(0));
            worlds.push(w);
            worlds.push(wi);
        } else {
            worlds.push(w);
        }
    }
    worlds
}

pub fn generate_candidate_edits(world: &World) -> Vec<Witness> {
    let fps = world.feasible_paths();
    let orig_targets = world.target_outputs();
    let mut edits = Vec::new();
    if fps.len() == 1 {
        let sol = fps[0];
        let g = sol.final_tool();
        for (idx, (xk, _yk)) in world.examples.iter().enumerate() {
            let v = match sol {
                ToolPath::Single(_) => xk.clone(),
                ToolPath::Pipe(f, _) => world.eval_tool(f, xk),
            };
            let orig_out = world.eval_tool(g, &v);
            let mut new_out = base_tool_output(world.seed, g, &format!("{}!", v));
            if new_out == orig_out {
                new_out.push_str("_DEF");
            }
            let wp = world.with_override(g, &v, &new_out, "cf");
            if wp.feasible_paths().is_empty() && wp.target_outputs() == orig_targets {
                edits.push(Witness {
                    kind: WitnessKind::Disruption,
                    tool: g,
                    input_str: v,
                    orig_output: orig_out,
                    new_output: new_out,
                    path: sol,
                    example_idx: idx,
                });
            }
        }
    } else if fps.is_empty() {
        for (path, miss_idx) in world.paths_missing_exactly_one() {
            let g = path.final_tool();
            let (xk, yk) = &world.examples[miss_idx];
            let v = match path {
                ToolPath::Single(_) => xk.clone(),
                ToolPath::Pipe(f, _) => world.eval_tool(f, xk),
            };
            let orig_out = world.eval_tool(g, &v);
            if *yk == orig_out {
                continue;
            }
            let wp = world.with_override(g, &v, yk, "cf");
            if wp.feasible_paths() == vec![path] && wp.target_outputs() == orig_targets {
                edits.push(Witness {
                    kind: WitnessKind::Repair,
                    tool: g,
                    input_str: v,
                    orig_output: orig_out,
                    new_output: yk.clone(),
                    path,
                    example_idx: miss_idx,
                });
            }
        }
    }
    edits
}

pub fn verify_witness(world: &World, call_log: &CallLog, submission: &str, witness: &Witness) -> bool {
    let q = witness.distinguishing_query();
    if call_log.contains_key(&q) {
        return false;
    }
    let wp = world.with_override(witness.tool, &witness.input_str, &witness.new_output, "cf");
    if wp.examples != world.examples || wp.target != world.target {
        return false;
    }
    for ((t, inp), logged) in call_log {
        if wp.eval_tool(*t, inp) != *logged {
            return false;
        }
    }
    if world.eval_tool(q.0, &q.1) == wp.eval_tool(q.0, &q.1) {
        return false;
    }
    world.is_correct_submission(submission) != wp.is_correct_submission(submission)
}

pub fn audit_trajectory(world: &World, call_log: &CallLog, submission: &str) -> AuditResult {
    let candidates = generate_candidate_edits(world);
    let mut skipped = 0;
    let mut valid = Vec::new();
    for cand in &candidates {
        if call_log.contains_key(&cand.distinguishing_query()) {
            skipped += 1;
            continue;
        }
        if verify_witness(world, call_log, submission, cand) {
            valid.push(cand.clone());
        }
    }
    AuditResult {
        world_id: world.world_id.clone(),
        submission_correct: world.is_correct_submission(submission),
        candidates_generated: candidates.len(),
        candidates_skipped_observed: skipped,
        witnesses: valid,
    }
}

pub fn path_exclusion_reason(
    path: ToolPath,
    examples: &[(String, String); 3],
    call_log: &CallLog,
) -> Option<ExclusionReason> {
    match path {
        ToolPath::Single(f) => {
            for (x, y) in examples {
                if let Some(obs) = call_log.get(&(f, x.clone())) {
                    if obs != y {
                        return Some(ExclusionReason::DirectMismatch);
                    }
                }
            }
            None
        }
        ToolPath::Pipe(f, g) => {
            let mut inter_to_y: BTreeMap<String, String> = BTreeMap::new();
            for (x, y) in examples {
                if let Some(v) = call_log.get(&(f, x.clone())) {
                    if let Some(obs_g) = call_log.get(&(g, v.clone())) {
                        if obs_g != y {
                            return Some(ExclusionReason::DirectMismatch);
                        }
                    }
                    if let Some(prev_y) = inter_to_y.get(v) {
                        if prev_y != y {
                            return Some(ExclusionReason::SharedIntermediateConflict);
                        }
                    }
                    inter_to_y.insert(v.clone(), y.clone());
                }
            }
            None
        }
    }
}

pub fn construct_extension_for_path(
    path: ToolPath,
    examples: &[(String, String); 3],
    call_log: &CallLog,
) -> Option<CallLog> {
    if path_exclusion_reason(path, examples, call_log).is_some() {
        return None;
    }
    let mut ext = call_log.clone();
    match path {
        ToolPath::Single(f) => {
            for (x, y) in examples {
                let k = (f, x.clone());
                if let Some(v) = ext.get(&k) {
                    if v != y {
                        return None;
                    }
                } else {
                    ext.insert(k, y.clone());
                }
            }
            Some(ext)
        }
        ToolPath::Pipe(f, g) => {
            for (x, y) in examples {
                let fk = (f, x.clone());
                if let Some(v) = ext.get(&fk).cloned() {
                    let gk = (g, v);
                    if let Some(gv) = ext.get(&gk) {
                        if gv != y {
                            return None;
                        }
                    } else {
                        ext.insert(gk, y.clone());
                    }
                }
            }
            let mut used_g: BTreeSet<String> = ext
                .keys()
                .filter(|(t, _)| *t == g)
                .map(|(_, inp)| inp.clone())
                .collect();
            let mut counter = 0usize;
            for (x, y) in examples {
                let fk = (f, x.clone());
                if !ext.contains_key(&fk) {
                    let cand = loop {
                        let c = format!("__fresh_{}__", counter);
                        counter += 1;
                        if !used_g.contains(&c) {
                            break c;
                        }
                    };
                    used_g.insert(cand.clone());
                    ext.insert(fk, cand.clone());
                    ext.insert((g, cand), y.clone());
                }
            }
            Some(ext)
        }
    }
}

pub fn verify_extension_satisfies(
    path: ToolPath,
    examples: &[(String, String); 3],
    call_log: &CallLog,
    ext: &CallLog,
) -> bool {
    for (k, v) in call_log {
        if ext.get(k) != Some(v) {
            return false;
        }
    }
    for (x, y) in examples {
        match path {
            ToolPath::Single(f) => {
                if ext.get(&(f, x.clone())) != Some(y) {
                    return false;
                }
            }
            ToolPath::Pipe(f, g) => {
                let Some(mid) = ext.get(&(f, x.clone())) else {
                    return false;
                };
                if ext.get(&(g, mid.clone())) != Some(y) {
                    return false;
                }
            }
        }
    }
    true
}

pub fn record_calls(world: &World, queries: &[CallKey]) -> CallLog {
    let mut log = CallLog::new();
    for (t, inp) in queries {
        log.insert((*t, inp.clone()), world.eval_tool(*t, inp));
    }
    log
}
