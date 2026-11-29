//! MetaDecomp: Adaptive Task Decomposition via Meta-Learned Procedural Memory.
//!
//! arXiv:2611.33822 "MetaDecomp: Adaptive Task Decomposition via
//! Meta-Learned Procedural Memory" (Wang et al.).
//!
//! Rust second stage: a std-only port of
//! `src/arxiv_lab/agent/metadecomp.py`. The Python version stays the
//! primary verdict carrier; this port mirrors its mechanism and is
//! verified against it (see `tests/metadecomp_tests.rs` for the
//! Python-vs-Rust parity sweep over pure functions and a dumped
//! procedural memory, and `src/bin/verify.rs` for the E1-E6
//! experiment mirror).
//!
//! Core claim (paper Table 1, ALFWorld): MetaDecomp 86.3% vs MPO 79.9%
//! vs ReAct 69.4% (Qwen3-4B), 94.5% vs 90.3% vs 79.6% (Qwen3-8B),
//! with fewer tokens than ReAct/AutoRefine (Table 3b). Ablations
//! (Table 4): fixed schema or no historical reprojection hurt.
//! Transfer (Table 7): visible memory helps at high coverage (+12.05
//! pp), hurts at partial coverage (-3.02 pp), ~neutral at low (+0.76 pp).
//!
//! Value encoding: observations are `[u8; 6]` over the fields
//! found / possessed / placed / clean / open / grime, each value
//! 0 = unknown, 1 = false, 2 = true, 3 = grime A, 4 = grime B,
//! 5 = grime heat, 6 = grime none. The RNG is SplitMix64 (the Python
//! side uses Mersenne Twister), so sampled task streams differ between
//! the two implementations; the asserted properties are the same.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

// ---------------------------------------------------------------------------
// RNG (SplitMix64; deterministic given a seed).
// ---------------------------------------------------------------------------

/// Deterministic SplitMix64 RNG. `random()` returns a float in [0, 1).
#[derive(Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ---------------------------------------------------------------------------
// Simulation constants (simulation choices, not paper values).
// ---------------------------------------------------------------------------

/// Field indices over ALL_FIELDS.
pub const F_FOUND: usize = 0;
pub const F_POSSESSED: usize = 1;
pub const F_PLACED: usize = 2;
pub const F_CLEAN: usize = 3;
pub const F_OPEN: usize = 4;
pub const F_GRIME: usize = 5;

/// All observation fields, in canonical order.
pub const ALL_FIELDS: [usize; 6] = [
    F_FOUND,
    F_POSSESSED,
    F_PLACED,
    F_CLEAN,
    F_OPEN,
    F_GRIME,
];
/// Fields in the initial schema.
pub const INITIAL_FIELDS: [usize; 3] = [F_FOUND, F_POSSESSED, F_PLACED];
/// Order in which the outer loop considers adding fields.
pub const EXPANSION_CANDIDATES: [usize; 2] = [F_CLEAN, F_GRIME];

/// Value encoding: 0 unknown, 1 false, 2 true, 3 grime A, 4 grime B,
/// 5 grime heat, 6 grime none.
pub const V_UNKNOWN: u8 = 0;
pub const V_FALSE: u8 = 1;
pub const V_TRUE: u8 = 2;
pub const V_GRIME_A: u8 = 3;
pub const V_GRIME_B: u8 = 4;
pub const V_GRIME_HEAT: u8 = 5;
pub const V_GRIME_NONE: u8 = 6;

/// Goal: placed == true.
pub const GOAL: [(usize, u8); 1] = [(F_PLACED, V_TRUE)];

/// Probability that an observed field reads as unknown.
pub const OBS_UNKNOWN_P: f64 = 0.15;
/// Fraction of tasks whose cached type label is wrong.
pub const LABEL_ERROR_P: f64 = 0.30;
/// Fraction of standard tasks whose object is dirty.
pub const DIRTY_P: f64 = 0.50;
/// Fraction of dirty standard tasks that are type B.
pub const DIRT_B_P: f64 = 0.50;
pub const MAX_STEPS: usize = 8;
/// Token costs per simulated LLM call (simulation choice).
pub const TOKEN_PLAN: u32 = 800;
pub const TOKEN_REFINE: u32 = 500;
pub const TOKEN_REVISE: u32 = 600;
pub const TOKEN_ACT: u32 = 120;
pub const TOKEN_THINK: u32 = 500;
pub const N_TRAIN_ROUNDS: usize = 8;
pub const TRAIN_TASKS_PER_ROUND: usize = 8;
/// Successful episodes per regular memory update (paper Sec. 4.1).
pub const EPISODES_PER_UPDATE: usize = 2;

/// Operations, in canonical order (also the ReAct greedy order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Op {
    Search,
    Take,
    Clean,
    Scrub,
    Heat,
    Open,
    Place,
}

pub const ALL_OPS: [Op; 7] = [
    Op::Search,
    Op::Take,
    Op::Clean,
    Op::Scrub,
    Op::Heat,
    Op::Open,
    Op::Place,
];

impl Op {
    pub fn name(&self) -> &'static str {
        match self {
            Op::Search => "search",
            Op::Take => "take",
            Op::Clean => "clean",
            Op::Scrub => "scrub",
            Op::Heat => "heat",
            Op::Open => "open",
            Op::Place => "place",
        }
    }

    pub fn from_name(name: &str) -> Option<Op> {
        match name {
            "search" => Some(Op::Search),
            "take" => Some(Op::Take),
            "clean" => Some(Op::Clean),
            "scrub" => Some(Op::Scrub),
            "heat" => Some(Op::Heat),
            "open" => Some(Op::Open),
            "place" => Some(Op::Place),
            _ => None,
        }
    }

    /// Preconditions: (field, value) pairs that must hold in the true state.
    pub fn preconditions(&self) -> &'static [(usize, u8)] {
        match self {
            Op::Search => &[],
            Op::Take => &[(F_FOUND, V_TRUE)],
            Op::Clean | Op::Scrub | Op::Heat | Op::Open => {
                &[(F_POSSESSED, V_TRUE)]
            }
            Op::Place => &[(F_POSSESSED, V_TRUE), (F_CLEAN, V_TRUE)],
        }
    }

    /// Effects: (field, value) pairs set on success.
    pub fn effects(&self) -> &'static [(usize, u8)] {
        match self {
            Op::Search => &[(F_FOUND, V_TRUE)],
            Op::Take => &[(F_POSSESSED, V_TRUE)],
            Op::Clean | Op::Scrub | Op::Heat => &[(F_CLEAN, V_TRUE)],
            Op::Open => &[(F_OPEN, V_TRUE)],
            Op::Place => &[(F_PLACED, V_TRUE)],
        }
    }

    /// Per-operation success probability (easy, hard).
    pub fn success_p(&self, hard: bool) -> f64 {
        let idx = hard as usize;
        match self {
            Op::Search | Op::Take | Op::Open | Op::Place => [0.97, 0.90][idx],
            Op::Clean | Op::Scrub | Op::Heat => [0.95, 0.85][idx],
        }
    }
}

/// Which cleaning op works on which task kind (hidden task property).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    A,
    B,
    Clean,
    Heat,
}

impl Kind {
    pub fn cleaning_op(&self) -> Option<Op> {
        match self {
            Kind::A => Some(Op::Clean),
            Kind::B => Some(Op::Scrub),
            Kind::Heat => Some(Op::Heat),
            Kind::Clean => None,
        }
    }

    pub fn grime_value(&self) -> u8 {
        match self {
            Kind::A => V_GRIME_A,
            Kind::B => V_GRIME_B,
            Kind::Heat => V_GRIME_HEAT,
            Kind::Clean => V_GRIME_NONE,
        }
    }
}

/// Task-kind specifier for generation; `Ac` is dirt-A in a closed container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KindSpec {
    A,
    B,
    Clean,
    Heat,
    Ac,
}

pub const DEFAULT_KINDS: [KindSpec; 4] = [
    KindSpec::A,
    KindSpec::B,
    KindSpec::Clean,
    KindSpec::Heat,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    Pick,
    Clean,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Difficulty {
    Easy,
    Hard,
}

pub fn field_name(field: usize) -> &'static str {
    match field {
        F_FOUND => "found",
        F_POSSESSED => "possessed",
        F_PLACED => "placed",
        F_CLEAN => "clean",
        F_OPEN => "open",
        F_GRIME => "grime",
        _ => "?",
    }
}

pub fn field_from_name(name: &str) -> Option<usize> {
    match name {
        "found" => Some(F_FOUND),
        "possessed" => Some(F_POSSESSED),
        "placed" => Some(F_PLACED),
        "clean" => Some(F_CLEAN),
        "open" => Some(F_OPEN),
        "grime" => Some(F_GRIME),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Schema, states, transition DAGs (paper Eq. 1-2).
// ---------------------------------------------------------------------------

/// A schema Sigma: an ordered list of fields. `project()` maps a raw
/// observation to a state tuple over the schema's fields, with
/// V_UNKNOWN for unknown values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schema {
    pub fields: Vec<usize>,
}

impl Schema {
    pub fn new() -> Self {
        Self {
            fields: INITIAL_FIELDS.to_vec(),
        }
    }

    pub fn with_fields(fields: &[usize]) -> Self {
        Self {
            fields: fields.to_vec(),
        }
    }

    pub fn project(&self, obs: &[u8; 6]) -> Vec<u8> {
        self.fields.iter().map(|&f| obs[f]).collect()
    }

    /// Returns false when the field is already in the schema.
    pub fn expand(&mut self, field: usize) -> bool {
        if self.fields.contains(&field) {
            return false;
        }
        self.fields.push(field);
        true
    }
}

/// A transition DAG M_e = (A_e, E_e, x_e): operations with acyclic
/// prerequisite edges. Ops are in dependency order; edges are
/// (earlier, later) prerequisite pairs.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TransitionDag {
    pub ops: Vec<Op>,
    pub edges: Vec<(Op, Op)>,
}

impl TransitionDag {
    pub fn new(ops: Vec<Op>, edges: Vec<(Op, Op)>) -> Self {
        Self { ops, edges }
    }

    /// Consecutive-pair edges for a linear procedure, as built by the
    /// memory from a realization.
    pub fn from_ops(ops: &[Op]) -> Self {
        let edges = ops
            .windows(2)
            .map(|w| (w[0], w[1]))
            .collect::<Vec<_>>();
        Self {
            ops: ops.to_vec(),
            edges,
        }
    }

    pub fn is_acyclic(&self) -> bool {
        self.topological_order().is_some()
    }

    pub fn topological_order(&self) -> Option<Vec<Op>> {
        let mut indeg: BTreeMap<Op, usize> =
            self.ops.iter().map(|&op| (op, 0)).collect();
        let mut adj: BTreeMap<Op, Vec<Op>> =
            self.ops.iter().map(|&op| (op, Vec::new())).collect();
        for &(a, b) in &self.edges {
            if adj.contains_key(&a) && indeg.contains_key(&b) {
                adj.get_mut(&a).unwrap().push(b);
                *indeg.get_mut(&b).unwrap() += 1;
            }
        }
        let mut queue: VecDeque<Op> = self
            .ops
            .iter()
            .copied()
            .filter(|op| indeg[op] == 0)
            .collect();
        let mut order = Vec::new();
        while let Some(op) = queue.pop_front() {
            order.push(op);
            for nxt in adj[&op].clone() {
                let d = indeg.get_mut(&nxt).unwrap();
                *d -= 1;
                if *d == 0 {
                    queue.push_back(nxt);
                }
            }
        }
        if order.len() != self.ops.len() {
            return None;
        }
        Some(order)
    }
}

/// One evidence-supported procedure fragment: raw boundary observations
/// (full field values as observed) and the operations executed between
/// them. Boundary observations are retained so the outer loop can
/// reproject them when the schema changes (paper Sec. 3.2).
#[derive(Clone, Debug)]
pub struct Realization {
    pub obs_before: [u8; 6],
    pub obs_after: [u8; 6],
    pub ops: Vec<Op>,
}

impl Realization {
    pub fn new(obs_before: [u8; 6], obs_after: [u8; 6], ops: Vec<Op>) -> Self {
        Self {
            obs_before,
            obs_after,
            ops,
        }
    }

    pub fn endpoints(&self, schema: &Schema) -> (Vec<u8>, Vec<u8>) {
        (
            schema.project(&self.obs_before),
            schema.project(&self.obs_after),
        )
    }
}

type StatePair = (Vec<u8>, Vec<u8>);

/// H = (S, T): retained states and transitions carrying DAGs.
///
/// `methods` maps (u, v) -> list of TransitionDags, one per distinct
/// procedure realising that state change, in insertion order (the same
/// order the Python dict preserves). A method keeps its supporting
/// realizations so reprojection can split it when the schema changes.
#[derive(Clone, Debug)]
pub struct ProceduralMemory {
    pub schema: Schema,
    pub methods: Vec<(StatePair, Vec<TransitionDag>)>,
    pub support: Vec<((Vec<u8>, Vec<u8>, TransitionDag), Vec<Realization>)>,
}

impl ProceduralMemory {
    pub fn new(schema: Schema) -> Self {
        Self {
            schema,
            methods: Vec::new(),
            support: Vec::new(),
        }
    }

    fn methods_entry_mut(
        &mut self,
        key: &StatePair,
    ) -> &mut Vec<TransitionDag> {
        if let Some(pos) = self.methods.iter().position(|(k, _)| k == key) {
            return &mut self.methods[pos].1;
        }
        self.methods.push((key.clone(), Vec::new()));
        let pos = self.methods.len() - 1;
        &mut self.methods[pos].1
    }

    fn support_entry_mut(
        &mut self,
        key: &(Vec<u8>, Vec<u8>, TransitionDag),
    ) -> &mut Vec<Realization> {
        if let Some(pos) = self.support.iter().position(|(k, _)| k == key) {
            return &mut self.support[pos].1;
        }
        self.support.push((key.clone(), Vec::new()));
        let pos = self.support.len() - 1;
        &mut self.support[pos].1
    }

    pub fn add_realization(&mut self, realization: Realization) {
        let (u, v) = realization.endpoints(&self.schema);
        if u == v {
            return;
        }
        let dag = TransitionDag::from_ops(&realization.ops);
        if !dag.is_acyclic() {
            return;
        }
        let key = (u.clone(), v.clone());
        let dags = self.methods_entry_mut(&key);
        if !dags.contains(&dag) {
            dags.push(dag.clone());
        }
        let skey = (u, v, dag);
        self.support_entry_mut(&skey).push(realization);
    }

    /// Re-index every stored realization under a new schema, and
    /// regroup methods by the resulting state pairs (paper Sec. 3.2).
    pub fn reproject(&mut self, schema: Schema) {
        let old_support = std::mem::take(&mut self.support);
        self.schema = schema;
        self.methods = Vec::new();
        self.support = Vec::new();
        for (_, reals) in old_support {
            for r in reals {
                self.add_realization(r);
            }
        }
    }

    /// Number of supporting realizations across all state pairs.
    pub fn support_count(&self, dag: &TransitionDag) -> usize {
        self.support
            .iter()
            .filter(|((_, _, d), _)| d == dag)
            .map(|(_, reals)| reals.len())
            .sum()
    }

    pub fn methods_for(&self, u: &[u8], v: &[u8]) -> Vec<TransitionDag> {
        self.methods
            .iter()
            .find(|((a, b), _)| a == u && b == v)
            .map(|(_, dags)| dags.clone())
            .unwrap_or_default()
    }

    /// Bounded shortest simple paths from `state` to any state
    /// satisfying `goal`, ranked by transition count (paper Sec. 3.3).
    /// On each edge the first DAG whose operations avoid `tried` is
    /// used, so a failed method's alternatives are recalled on
    /// revision. Returns a list of (path_states, methods).
    pub fn reachable_paths(
        &self,
        state: &[u8],
        goal: &[(usize, u8)],
        tried: &HashSet<Op>,
        max_paths: usize,
    ) -> Vec<(Vec<Vec<u8>>, Vec<TransitionDag>)> {
        if state.iter().any(|&v| v == V_UNKNOWN) {
            return Vec::new();
        }
        let goal_idx: Vec<usize> = goal
            .iter()
            .map(|&(f, _)| self.schema.fields.iter().position(|&x| x == f).unwrap())
            .collect();
        let satisfies = |s: &[u8]| -> bool {
            goal_idx
                .iter()
                .zip(goal.iter())
                .all(|(&i, &(_, v))| s[i] == v)
        };
        if satisfies(state) {
            return vec![(vec![state.to_vec()], Vec::new())];
        }
        let mut queue: VecDeque<(Vec<u8>, Vec<Vec<u8>>, Vec<TransitionDag>)> =
            VecDeque::new();
        queue.push_back((state.to_vec(), vec![state.to_vec()], Vec::new()));
        let mut seen: HashSet<Vec<u8>> = HashSet::new();
        seen.insert(state.to_vec());
        let mut paths = Vec::new();
        while let Some((cur, states, methods)) = queue.pop_front() {
            if paths.len() >= max_paths {
                break;
            }
            for ((u, v), dags) in &self.methods {
                if *u != cur || dags.is_empty() || seen.contains(v) {
                    continue;
                }
                let mut pick: Option<&TransitionDag> = None;
                for dag in dags {
                    if !dag.ops.iter().any(|op| tried.contains(op)) {
                        pick = Some(dag);
                        break;
                    }
                }
                let pick = pick.unwrap_or(&dags[0]);
                seen.insert(v.clone());
                let mut nmethods = methods.clone();
                nmethods.push(pick.clone());
                let mut nstates = states.clone();
                nstates.push(v.clone());
                if satisfies(v) {
                    paths.push((nstates, nmethods));
                    if paths.len() >= max_paths {
                        break;
                    }
                } else {
                    queue.push_back((v.clone(), nstates, nmethods));
                }
            }
        }
        paths
    }

    pub fn n_methods(&self) -> usize {
        self.methods.iter().map(|(_, dags)| dags.len()).sum()
    }

    pub fn n_states(&self) -> usize {
        let mut states: HashSet<Vec<u8>> = HashSet::new();
        for ((u, v), _) in &self.methods {
            states.insert(u.clone());
            states.insert(v.clone());
        }
        states.len()
    }
}

// ---------------------------------------------------------------------------
// Synthetic environment: clean-and-place tasks.
// ---------------------------------------------------------------------------

/// One task: a hidden kind, a cached type label (possibly wrong),
/// and a difficulty.
///
/// kind 'A'/'B': standard task, dirty object; 'clean' needs the
/// matching cleaning op (clean for A, scrub for B). kind 'clean':
/// object starts clean, no cleaning needed. kind 'heat': heat-family
/// task, only the heat op cleans. A container task is dirt-A whose
/// object is in a closed container (needs the open op before place;
/// the container is not represented in the schema). label 'pick'/
/// 'clean' is the cached plan type; it is wrong with probability
/// LABEL_ERROR_P.
#[derive(Clone, Debug)]
pub struct Task {
    pub kind: Kind,
    pub label: Label,
    pub difficulty: Difficulty,
    pub container: bool,
}

impl Task {
    pub fn new(kind: Kind, label: Label, difficulty: Difficulty, container: bool) -> Self {
        Self {
            kind,
            label,
            difficulty,
            container,
        }
    }

    pub fn base_plan(&self) -> Vec<Op> {
        if self.label == Label::Clean {
            vec![Op::Search, Op::Take, Op::Clean, Op::Place]
        } else {
            vec![Op::Search, Op::Take, Op::Place]
        }
    }
}

/// Generate n tasks. `kinds` lists the allowed kinds (subset for
/// transfer experiments); the default mix is dirty-A / dirty-B /
/// already-clean / heat-family in proportion DIRTY_P and DIRT_B_P.
/// Kind 'Ac' means dirt-A in a closed container.
pub fn make_tasks(n: usize, seed: u64, kinds: &[KindSpec], hard_frac: f64) -> Vec<Task> {
    let mut rng = Rng::new(seed);
    let mut tasks = Vec::with_capacity(n);
    for _ in 0..n {
        let mut kind: KindSpec;
        if kinds.contains(&KindSpec::Heat) && rng.random() < 0.15 && kinds.len() == 4 {
            kind = KindSpec::Heat;
        } else if rng.random() < DIRTY_P {
            kind = if rng.random() < DIRT_B_P {
                KindSpec::B
            } else {
                KindSpec::A
            };
        } else {
            kind = KindSpec::Clean;
        }
        if !kinds.contains(&kind) && !kinds.contains(&KindSpec::Ac) {
            kind = kinds[0];
        }
        if kinds.contains(&KindSpec::Ac) {
            kind = KindSpec::Ac;
        }
        let container = kind == KindSpec::Ac;
        if container {
            kind = KindSpec::A;
        }
        let kind = match kind {
            KindSpec::A => Kind::A,
            KindSpec::B => Kind::B,
            KindSpec::Clean => Kind::Clean,
            KindSpec::Heat => Kind::Heat,
            KindSpec::Ac => Kind::A, // unreachable: Ac is mapped above
        };
        let true_type = if matches!(kind, Kind::A | Kind::B | Kind::Heat) {
            Label::Clean
        } else {
            Label::Pick
        };
        let mut label = true_type;
        if rng.random() < LABEL_ERROR_P {
            label = if true_type == Label::Pick {
                Label::Clean
            } else {
                Label::Pick
            };
        }
        let difficulty = if rng.random() < hard_frac {
            Difficulty::Hard
        } else {
            Difficulty::Easy
        };
        tasks.push(Task::new(kind, label, difficulty, container));
    }
    tasks
}

/// Deterministic-given-seed clean-and-place environment.
///
/// True state: found/possessed/clean/placed. Observations reveal the
/// true state except each field reads unknown with probability
/// OBS_UNKNOWN_P; `clean` is unknown until the object is taken.
/// place requires clean == 1; clean/scrub/heat only work on their task
/// kind.
pub struct Env {
    pub task: Task,
    pub rng: Rng,
    pub true_state: [u8; 6],
    pub steps: usize,
}

impl Env {
    pub fn new(task: Task, seed: u64) -> Self {
        let mut true_state = [V_FALSE, V_FALSE, V_FALSE, V_FALSE, V_FALSE, V_GRIME_NONE];
        if task.kind == Kind::Clean {
            true_state[F_CLEAN] = V_TRUE;
        }
        if !task.container {
            true_state[F_OPEN] = V_TRUE;
        }
        if matches!(task.kind, Kind::A | Kind::B | Kind::Heat) {
            true_state[F_GRIME] = task.kind.grime_value();
        }
        Self {
            task,
            rng: Rng::new(seed),
            true_state,
            steps: 0,
        }
    }

    pub fn observe(&mut self) -> [u8; 6] {
        let mut obs = [V_UNKNOWN; 6];
        for &f in ALL_FIELDS.iter() {
            if matches!(f, F_CLEAN | F_OPEN | F_GRIME)
                && self.true_state[F_POSSESSED] != V_TRUE
            {
                obs[f] = V_UNKNOWN;
            } else if self.rng.random() < OBS_UNKNOWN_P {
                obs[f] = V_UNKNOWN;
            } else {
                obs[f] = self.true_state[f];
            }
        }
        obs
    }

    /// Execute op. Returns (obs, ok, done).
    pub fn step(&mut self, op: Op) -> ([u8; 6], bool, bool) {
        self.steps += 1;
        let mut ok = true;
        for &(f, v) in op.preconditions() {
            if self.true_state[f] != v {
                ok = false;
                break;
            }
        }
        if ok && matches!(op, Op::Clean | Op::Scrub | Op::Heat) {
            if self.task.kind.cleaning_op() != Some(op) {
                ok = false;
            }
        }
        if ok && op == Op::Place && self.task.container && self.true_state[F_OPEN] != V_TRUE {
            ok = false;
        }
        if ok && self.rng.random() >= op.success_p(self.task.difficulty == Difficulty::Hard) {
            ok = false;
        }
        if ok {
            for &(f, v) in op.effects() {
                self.true_state[f] = v;
            }
        }
        let obs = self.observe();
        (obs, ok, self.true_state[F_PLACED] == V_TRUE)
    }
}

// ---------------------------------------------------------------------------
// Outer loop (paper Sec. 3.2).
// ---------------------------------------------------------------------------

/// One step of an episode trace: (op, obs_before, obs_after, ok).
pub type TraceStep = (Op, [u8; 6], [u8; 6], bool);

/// Learns the schema and transition DAGs from successful episodes.
///
/// An episode is a list of trace steps. Only successful episodes
/// (goal reached) supply evidence. Schema expansion is triggered by a
/// coarse-state conflict: two realizations sharing a coarse source
/// state but taking different next operations, where a currently
/// unmodelled field separates their raw observations. Historical
/// reprojection re-indexes stored realizations under the new schema;
/// the no_reprojection switch keeps the old indexing (ablation).
pub struct OuterLoop {
    pub schema: Schema,
    pub memory: ProceduralMemory,
    pub fixed_schema: bool,
    pub no_reprojection: bool,
    pub expansions: Vec<usize>,
    conflict_seen: HashMap<usize, usize>,
}

impl OuterLoop {
    pub fn new() -> Self {
        Self::with_switches(false, false)
    }

    pub fn with_switches(fixed_schema: bool, no_reprojection: bool) -> Self {
        let schema = Schema::new();
        Self {
            memory: ProceduralMemory::new(schema.clone()),
            schema,
            fixed_schema,
            no_reprojection,
            expansions: Vec::new(),
            conflict_seen: HashMap::new(),
        }
    }

    /// Segment a successful episode into realizations: maximal runs
    /// of consecutive successful ops that keep the projected state
    /// (under the current schema) unchanged, i.e. one realization per
    /// state transition. Boundaries carry raw observations, so a later
    /// schema expansion can reproject them.
    pub fn realizations(&self, episode: &[TraceStep]) -> Vec<Realization> {
        let mut reals = Vec::new();
        let mut run: Vec<Op> = Vec::new();
        let mut obs_before: [u8; 6] = if episode.is_empty() {
            [V_UNKNOWN; 6]
        } else {
            episode[0].1
        };
        let mut cur: Option<Vec<u8>> = if episode.is_empty() {
            None
        } else {
            Some(self.schema.project(&obs_before))
        };
        for &(op, ob, oa, ok) in episode {
            if !ok {
                if !run.is_empty() {
                    reals.push(Realization::new(obs_before, oa, run.clone()));
                    run.clear();
                }
                obs_before = oa;
                cur = Some(self.schema.project(&oa));
                continue;
            }
            if run.is_empty() {
                obs_before = ob;
                cur = Some(self.schema.project(&ob));
            }
            run.push(op);
            let nxt = self.schema.project(&oa);
            if Some(nxt.clone()) != cur {
                reals.push(Realization::new(obs_before, oa, run.clone()));
                run.clear();
                obs_before = oa;
                cur = Some(nxt);
            }
        }
        if !run.is_empty() {
            let last_after = episode.last().unwrap().2;
            reals.push(Realization::new(obs_before, last_after, run));
        }
        reals
    }

    /// Find a field that separates two realizations sharing a coarse
    /// source state but taking different next operations.
    pub fn conflict_field(&self, realizations: &[Realization]) -> Option<usize> {
        let mut groups: Vec<(Vec<u8>, Vec<&Realization>)> = Vec::new();
        for r in realizations {
            let src = self.schema.project(&r.obs_before);
            if let Some(pos) = groups.iter().position(|(s, _)| *s == src) {
                groups[pos].1.push(r);
            } else {
                groups.push((src, vec![r]));
            }
        }
        for (_, group) in &groups {
            let first_ops: HashSet<Op> = group
                .iter()
                .filter(|r| !r.ops.is_empty())
                .map(|r| r.ops[0])
                .collect();
            if first_ops.len() < 2 {
                continue;
            }
            for &field in EXPANSION_CANDIDATES.iter() {
                if self.schema.fields.contains(&field) {
                    continue;
                }
                let values: HashSet<u8> =
                    group.iter().map(|r| r.obs_before[field]).collect();
                if values.len() > 1 {
                    return Some(field);
                }
            }
        }
        None
    }

    /// One outer update over a batch of successful episodes.
    pub fn update(&mut self, episodes: &[Vec<TraceStep>]) -> usize {
        let mut new_reals: Vec<Realization> = Vec::new();
        for ep in episodes {
            new_reals.extend(self.realizations(ep));
        }
        if !self.fixed_schema {
            if let Some(field) = self.conflict_field(&new_reals) {
                let count = self.conflict_seen.entry(field).or_insert(0);
                *count += 1;
                if *count >= 2 {
                    self.schema.expand(field);
                    self.expansions.push(field);
                    if !self.no_reprojection {
                        self.memory.reproject(self.schema.clone());
                    } else {
                        // Keep the memory's schema in sync even when
                        // reprojection is skipped: new realizations
                        // are indexed under the new schema, while the
                        // old coarse-keyed methods stay misindexed
                        // (that is what makes the ablation bite).
                        self.memory.schema = self.schema.clone();
                    }
                }
            }
        }
        for r in new_reals.iter().cloned() {
            self.memory.add_realization(r);
        }
        new_reals.len()
    }
}

// ---------------------------------------------------------------------------
// Inner loop and baselines (paper Sec. 3.3).
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct RunResult {
    pub success: bool,
    pub steps: usize,
    pub tokens: u32,
    pub calls: u32,
}

/// True when the operation's effects already hold in the observation,
/// so executing it again would be a wasted step.
pub fn effect_satisfied(op: Op, obs: &[u8; 6]) -> bool {
    op.effects().iter().all(|&(f, v)| obs[f] == v)
}

pub fn applicable(op: Op, obs: &[u8; 6]) -> bool {
    op.preconditions().iter().all(|&(f, v)| obs[f] == v)
}

/// Exact-state path recall (paper Sec. 3.3): project the current
/// observation into the schema, require a complete projection, and
/// return the operations of the shortest recalled path to the goal.
/// Returns None when there is no exact match or no path.
pub fn recall_ops(outer: &OuterLoop, obs: &[u8; 6], tried: &HashSet<Op>) -> Option<Vec<Op>> {
    let state = outer.schema.project(obs);
    if state.iter().any(|&v| v == V_UNKNOWN) {
        return None;
    }
    let paths = outer
        .memory
        .reachable_paths(&state, &GOAL, tried, 3);
    if paths.is_empty() {
        return None;
    }
    let mut ops = Vec::new();
    for dag in &paths[0].1 {
        ops.extend(dag.ops.iter().copied());
    }
    Some(ops)
}

/// Inner loop with procedural memory. Switches reproduce the paper's
/// Table 4 ablations: fixed_schema / no_reprojection live on the outer
/// loop; no_links (recall ignores states) and no_refinement (skip the
/// initial plan refinement and the replan on new information, keep
/// online revision) live here.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetaDecompAgent {
    pub no_links: bool,
    pub no_refinement: bool,
}

impl MetaDecompAgent {
    pub fn new() -> Self {
        Self {
            no_links: false,
            no_refinement: false,
        }
    }

    pub fn recall(&self, outer: &OuterLoop, obs: &[u8; 6], tried: &HashSet<Op>) -> Option<Vec<Op>> {
        if self.no_links {
            // Ablation: procedures recalled without state indexing --
            // among methods whose first op is applicable, not yet
            // tried, and not already satisfied, take the best
            // supported one. State-blind, so it cannot tell clean
            // from scrub apart.
            let mut best: Option<&TransitionDag> = None;
            let mut best_support: isize = -1;
            for (_, dags) in &outer.memory.methods {
                for dag in dags {
                    if dag.ops.is_empty() {
                        continue;
                    }
                    let first = dag.ops[0];
                    if tried.contains(&first) || effect_satisfied(first, obs) {
                        continue;
                    }
                    if !applicable(first, obs) {
                        continue;
                    }
                    let sup = outer.memory.support_count(dag) as isize;
                    if sup > best_support {
                        best_support = sup;
                        best = Some(dag);
                    }
                }
            }
            return best.map(|dag| dag.ops.clone());
        }
        recall_ops(outer, obs, tried)
    }

    /// Refine the remaining plan with the memory: drop operations
    /// whose effects already hold, then if a recalled method covers
    /// the remaining work, splice it in from the first shared
    /// operation. Returns (new_plan, token_cost).
    pub fn replan(
        &self,
        outer: &OuterLoop,
        plan: Vec<Op>,
        obs: &[u8; 6],
        tried: &HashSet<Op>,
    ) -> (Vec<Op>, u32) {
        if self.no_refinement {
            return (plan, 0);
        }
        let plan: Vec<Op> = plan
            .into_iter()
            .filter(|op| !effect_satisfied(*op, obs))
            .collect();
        let mem_ops = match self.recall(outer, obs, tried) {
            Some(ops) => ops,
            None => return (plan, 0),
        };
        // Never re-insert operations whose effects already hold: under
        // a coarse schema the recalled method cannot tell that its
        // leading operations are already done, and splicing them back
        // in loops forever on the same step.
        let mem_ops: Vec<Op> = mem_ops
            .into_iter()
            .filter(|op| !effect_satisfied(*op, obs))
            .collect();
        if mem_ops.is_empty() {
            return (plan, 0);
        }
        for (i, op) in plan.iter().enumerate() {
            if mem_ops.contains(op) {
                let mut new_plan: Vec<Op> = plan[..i].to_vec();
                for o in &mem_ops {
                    if !plan[..i].contains(o) {
                        new_plan.push(*o);
                    }
                }
                if new_plan != plan {
                    return (new_plan, TOKEN_REFINE);
                }
                return (plan, 0);
            }
        }
        let mut new_plan = mem_ops;
        new_plan.extend(plan);
        (new_plan, TOKEN_REFINE)
    }

    /// On stalled progress: recall shortest paths from the exact
    /// projected state and return the revised continuation, excluding
    /// operations already tried and failed at this state and
    /// operations whose effects already hold.
    pub fn revise(
        &self,
        outer: &OuterLoop,
        obs: &[u8; 6],
        tried: &HashSet<Op>,
    ) -> (Option<Vec<Op>>, u32) {
        if let Some(mem_ops) = self.recall(outer, obs, tried) {
            let rest: Vec<Op> = mem_ops
                .into_iter()
                .filter(|o| !tried.contains(o) && !effect_satisfied(*o, obs))
                .collect();
            if !rest.is_empty() {
                return (Some(rest), TOKEN_REVISE);
            }
        }
        (None, 0)
    }

    pub fn run(
        &self,
        outer: &OuterLoop,
        task: &Task,
        seed: u64,
        trace: Option<&mut Vec<TraceStep>>,
    ) -> RunResult {
        let mut trace = trace;
        let mut env = Env::new(task.clone(), seed);
        let mut obs = env.observe();
        let mut tokens = TOKEN_PLAN;
        let mut calls = 1u32;
        let empty_tried: HashSet<Op> = HashSet::new();
        let (plan0, cost) = self.replan(outer, task.base_plan(), &obs, &empty_tried);
        let mut plan = plan0;
        tokens += cost;
        if cost > 0 {
            calls += 1;
        }
        let mut tried: HashSet<Op> = HashSet::new();
        let mut stall = 0usize;
        let mut idx = 0usize;
        while env.steps < MAX_STEPS {
            if idx >= plan.len() {
                let (revised, cost) = self.revise(outer, &obs, &tried);
                tokens += cost;
                if cost > 0 {
                    calls += 1;
                }
                if let Some(rev) = revised {
                    plan = rev;
                    idx = 0;
                    continue;
                }
                let mut remaining: Vec<Op> = ALL_OPS
                    .iter()
                    .copied()
                    .filter(|o| {
                        applicable(*o, &obs)
                            && !tried.contains(o)
                            && !effect_satisfied(*o, &obs)
                    })
                    .collect();
                if remaining.is_empty() {
                    tried.clear();
                    remaining = ALL_OPS
                        .iter()
                        .copied()
                        .filter(|o| applicable(*o, &obs) && !effect_satisfied(*o, &obs))
                        .collect();
                }
                if remaining.is_empty() {
                    break;
                }
                plan = vec![remaining[0]];
                idx = 0;
            }
            let op = plan[idx];
            idx += 1;
            let obs_before = obs;
            let (new_obs, ok, done) = env.step(op);
            obs = new_obs;
            if let Some(t) = trace.as_mut() {
                t.push((op, obs_before, obs, ok));
            }
            tokens += TOKEN_ACT;
            calls += 1;
            if done {
                return RunResult {
                    success: true,
                    steps: env.steps,
                    tokens,
                    calls,
                };
            }
            if ok {
                stall = 0;
                tried.clear();
                let rest = plan[idx..].to_vec();
                let (p, cost) = self.replan(outer, rest, &obs, &tried);
                plan = p;
                tokens += cost;
                if cost > 0 {
                    calls += 1;
                }
                idx = 0;
            } else {
                stall += 1;
                tried.insert(op);
                if stall >= 2 {
                    let (revised, cost) = self.revise(outer, &obs, &tried);
                    tokens += cost;
                    if cost > 0 {
                        calls += 1;
                    }
                    if let Some(rev) = revised {
                        plan = rev;
                        idx = 0;
                    }
                    stall = 0;
                }
            }
        }
        RunResult {
            success: false,
            steps: env.steps,
            tokens,
            calls,
        }
    }
}

/// ReAct analogue: no decomposition, no memory. At each step the
/// agent thinks (one call) and then acts greedily: the first operation
/// whose preconditions hold in the current observation, in canonical
/// order, retrying failed operations. Without memory it cannot know
/// which cleaning operation a task needs until one fails.
pub fn react_agent(task: &Task, seed: u64) -> RunResult {
    let mut env = Env::new(task.clone(), seed);
    let mut obs = env.observe();
    let mut tokens = 0u32;
    let mut calls = 0u32;
    let mut tried: HashSet<Op> = HashSet::new();
    while env.steps < MAX_STEPS {
        tokens += TOKEN_THINK + TOKEN_ACT;
        calls += 2;
        let mut nxt: Option<Op> = None;
        for op in ALL_OPS {
            if applicable(op, &obs) && !tried.contains(&op) && !effect_satisfied(op, &obs) {
                nxt = Some(op);
                break;
            }
        }
        let op = match nxt {
            Some(op) => op,
            None => {
                tried.clear();
                continue;
            }
        };
        let (new_obs, ok, done) = env.step(op);
        obs = new_obs;
        if done {
            return RunResult {
                success: true,
                steps: env.steps,
                tokens,
                calls,
            };
        }
        if !ok {
            tried.insert(op);
        }
    }
    RunResult {
        success: false,
        steps: env.steps,
        tokens,
        calls,
    }
}

/// MPO analogue: the cached decomposition, executed in order, with
/// retries but no memory and no revision on stall. When the cached
/// plan is wrong for the task (mislabeled type), place fails and the
/// agent stalls out.
pub fn cached_plan_agent(task: &Task, seed: u64) -> RunResult {
    let mut env = Env::new(task.clone(), seed);
    let _obs = env.observe();
    let mut tokens = TOKEN_PLAN;
    let mut calls = 1u32;
    let plan = task.base_plan();
    let mut idx = 0usize;
    let mut fails = 0usize;
    while env.steps < MAX_STEPS {
        if idx >= plan.len() {
            break;
        }
        let op = plan[idx];
        let (_obs, ok, done) = env.step(op);
        tokens += TOKEN_ACT;
        calls += 1;
        if done {
            return RunResult {
                success: true,
                steps: env.steps,
                tokens,
                calls,
            };
        }
        if ok {
            idx += 1;
            fails = 0;
        } else {
            fails += 1;
            if fails >= 2 {
                idx += 1;
                fails = 0;
            }
        }
    }
    RunResult {
        success: false,
        steps: env.steps,
        tokens,
        calls,
    }
}

// ---------------------------------------------------------------------------
// Experiment: train the outer loop, then evaluate all methods on the same
// tasks with paired draws (identical task stream and per-task seeds).
// ---------------------------------------------------------------------------

/// Outer-loop training: run the inner loop on training tasks; each
/// round's successful episodes feed one outer update (paper Sec. 4.1:
/// two successful episodes per regular memory update).
pub fn train_memory(
    outer: &mut OuterLoop,
    n_rounds: usize,
    tasks_per_round: usize,
    seed: u64,
    kinds: &[KindSpec],
) {
    let agent = MetaDecompAgent::new();
    for r in 0..n_rounds {
        let tasks = make_tasks(
            tasks_per_round,
            seed.wrapping_mul(1000).wrapping_add(r as u64),
            kinds,
            0.5,
        );
        let mut successes: Vec<Vec<TraceStep>> = Vec::new();
        for (i, task) in tasks.iter().enumerate() {
            let mut trace: Vec<TraceStep> = Vec::new();
            let result = agent.run(
                outer,
                task,
                seed
                    .wrapping_mul(100_000)
                    .wrapping_add((r * 100 + i) as u64),
                Some(&mut trace),
            );
            if result.success {
                successes.push(trace);
            }
        }
        // Prefer diverse evidence: take up to EPISODES_PER_UPDATE
        // successful episodes, preferring ones whose operation set
        // differs from those already chosen, so one round can teach
        // both cleaning methods instead of the same easy task twice.
        let mut chosen: Vec<Vec<TraceStep>> = Vec::new();
        let mut chosen_opsets: Vec<BTreeSet<Op>> = Vec::new();
        for trace in &successes {
            let opset: BTreeSet<Op> =
                trace.iter().map(|(op, _, _, _)| *op).collect();
            if chosen.len() >= EPISODES_PER_UPDATE {
                break;
            }
            if chosen_opsets.contains(&opset) && chosen.len() + 1 < successes.len() {
                continue;
            }
            chosen.push(trace.clone());
            chosen_opsets.push(opset);
        }
        if !chosen.is_empty() {
            outer.update(&chosen);
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MethodStats {
    pub success_rate: f64,
    pub mean_tokens: f64,
    pub mean_steps: f64,
    pub n: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MemoryStats {
    pub schema_fields: Vec<String>,
    pub expansions: Vec<String>,
    pub n_methods: usize,
    pub n_states: usize,
    pub fixed_schema_fields: Vec<String>,
    pub noreproj_methods: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExperimentResults {
    pub methods: BTreeMap<String, MethodStats>,
    pub memory: MemoryStats,
    pub seed: u64,
    pub n_tasks: usize,
}

/// Evaluate every method on the same tasks (paired draws). Returns a
/// dict of per-method aggregates plus memory statistics.
pub fn run_experiment(n_tasks: usize, n_train_rounds: usize, seed: u64) -> ExperimentResults {
    let tasks = make_tasks(n_tasks, seed, &DEFAULT_KINDS, 0.5);
    let mut full_outer = OuterLoop::new();
    train_memory(
        &mut full_outer,
        n_train_rounds,
        TRAIN_TASKS_PER_ROUND,
        seed,
        &DEFAULT_KINDS,
    );
    let mut fixed_outer = OuterLoop::with_switches(true, false);
    train_memory(
        &mut fixed_outer,
        n_train_rounds,
        TRAIN_TASKS_PER_ROUND,
        seed,
        &DEFAULT_KINDS,
    );
    let mut noreproj_outer = OuterLoop::with_switches(false, true);
    train_memory(
        &mut noreproj_outer,
        n_train_rounds,
        TRAIN_TASKS_PER_ROUND,
        seed,
        &DEFAULT_KINDS,
    );

    let configs: Vec<(&str, MetaDecompAgent, u8)> = vec![
        ("metadecomp", MetaDecompAgent::new(), 0),
        ("react", MetaDecompAgent::new(), 1),
        ("cached_plan", MetaDecompAgent::new(), 2),
        (
            "fixed_schema",
            MetaDecompAgent::new(),
            3,
        ),
        (
            "no_reprojection",
            MetaDecompAgent::new(),
            4,
        ),
        (
            "no_links",
            MetaDecompAgent {
                no_links: true,
                no_refinement: false,
            },
            5,
        ),
        (
            "no_refinement",
            MetaDecompAgent {
                no_links: false,
                no_refinement: true,
            },
            6,
        ),
    ];
    let mut results: BTreeMap<String, MethodStats> = BTreeMap::new();
    for (name, agent, mode) in configs {
        let mut succ = 0usize;
        let mut tokens = 0u64;
        let mut steps = 0usize;
        for (i, task) in tasks.iter().enumerate() {
            let tseed = seed.wrapping_mul(1_000_003).wrapping_add(i as u64);
            let r = match mode {
                1 => react_agent(task, tseed),
                2 => cached_plan_agent(task, tseed),
                3 => agent.run(&fixed_outer, task, tseed, None),
                4 => agent.run(&noreproj_outer, task, tseed, None),
                _ => agent.run(&full_outer, task, tseed, None),
            };
            succ += r.success as usize;
            tokens += r.tokens as u64;
            steps += r.steps;
        }
        results.insert(
            name.to_string(),
            MethodStats {
                success_rate: succ as f64 / n_tasks as f64,
                mean_tokens: tokens as f64 / n_tasks as f64,
                mean_steps: steps as f64 / n_tasks as f64,
                n: n_tasks,
            },
        );
    }
    let memory = MemoryStats {
        schema_fields: full_outer
            .schema
            .fields
            .iter()
            .map(|&f| field_name(f).to_string())
            .collect(),
        expansions: full_outer
            .expansions
            .iter()
            .map(|&f| field_name(f).to_string())
            .collect(),
        n_methods: full_outer.memory.n_methods(),
        n_states: full_outer.memory.n_states(),
        fixed_schema_fields: fixed_outer
            .schema
            .fields
            .iter()
            .map(|&f| field_name(f).to_string())
            .collect(),
        noreproj_methods: noreproj_outer.memory.n_methods(),
    };
    ExperimentResults {
        methods: results,
        memory,
        seed,
        n_tasks,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TransferStats {
    pub visible: f64,
    pub hidden: f64,
    pub delta_pp: f64,
    pub visible_tokens: f64,
    pub hidden_tokens: f64,
}

/// Table 7 analogue: train one memory on dirt-A standard tasks only,
/// then evaluate the MetaDecomp agent with that memory visible vs
/// hidden (empty memory) on three test families: high coverage
/// (dirt-A standard), partial coverage (dirt-B standard), low coverage
/// (heat family, whose operation is absent from the memory).
pub fn run_transfer_experiment(n_tasks: usize, seed: u64) -> BTreeMap<String, TransferStats> {
    let mut outer = OuterLoop::new();
    train_memory(
        &mut outer,
        N_TRAIN_ROUNDS,
        TRAIN_TASKS_PER_ROUND,
        seed,
        &[KindSpec::A],
    );
    let agent = MetaDecompAgent::new();
    let hidden_outer = OuterLoop::new();
    let hidden = MetaDecompAgent::new();
    let mut out: BTreeMap<String, TransferStats> = BTreeMap::new();
    let families: [(&str, &[KindSpec], u64); 3] = [
        ("high", &[KindSpec::A], 11),
        ("partial", &[KindSpec::Ac], 22),
        ("low", &[KindSpec::Heat], 33),
    ];
    for (name, kinds, offset) in families {
        let tasks = make_tasks(n_tasks, seed.wrapping_add(offset), kinds, 0.5);
        let mut vis_succ = 0usize;
        let mut vis_tokens = 0u64;
        let mut hid_succ = 0usize;
        let mut hid_tokens = 0u64;
        for (i, task) in tasks.iter().enumerate() {
            let tseed = seed.wrapping_mul(1_000_003).wrapping_add(i as u64);
            let vr = agent.run(&outer, task, tseed, None);
            let hr = hidden.run(&hidden_outer, task, tseed, None);
            vis_succ += vr.success as usize;
            vis_tokens += vr.tokens as u64;
            hid_succ += hr.success as usize;
            hid_tokens += hr.tokens as u64;
        }
        let vis = vis_succ as f64 / n_tasks as f64;
        let hid = hid_succ as f64 / n_tasks as f64;
        out.insert(
            name.to_string(),
            TransferStats {
                visible: vis,
                hidden: hid,
                delta_pp: (vis - hid) * 100.0,
                visible_tokens: vis_tokens as f64 / n_tasks as f64,
                hidden_tokens: hid_tokens as f64 / n_tasks as f64,
            },
        );
    }
    out
}
