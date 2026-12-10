//! TMerge (arXiv:2612.14219) -- Rust port of
//! `src/arxiv_lab/multiagent/tmerge.py`.
//!
//! Concurrent agents work on forks of a shared workspace (integer cells).
//! Naive merge applies recorded fork writes blindly (last-writer-wins);
//! TMerge replays each agent in serial order on the latest committed
//! workspace, re-executing cheap tool calls and reusing each recorded
//! model reply iff the rebuilt model-input hash is unchanged, else
//! re-calling the (deterministic) model on the rebuilt input.
//!
//! Std only. Hash encoding and model function are byte-identical to the
//! Python version (parity-tested against `parity_cases.txt`).

pub const MODEL_COST: i64 = 100;
pub const TOOL_COST: i64 = 1;
const MOD: i64 = 1_000_003;

#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub read_keys: Vec<usize>,
    pub write_key: usize,
    pub salt: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AgentTask {
    pub agent_id: i64,
    pub steps: Vec<Step>,
}

#[derive(Clone, Debug)]
pub struct RecordedStep {
    pub input_hash: u64,
    pub reply: i64,
    pub write_key: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MergeResult {
    pub final_ws: Vec<i64>,
    pub model_calls: i64,
    pub merge_model_calls: i64,
    pub reused: i64,
    pub tool_calls: i64,
    pub wall_cost: i64,
}

/// FNV-1a 64-bit over the canonical model-input encoding (same as Python:
/// decimal fields separated by ',').
pub fn input_hash(
    agent_id: i64,
    step_idx: usize,
    step: &Step,
    read_values: &[i64],
    prev_reply: i64,
) -> u64 {
    let mut parts: Vec<i64> = vec![
        agent_id,
        step_idx as i64,
        step.salt,
        step.write_key as i64,
        prev_reply,
    ];
    parts.extend(step.read_keys.iter().map(|&k| k as i64));
    parts.push(-777);
    parts.extend_from_slice(read_values);
    let mut h: u64 = 0xCBF29CE484222325;
    for p in parts {
        for b in p.to_string().bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001B3);
        }
        h ^= 0x2C;
        h = h.wrapping_mul(0x100000001B3);
    }
    h
}

pub fn model_reply(
    agent_id: i64,
    step_idx: usize,
    step: &Step,
    read_values: &[i64],
    prev_reply: i64,
) -> i64 {
    let mut total: i64 = step.salt * 17
        + agent_id * 131
        + step_idx as i64 * 7
        + prev_reply * 5
        + step.write_key as i64 * 3;
    for (i, v) in read_values.iter().enumerate() {
        total += (i as i64 + 3) * v;
    }
    total.rem_euclid(MOD)
}

fn run_task(task: &AgentTask, ws: &mut [i64]) -> Vec<RecordedStep> {
    let mut trace = Vec::with_capacity(task.steps.len());
    let mut prev: i64 = -1;
    for (idx, step) in task.steps.iter().enumerate() {
        let read_values: Vec<i64> = step.read_keys.iter().map(|&k| ws[k]).collect();
        let h = input_hash(task.agent_id, idx, step, &read_values, prev);
        let reply = model_reply(task.agent_id, idx, step, &read_values, prev);
        ws[step.write_key] = reply;
        trace.push(RecordedStep {
            input_hash: h,
            reply,
            write_key: step.write_key,
        });
        prev = reply;
    }
    trace
}

fn total_steps(tasks: &[AgentTask]) -> i64 {
    tasks.iter().map(|t| t.steps.len() as i64).sum()
}

fn concurrent_wall(tasks: &[AgentTask]) -> i64 {
    tasks.iter().map(|t| t.steps.len() as i64).max().unwrap_or(0)
        * (MODEL_COST + TOOL_COST)
}

pub fn serial_execute(tasks: &[AgentTask], initial: &[i64]) -> MergeResult {
    let mut ws = initial.to_vec();
    for task in tasks {
        run_task(task, &mut ws);
    }
    let n = total_steps(tasks);
    MergeResult {
        final_ws: ws,
        model_calls: n,
        merge_model_calls: 0,
        reused: 0,
        tool_calls: n,
        wall_cost: n * (MODEL_COST + TOOL_COST),
    }
}

pub fn concurrent_traces(tasks: &[AgentTask], initial: &[i64]) -> Vec<Vec<RecordedStep>> {
    tasks
        .iter()
        .map(|task| {
            let mut fork = initial.to_vec();
            run_task(task, &mut fork)
        })
        .collect()
}

pub fn naive_merge(tasks: &[AgentTask], initial: &[i64]) -> MergeResult {
    let traces = concurrent_traces(tasks, initial);
    let mut ws = initial.to_vec();
    for trace in &traces {
        for rec in trace {
            ws[rec.write_key] = rec.reply;
        }
    }
    let n = total_steps(tasks);
    MergeResult {
        final_ws: ws,
        model_calls: n,
        merge_model_calls: 0,
        reused: n,
        tool_calls: 2 * n,
        wall_cost: concurrent_wall(tasks) + n * TOOL_COST,
    }
}

pub fn tmerge(tasks: &[AgentTask], initial: &[i64]) -> MergeResult {
    let traces = concurrent_traces(tasks, initial);
    let mut ws = initial.to_vec();
    let mut recalls: i64 = 0;
    let mut reused: i64 = 0;
    for (task, trace) in tasks.iter().zip(traces.iter()) {
        let mut prev: i64 = -1;
        for (idx, (step, rec)) in task.steps.iter().zip(trace.iter()).enumerate() {
            let read_values: Vec<i64> =
                step.read_keys.iter().map(|&k| ws[k]).collect();
            let h = input_hash(task.agent_id, idx, step, &read_values, prev);
            let reply = if h == rec.input_hash {
                reused += 1;
                rec.reply
            } else {
                recalls += 1;
                model_reply(task.agent_id, idx, step, &read_values, prev)
            };
            ws[step.write_key] = reply;
            prev = reply;
        }
    }
    let n = total_steps(tasks);
    MergeResult {
        final_ws: ws,
        model_calls: n + recalls,
        merge_model_calls: recalls,
        reused,
        tool_calls: 2 * n,
        wall_cost: concurrent_wall(tasks) + n * TOOL_COST + recalls * MODEL_COST,
    }
}

/// Deterministic xorshift64* RNG for tests/verify (own stream; the
/// Python experiment uses `random.Random`, so internal-suite numbers
/// are structurally mirrored, not identical draws).
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    /// Uniform in [0, n).
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
    /// Uniform in [lo, hi] inclusive.
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }
    pub fn chance(&mut self, p: f64) -> bool {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 <= p
    }
}

/// Same group generator shape as the Python experiment: 2-5 agents,
/// 4-10 steps, 4 hot keys + 6 private keys/agent, key drawn from the
/// hot set with probability `p_conflict`.
pub fn make_group(rng: &mut Rng, p_conflict: f64) -> (Vec<AgentTask>, Vec<i64>) {
    const HOT: usize = 4;
    const PRIVATE: usize = 6;
    let n_agents = rng.range(2, 5) as usize;
    let initial: Vec<i64> = (0..HOT + PRIVATE * n_agents)
        .map(|_| rng.range(0, 99))
        .collect();
    let mut tasks = Vec::new();
    for a in 0..n_agents {
        let pick = |rng: &mut Rng| -> usize {
            if rng.chance(p_conflict) {
                rng.below(HOT as u64) as usize
            } else {
                HOT + PRIVATE * a + rng.below(PRIVATE as u64) as usize
            }
        };
        let n_steps = rng.range(4, 10) as usize;
        let mut steps = Vec::new();
        for _ in 0..n_steps {
            let n_reads = rng.range(1, 3) as usize;
            let read_keys: Vec<usize> = (0..n_reads).map(|_| pick(rng)).collect();
            let write_key = pick(rng);
            steps.push(Step {
                read_keys,
                write_key,
                salt: rng.range(0, 999),
            });
        }
        tasks.push(AgentTask {
            agent_id: a as i64,
            steps,
        });
    }
    (tasks, initial)
}
