//! Self-induced livelock in LLM agent harnesses (arXiv:2612.29384).
//! Rust port of `src/arxiv_lab/harness/livelock.py`; semantics are
//! identical (integer token counts, drop-oldest compaction, novelty
//! monitor). No deliberate divergences.
use std::collections::{HashSet, VecDeque};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Case {
    pub budget: i64,
    pub fixed: i64,
    pub summary0: i64,
    pub per_step: i64,
    pub file_sizes: Vec<i64>,
    pub steps: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimResult {
    pub outcome: &'static str, // finished | livelock | monitor_stopped
    pub turns: i64,
    pub tokens: i64,
    pub compactions: i64,
    pub steps_done: i64,
}

/// Analytic prediction: (finish, first_bad_step).
pub fn predict_finish(c: &Case) -> (bool, Option<i64>) {
    let need: i64 = c.file_sizes.iter().sum();
    for j in 0..c.steps {
        if c.fixed + c.summary0 + c.per_step * j + need > c.budget {
            return (false, Some(j));
        }
    }
    (true, None)
}

pub struct NoveltyMonitor {
    window: i64,
    seen: HashSet<(u8, i64)>, // (0=read,1=write, arg)
    stale: i64,
}

impl NoveltyMonitor {
    pub fn new(window: i64) -> Self {
        Self { window, seen: HashSet::new(), stale: 0 }
    }
    /// Returns true when the run should be stopped.
    pub fn observe(&mut self, is_write: bool, arg: i64) -> bool {
        let key = (is_write as u8, arg);
        if self.seen.contains(&key) {
            self.stale += 1;
        } else {
            self.seen.insert(key);
            self.stale = 0;
        }
        self.stale >= self.window
    }
}

pub fn simulate(c: &Case, max_turns: i64, monitor_window: Option<i64>) -> SimResult {
    let k = c.file_sizes.len();
    let mut present: VecDeque<usize> = VecDeque::new();
    let mut present_set: HashSet<usize> = HashSet::new();
    let mut steps_done: i64 = 0;
    let mut tokens: i64 = 0;
    let mut compactions: i64 = 0;
    let mut monitor = monitor_window.map(NoveltyMonitor::new);
    let ctx = |present: &VecDeque<usize>, steps_done: i64| -> i64 {
        c.fixed + c.summary0 + c.per_step * steps_done
            + present.iter().map(|&i| c.file_sizes[i]).sum::<i64>()
    };
    for turn in 1..=max_turns {
        if present_set.len() == k {
            tokens += ctx(&present, steps_done);
            steps_done += 1;
            present.clear();
            present_set.clear();
            if steps_done == c.steps {
                return SimResult { outcome: "finished", turns: turn, tokens,
                                   compactions, steps_done };
            }
            if let Some(m) = monitor.as_mut() {
                if m.observe(true, steps_done) {
                    return SimResult { outcome: "monitor_stopped", turns: turn,
                                       tokens, compactions, steps_done };
                }
            }
            continue;
        }
        let missing = (0..k).find(|i| !present_set.contains(i)).unwrap();
        present.push_back(missing);
        present_set.insert(missing);
        while ctx(&present, steps_done) > c.budget && !present.is_empty() {
            let old = present.pop_front().unwrap();
            present_set.remove(&old);
            compactions += 1;
        }
        tokens += ctx(&present, steps_done);
        if let Some(m) = monitor.as_mut() {
            if m.observe(false, missing as i64) {
                return SimResult { outcome: "monitor_stopped", turns: turn,
                                   tokens, compactions, steps_done };
            }
        }
    }
    SimResult { outcome: "livelock", turns: max_turns, tokens,
                compactions, steps_done }
}
