//! Pessimistic process supervision for multi-step reasoning traces.
//!
//! Rust port of `arxiv_lab.agent.pessimistic_prm` (arXiv:2612.04036,
//! "Pessimistic Process Supervision for Medical Reasoning", Ghebriout
//! et al., LORIA, 2026), pure std, no external crates, no network.
//!
//! The mechanism: each reasoning step gets one of three labels --
//! CORRECT, ERROR (introduces a new error), INHERITED (continues an
//! earlier error) -- and INHERITED steps carry a source index pointing
//! at the earlier step where the error began. Step score r_t =
//! p_t(CORRECT); a step is flagged when r_t < tau; a trace scores
//! min_t r_t. SC+RM sums trace scores by final answer. Revision
//! restarts at the predicted source of the last flagged step (or at
//! the step itself if it is predicted ERROR), NOT at the first flagged
//! step. Baselines: binary (l_t = 1[c_t = CORRECT]) and naive
//! pessimistic (y_t = prod_{j<=t} l_j).
//!
//! Deliberate divergences from Python: none in the mechanism. The
//! only differences are representational: predictions are plain
//! structs (no dicts), answers are `char`, the RNG is xorshift64*
//! (Python uses `random.Random`; the two streams are NOT identical,
//! so cross-language equality is checked by the parity sweep over
//! explicit cases, not by shared seeds).

pub const CORRECT: u8 = 0;
pub const ERROR: u8 = 1;
pub const INHERITED: u8 = 2;

/// Maximum steps per trace in the paper (M = 9, 3-9 steps per trace).
pub const MAX_STEPS: usize = 9;

/// One step's PRM prediction: label probabilities
/// (p_correct, p_error, p_inherited) and source probabilities q_t(k)
/// for k in 0..n (masked to k < t; entries k >= t are 0).
#[derive(Clone, Debug)]
pub struct Prediction {
    pub label_probs: [f64; 3],
    pub source_probs: Vec<f64>,
}

/// Minimal deterministic RNG (xorshift64*). Uniforms are
/// (x >> 11) * 2^-53, as in CPython's `random()` bit layout.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        // SplitMix64-style seeding so seed 0 still works.
        let mut z = seed.wrapping_add(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        Rng(z ^ (z >> 31))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545f4914f6cdd1d)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    /// Uniform in [a, b).
    pub fn uniform_range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.uniform()
    }

    /// Uniform integer in [0, n).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }

    /// Uniform integer in [lo, hi] (inclusive).
    pub fn randint(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.below(hi - lo + 1)
    }
}

/// r_t = p_t(CORRECT), the paper's per-step score.
pub fn step_score(label_probs: &[f64; 3]) -> f64 {
    label_probs[CORRECT as usize]
}

/// Trace score = min_t r_t (paper Sec. 2). Empty trace scores 0.
pub fn trace_score(label_probs_list: &[[f64; 3]]) -> f64 {
    if label_probs_list.is_empty() {
        return 0.0;
    }
    label_probs_list
        .iter()
        .map(step_score)
        .fold(f64::INFINITY, f64::min)
}

/// Indices t with r_t < tau, in order.
pub fn flagged_steps(label_probs_list: &[[f64; 3]], tau: f64) -> Vec<usize> {
    label_probs_list
        .iter()
        .enumerate()
        .filter(|(_, p)| step_score(p) < tau)
        .map(|(t, _)| t)
        .collect()
}

/// argmax_c p_t(c); ties resolve to the lowest label index.
pub fn predicted_label(label_probs: &[f64; 3]) -> u8 {
    let mut best = CORRECT;
    let mut best_p = label_probs[CORRECT as usize];
    for c in [ERROR, INHERITED] {
        if label_probs[c as usize] > best_p {
            best = c;
            best_p = label_probs[c as usize];
        }
    }
    best
}

/// argmax_{k<t} q_t(k); None if no earlier step exists.
pub fn predicted_source(source_probs: &[f64], t: usize) -> Option<usize> {
    if t == 0 {
        return None;
    }
    let mut best = 0usize;
    let mut best_q = source_probs[0];
    for k in 1..t {
        if source_probs[k] > best_q {
            best = k;
            best_q = source_probs[k];
        }
    }
    Some(best)
}

/// Where revision restarts (0-based step index), or None if nothing
/// is flagged. `rule` is "predicted_source" (paper) or "first_error".
pub fn restart_point(predictions: &[Prediction], tau: f64, rule: &str) -> Option<usize> {
    let probs: Vec<[f64; 3]> = predictions.iter().map(|p| p.label_probs).collect();
    let flagged = flagged_steps(&probs, tau);
    if flagged.is_empty() {
        return None;
    }
    match rule {
        "first_error" => Some(flagged[0]),
        "predicted_source" => {
            let t = *flagged.last().unwrap();
            if predicted_label(&predictions[t].label_probs) == INHERITED {
                match predicted_source(&predictions[t].source_probs, t) {
                    Some(src) => Some(src),
                    None => Some(t),
                }
            } else {
                Some(t)
            }
        }
        _ => panic!("unknown rule: {}", rule),
    }
}

/// Binary target l_t = 1[c_t = CORRECT] (paper Sec. 3).
pub fn derive_binary_labels(ref_labels: &[u8]) -> Vec<u8> {
    ref_labels
        .iter()
        .map(|&c| if c == CORRECT { 1 } else { 0 })
        .collect()
}

/// Naive pessimistic target y_t = prod_{j<=t} l_j (paper Sec. 3).
pub fn derive_naive_labels(ref_labels: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ref_labels.len());
    let mut running: u8 = 1;
    for &c in ref_labels {
        running &= if c == CORRECT { 1 } else { 0 };
        out.push(running);
    }
    out
}

/// F1 for error detection: positive class = ERROR or INHERITED;
/// a step counts as predicted-positive iff it is flagged (r_t < tau).
/// Returns (f1, precision, recall, tp, fp, fn).
pub fn error_detection_f1(ref_labels: &[u8], flagged: &[usize]) -> (f64, f64, f64, u64, u64, u64) {
    let flagged_set: Vec<bool> = {
        let mut v = vec![false; ref_labels.len()];
        for &t in flagged {
            if t < v.len() {
                v[t] = true;
            }
        }
        v
    };
    let (mut tp, mut fp, mut fn_) = (0u64, 0u64, 0u64);
    for (t, &c) in ref_labels.iter().enumerate() {
        let pos = c == ERROR || c == INHERITED;
        let pred_pos = flagged_set[t];
        if pos && pred_pos {
            tp += 1;
        } else if pos {
            fn_ += 1;
        } else if pred_pos {
            fp += 1;
        }
    }
    let precision = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
    let recall = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };
    (f1, precision, recall, tp, fp, fn_)
}

fn f1_binary(ref_pos: &[bool], pred_pos: &[bool]) -> f64 {
    let mut tp = 0u64;
    let mut fp = 0u64;
    let mut fn_ = 0u64;
    for (r, p) in ref_pos.iter().zip(pred_pos.iter()) {
        match (r, p) {
            (true, true) => tp += 1,
            (false, true) => fp += 1,
            (true, false) => fn_ += 1,
            (false, false) => {}
        }
    }
    let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
    let rec = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
    if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 }
}

/// Macro-F1 over the three labels, predicted by argmax p_t(c).
pub fn macro_f1(ref_labels: &[u8], pred_labels: &[u8]) -> f64 {
    let mut sum = 0.0;
    for lab in [CORRECT, ERROR, INHERITED] {
        let ref_pos: Vec<bool> = ref_labels.iter().map(|&c| c == lab).collect();
        let pred_pos: Vec<bool> = pred_labels.iter().map(|&c| c == lab).collect();
        sum += f1_binary(&ref_pos, &pred_pos);
    }
    sum / 3.0
}

/// Fraction of reference INHERITED steps where BOTH the predicted
/// label is INHERITED and the predicted source equals the reference
/// source (paper App. D). 0.0 when there are no inherited steps.
pub fn inherited_accuracy(
    ref_labels: &[u8],
    ref_sources: &[Option<usize>],
    pred_labels: &[u8],
    pred_sources: &[Option<usize>],
) -> f64 {
    let (mut n, mut correct) = (0u64, 0u64);
    for (t, &c) in ref_labels.iter().enumerate() {
        if c != INHERITED {
            continue;
        }
        n += 1;
        if pred_labels[t] == INHERITED && pred_sources[t] == ref_sources[t] {
            correct += 1;
        }
    }
    if n > 0 { correct as f64 / n as f64 } else { 0.0 }
}

/// Fraction of reference INHERITED steps with the correct source
/// index, regardless of the predicted label (paper App. D).
/// `subset` optionally restricts to a set of step indices (e.g. the
/// initially-undetected ones). 0.0 when the denominator is empty.
pub fn source_accuracy(
    ref_labels: &[u8],
    ref_sources: &[Option<usize>],
    pred_sources: &[Option<usize>],
    subset: Option<&[bool]>,
) -> f64 {
    let (mut n, mut correct) = (0u64, 0u64);
    for (t, &c) in ref_labels.iter().enumerate() {
        if c != INHERITED {
            continue;
        }
        if let Some(s) = subset {
            if !s[t] {
                continue;
            }
        }
        n += 1;
        if pred_sources[t] == ref_sources[t] {
            correct += 1;
        }
    }
    if n > 0 { correct as f64 / n as f64 } else { 0.0 }
}

/// First-error / nearest-error source heuristics (paper App. D):
/// earliest / latest preceding step predicted ERROR; None if absent.
pub fn heuristic_source(predicted_labels: &[u8], t: usize, which: &str) -> Option<usize> {
    match which {
        "first" => (0..t).find(|&k| predicted_labels[k] == ERROR),
        "nearest" => (0..t).rev().find(|&k| predicted_labels[k] == ERROR),
        _ => panic!("unknown heuristic: {}", which),
    }
}

/// Source accuracy of a heuristic on reference inherited steps.
pub fn heuristic_source_accuracy(
    ref_labels: &[u8],
    ref_sources: &[Option<usize>],
    pred_labels: &[u8],
    which: &str,
    subset: Option<&[bool]>,
) -> f64 {
    let (mut n, mut correct) = (0u64, 0u64);
    for (t, &c) in ref_labels.iter().enumerate() {
        if c != INHERITED {
            continue;
        }
        if let Some(s) = subset {
            if !s[t] {
                continue;
            }
        }
        n += 1;
        if heuristic_source(pred_labels, t, which) == ref_sources[t] {
            correct += 1;
        }
    }
    if n > 0 { correct as f64 / n as f64 } else { 0.0 }
}

/// SC+RM (paper Sec. 2): sum trace scores by final answer, select the
/// answer with the highest total. Ties break by the highest individual
/// trace score, then by first occurrence. None for an empty pool.
pub fn scrm_select(trace_scores: &[f64], answers: &[char]) -> Option<char> {
    if trace_scores.is_empty() {
        return None;
    }
    // (answer, total, best_single, first_seen), insertion order kept.
    let mut acc: Vec<(char, f64, f64, usize)> = Vec::new();
    for (i, (&s, &a)) in trace_scores.iter().zip(answers.iter()).enumerate() {
        match acc.iter_mut().find(|(aa, _, _, _)| *aa == a) {
            Some(e) => {
                e.1 += s;
                if s > e.2 {
                    e.2 = s;
                }
            }
            None => acc.push((a, s, s, i)),
        }
    }
    let mut best: Option<(char, f64, f64, usize)> = None;
    for e in acc {
        let better = match &best {
            None => true,
            Some((_, t, b, f)) => {
                e.1 > *t
                    || (e.1 == *t && e.2 > *b)
                    || (e.1 == *t && e.2 == *b && e.3 < *f)
            }
        };
        if better {
            best = Some(e);
        }
    }
    best.map(|(a, _, _, _)| a)
}

/// Simulate one revision of a trace from `restart` (0-based).
/// Returns the revised label list. `None` restart returns the trace
/// unchanged. Same repair model as Python: the regenerated suffix is
/// error-free with probability `fix_if_at_or_before_source` when
/// restart <= the earliest error, else `fix_if_after_source`,
/// multiplied by (1 - q_new_error) per regenerated step.
pub fn revise_trace(
    ref_labels: &[u8],
    restart: Option<usize>,
    rng: &mut Rng,
    fix_if_at_or_before_source: f64,
    fix_if_after_source: f64,
    q_new_error: f64,
) -> Vec<u8> {
    let restart = match restart {
        None => return ref_labels.to_vec(),
        Some(r) => r,
    };
    let err_steps: Vec<usize> = ref_labels
        .iter()
        .enumerate()
        .filter(|(_, &c)| c == ERROR)
        .map(|(t, _)| t)
        .collect();
    if err_steps.is_empty() {
        return ref_labels.to_vec();
    }
    let first_err = *err_steps.iter().min().unwrap();
    let mut p_fix = if restart <= first_err {
        fix_if_at_or_before_source
    } else {
        fix_if_after_source
    };
    p_fix *= (1.0 - q_new_error).powi((ref_labels.len() - restart) as i32);
    let mut revised: Vec<u8> = ref_labels[..restart].to_vec();
    if rng.uniform() < p_fix {
        revised.extend(std::iter::repeat_n(CORRECT, ref_labels.len() - restart));
    } else {
        revised.push(ERROR);
        revised.extend(std::iter::repeat_n(
            INHERITED,
            ref_labels.len() - restart - 1,
        ));
    }
    revised
}

/// True iff no step is ERROR or INHERITED.
pub fn trace_is_clean(labels: &[u8]) -> bool {
    labels.iter().all(|&c| c == CORRECT)
}

// ---------------------------------------------------------------------------
// Synthetic traces + simulated PRM (CPU-test support, not the mechanism)
// ---------------------------------------------------------------------------

/// Generate one synthetic trace with known ground-truth labels.
/// Markov chain mirroring the Python generator: p(new error per
/// step) 0.10, inherit 0.85, new error while active 0.05, else
/// correct (clears the active error). Returns (labels, sources).
pub fn generate_trace(rng: &mut Rng) -> (Vec<u8>, Vec<Option<usize>>) {
    let n_steps = rng.randint(3, MAX_STEPS);
    let mut labels = vec![CORRECT; n_steps];
    let mut sources: Vec<Option<usize>> = vec![None; n_steps];
    let mut active: Option<usize> = None;
    for t in 0..n_steps {
        match active {
            None => {
                if rng.uniform() < 0.10 {
                    labels[t] = ERROR;
                    active = Some(t);
                }
            }
            Some(a) => {
                let r = rng.uniform();
                if r < 0.85 {
                    labels[t] = INHERITED;
                    sources[t] = Some(a);
                } else if r < 0.90 {
                    labels[t] = ERROR;
                    active = Some(t);
                } else {
                    labels[t] = CORRECT;
                    active = None;
                }
            }
        }
    }
    (labels, sources)
}

/// Simulate a pessimistic PRM's predictions for one trace. Same
/// stated parameters as Python: detect_error 0.75, detect_inherited
/// 0.90, source_correct 0.84 (0.35 when the source was initially
/// undetected), label_confuse 0.35, correct false-flag 0.05.
/// `flag_draws` optionally supplies one uniform draw per step used
/// for the flag decision (persistent detectability across rounds).
pub fn simulate_prm(
    ref_labels: &[u8],
    ref_sources: &[Option<usize>],
    rng: &mut Rng,
    tau: f64,
    flag_draws: Option<&[f64]>,
) -> Vec<Prediction> {
    simulate_prm_params(
        ref_labels,
        ref_sources,
        rng,
        tau,
        0.75,
        0.90,
        0.84,
        0.35,
        0.35,
        0.05,
        flag_draws,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_prm_params(
    ref_labels: &[u8],
    ref_sources: &[Option<usize>],
    rng: &mut Rng,
    tau: f64,
    detect_error: f64,
    detect_inherited: f64,
    source_correct: f64,
    source_correct_undetected: f64,
    label_confuse: f64,
    correct_score_low: f64,
    flag_draws: Option<&[f64]>,
) -> Vec<Prediction> {
    let n = ref_labels.len();
    let mut preds = Vec::with_capacity(n);
    let mut flagged: Vec<bool> = Vec::with_capacity(n);
    for t in 0..n {
        let c = ref_labels[t];
        let draw = match flag_draws {
            Some(d) => d[t],
            None => rng.uniform(),
        };
        let is_flagged = match c {
            CORRECT => draw < correct_score_low,
            ERROR => draw < detect_error,
            _ => draw < detect_inherited,
        };
        flagged.push(is_flagged);
        let (p_correct, p_err, p_inh);
        if is_flagged {
            let mut pc = tau - rng.uniform_range(0.15, 0.45);
            if pc < 0.02 {
                pc = 0.02;
            }
            p_correct = pc;
            let rest = 1.0 - p_correct;
            if c == INHERITED {
                p_inh = rest * rng.uniform_range(0.55, 0.9);
                p_err = rest - p_inh;
            } else if c == ERROR {
                if rng.uniform() < label_confuse {
                    p_inh = rest * rng.uniform_range(0.55, 0.9);
                    p_err = rest - p_inh;
                } else {
                    p_err = rest * rng.uniform_range(0.55, 0.9);
                    p_inh = rest - p_err;
                }
            } else {
                p_err = rest * 0.5;
                p_inh = rest * 0.5;
            }
        } else {
            p_correct = tau + rng.uniform_range(0.05, 1.0 - tau - 0.05);
            let rest = 1.0 - p_correct;
            p_err = rest * 0.5;
            p_inh = rest * 0.5;
        }
        let label_probs = [p_correct, p_err, p_inh];
        // Source distribution.
        let mut source_probs = vec![0.0; n];
        if t > 0 {
            let p_src = if c == INHERITED {
                let src = ref_sources[t].unwrap();
                if flagged[src] {
                    source_correct
                } else {
                    source_correct_undetected
                }
            } else {
                0.0
            };
            if c == INHERITED && rng.uniform() < p_src {
                let src = ref_sources[t].unwrap();
                source_probs[src] = 0.7;
                let others: Vec<usize> = (0..t).filter(|&k| k != src).collect();
                if !others.is_empty() {
                    for k in others {
                        source_probs[k] = 0.3 / (t - 1) as f64;
                    }
                }
            } else {
                let wrong: Vec<usize> = if c == INHERITED {
                    let src = ref_sources[t].unwrap();
                    (0..t).filter(|&k| k != src).collect()
                } else {
                    (0..t).collect()
                };
                if wrong.is_empty() {
                    // t == 1 and the only earlier step IS the source.
                    source_probs[ref_sources[t].unwrap()] = 1.0;
                } else {
                    let pick = wrong[rng.below(wrong.len())];
                    source_probs[pick] = 0.7;
                    let rest_idx: Vec<usize> =
                        (0..t).filter(|&k| k != pick).collect();
                    if !rest_idx.is_empty() {
                        for k in rest_idx {
                            source_probs[k] = 0.3 / (t - 1) as f64;
                        }
                    }
                }
            }
        }
        preds.push(Prediction { label_probs, source_probs });
    }
    preds
}

/// Simulate a binary PRM: (p_correct, 1-p_correct, 0), detection 0.60.
pub fn simulate_binary_prm(ref_labels: &[u8], rng: &mut Rng, tau: f64) -> Vec<Prediction> {
    let n = ref_labels.len();
    let mut preds = Vec::with_capacity(n);
    for &c in ref_labels {
        let flagged = if c == CORRECT {
            rng.uniform() < 0.05
        } else {
            rng.uniform() < 0.60
        };
        let p_correct = if flagged {
            let mut pc = tau - rng.uniform_range(0.05, 0.35);
            if pc < 0.02 {
                pc = 0.02;
            }
            pc
        } else {
            tau + rng.uniform_range(0.05, 1.0 - tau - 0.05)
        };
        preds.push(Prediction {
            label_probs: [p_correct, 1.0 - p_correct, 0.0],
            source_probs: vec![0.0; n],
        });
    }
    preds
}

/// Simulate a naive pessimistic PRM: binary-style per-step
/// predictions (onset detection 0.85), but once any step is flagged
/// every later step is flagged too.
pub fn simulate_naive_prm(ref_labels: &[u8], rng: &mut Rng, tau: f64) -> Vec<Prediction> {
    let n = ref_labels.len();
    let mut preds = Vec::with_capacity(n);
    let mut seen_flag = false;
    for &c in ref_labels {
        let flagged = if c == CORRECT {
            rng.uniform() < 0.05
        } else {
            rng.uniform() < 0.85
        };
        let mut p_correct = if flagged {
            let mut pc = tau - rng.uniform_range(0.05, 0.35);
            if pc < 0.02 {
                pc = 0.02;
            }
            pc
        } else {
            tau + rng.uniform_range(0.05, 1.0 - tau - 0.05)
        };
        if step_score(&[p_correct, 1.0 - p_correct, 0.0]) < tau {
            seen_flag = true;
        }
        if seen_flag {
            p_correct = if tau - 0.1 > 0.02 { tau - 0.1 } else { 0.02 };
        }
        preds.push(Prediction {
            label_probs: [p_correct, 1.0 - p_correct, 0.0],
            source_probs: vec![0.0; n],
        });
    }
    preds
}
