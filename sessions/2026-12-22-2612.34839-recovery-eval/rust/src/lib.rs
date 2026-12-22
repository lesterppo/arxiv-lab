//! Zero-dependency Rust port of `src/arxiv_lab/agent/recovery_eval.py`
//! (arXiv:2612.34839: "Same Agent, Different Conclusion: Why Recovery-Method
//! Evaluation Is Underspecified", Xing et al., 2026-12-21).

use std::collections::HashMap;

pub const TOKEN_UNIT: f64 = 10_000.0;
pub const DEFAULT_WINDOW_LO: f64 = 0.05;
pub const DEFAULT_WINDOW_HI: f64 = 0.60;
pub const DEFAULT_WINDOW_STEPS: usize = 2201;

#[derive(Clone, Debug, PartialEq)]
pub struct MethodStats {
    pub name: &'static str,
    pub accuracy: f64,
    pub tokens: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OwnedMethodStats {
    pub name: String,
    pub accuracy: f64,
    pub tokens: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HullVertex {
    pub name: String,
    pub accuracy: f64,
    pub tokens: f64,
    pub lam_lo: f64,
    pub lam_hi: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Prop1Result {
    pub m0: usize,
    pub u0: usize,
    pub m1: usize,
    pub u1: usize,
    pub delta_len: usize,
    pub hypothesis_holds: bool,
    pub exact_identity: bool,
    pub monotone_ok: bool,
    pub c0_equals_gold: bool,
    pub s0_exact: u8,
    pub s1_exact: u8,
    pub s0_prec: f64,
    pub s1_prec: f64,
    pub inverted_exact: bool,
}

#[derive(Clone, Debug)]
pub struct ReorderingBound {
    pub k_acc: String,
    pub k_cheap: String,
    pub lambda_star: Option<f64>,
    pub price_independent: bool,
}

#[derive(Clone, Debug)]
pub struct DualScoreResult {
    pub n: usize,
    pub triggered: usize,
    pub removed_exact: usize,
    pub counted_exact: usize,
    pub inverted: usize,
    pub rescued: usize,
    pub residual: isize,
    pub removed_score: f64,
    pub counted_score: f64,
    pub total_calls_removed: usize,
    pub total_calls_counted: usize,
}

/// Deterministic 64-bit PRNG matching the Python `SplitMix64` bit-for-bit.
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn next_range_usize(&mut self, upper: usize) -> usize {
        assert!(upper > 0, "upper must be positive");
        (self.next_u64() % (upper as u64)) as usize
    }
}

pub fn classify_rule_alpha(rule_name: &str) -> Result<u8, String> {
    match rule_name.trim().to_ascii_lowercase().as_str() {
        "bfcl_ast" | "geoagentbench_tool_selection" | "exact_match" | "precision" => Ok(1),
        "bfcl_multi_turn"
        | "geoagentbench_parameter_accuracy"
        | "tau2_bench_action_check"
        | "toolfailbench_outcome" => Ok(0),
        other => Err(format!("Unknown scoring rule: {other}")),
    }
}

pub fn policy_pi_sigma_alpha(alpha: u8) -> Result<&'static str, String> {
    match alpha {
        1 => Ok("decline_repair"),
        0 => Ok("repair_ladder_full"),
        _ => Err("alpha must be 0 or 1".to_string()),
    }
}

pub fn multiset_counts(calls: &[u32]) -> HashMap<u32, usize> {
    let mut map = HashMap::new();
    for &c in calls {
        *map.entry(c).or_insert(0) += 1;
    }
    map
}

pub fn matched_and_extra(emitted: &[u32], gold: &[u32]) -> (usize, usize) {
    let c_map = multiset_counts(emitted);
    let g_map = multiset_counts(gold);
    let mut m = 0usize;
    let mut u = 0usize;
    for (&k, &cv) in &c_map {
        let gv = *g_map.get(&k).unwrap_or(&0);
        if cv <= gv {
            m += cv;
        } else {
            m += gv;
            u += cv - gv;
        }
    }
    (m, u)
}

pub fn score_exact_match(emitted: &[u32], gold: &[u32]) -> u8 {
    let (m, u) = matched_and_extra(emitted, gold);
    if m == gold.len() && u == 0 {
        1
    } else {
        0
    }
}

pub fn score_precision(emitted: &[u32], gold: &[u32]) -> f64 {
    let (m, u) = matched_and_extra(emitted, gold);
    let denom = m + u;
    if denom > 0 {
        (m as f64) / (denom as f64)
    } else {
        0.0
    }
}

pub fn score_f1(emitted: &[u32], gold: &[u32]) -> f64 {
    let (m, _) = matched_and_extra(emitted, gold);
    let denom = emitted.len() + gold.len();
    if denom > 0 {
        (2.0 * (m as f64)) / (denom as f64)
    } else {
        0.0
    }
}

pub fn check_prop1(c0: &[u32], delta: &[u32], gold: &[u32]) -> Prop1Result {
    let mut emitted = Vec::with_capacity(c0.len() + delta.len());
    emitted.extend_from_slice(c0);
    emitted.extend_from_slice(delta);

    let (m0, u0) = matched_and_extra(c0, gold);
    let (m1, u1) = matched_and_extra(&emitted, gold);
    let s0_exact = if m0 == gold.len() && u0 == 0 { 1 } else { 0 };
    let s1_exact = if m1 == gold.len() && u1 == 0 { 1 } else { 0 };
    let s0_prec = if m0 + u0 > 0 {
        (m0 as f64) / ((m0 + u0) as f64)
    } else {
        0.0
    };
    let s1_prec = if m1 + u1 > 0 {
        (m1 as f64) / ((m1 + u1) as f64)
    } else {
        0.0
    };
    let c0_equals_gold = m0 == gold.len() && u0 == 0;
    let hypothesis_holds = m1 == m0;
    let exact_identity = if hypothesis_holds {
        u1 == u0 + delta.len()
    } else {
        true
    };
    let monotone_ok = if hypothesis_holds {
        s1_exact <= s0_exact && s1_prec <= s0_prec + 1e-12
    } else {
        true
    };
    let inverted_exact = c0_equals_gold && !delta.is_empty() && s0_exact == 1 && s1_exact == 0;

    Prop1Result {
        m0,
        u0,
        m1,
        u1,
        delta_len: delta.len(),
        hypothesis_holds,
        exact_identity,
        monotone_ok,
        c0_equals_gold,
        s0_exact,
        s1_exact,
        s0_prec,
        s1_prec,
        inverted_exact,
    }
}

pub fn dual_score_episodes(episodes: &[(Vec<u32>, Vec<u32>, Vec<u32>)]) -> DualScoreResult {
    let n = episodes.len();
    let mut triggered = 0usize;
    let mut removed_exact = 0usize;
    let mut counted_exact = 0usize;
    let mut inverted = 0usize;
    let mut rescued = 0usize;
    let mut total_calls_removed = 0usize;
    let mut total_calls_counted = 0usize;

    for (c0, delta, gold) in episodes {
        let mut emitted = Vec::with_capacity(c0.len() + delta.len());
        emitted.extend_from_slice(c0);
        emitted.extend_from_slice(delta);
        total_calls_removed += c0.len();
        total_calls_counted += emitted.len();
        if !delta.is_empty() {
            triggered += 1;
        }
        let s0 = score_exact_match(c0, gold);
        let s1 = score_exact_match(&emitted, gold);
        removed_exact += s0 as usize;
        counted_exact += s1 as usize;
        if s0 == 1 && s1 == 0 {
            inverted += 1;
        }
        if s0 == 0 && s1 == 1 {
            rescued += 1;
        }
    }

    let residual = (counted_exact as isize) - ((removed_exact as isize) - (inverted as isize) + (rescued as isize));
    let removed_score = if n > 0 { (removed_exact as f64) / (n as f64) } else { 0.0 };
    let counted_score = if n > 0 { (counted_exact as f64) / (n as f64) } else { 0.0 };

    DualScoreResult {
        n,
        triggered,
        removed_exact,
        counted_exact,
        inverted,
        rescued,
        residual,
        removed_score,
        counted_score,
        total_calls_removed,
        total_calls_counted,
    }
}

pub fn additive_value(accuracy: f64, tokens: f64, lam: f64) -> f64 {
    accuracy - lam * (tokens / TOKEN_UNIT)
}

pub fn ratio_value(accuracy: f64, tokens: f64, r: f64, c_max: f64) -> f64 {
    accuracy / (1.0 + r * (tokens / c_max))
}

pub fn implied_ratio_price(accuracy: f64, tokens: f64, r: f64, c_max: f64) -> f64 {
    (TOKEN_UNIT * accuracy * r) / (c_max + r * tokens)
}

pub fn ratio_price_cap(accuracy: f64, tokens: f64) -> f64 {
    if tokens <= 0.0 {
        f64::INFINITY
    } else {
        TOKEN_UNIT * accuracy / tokens
    }
}

pub fn match_additive_to_ratio(accuracy: f64, tokens: f64, lam: f64, c_max: f64) -> Option<f64> {
    let denom = TOKEN_UNIT * accuracy - lam * tokens;
    if denom <= 0.0 {
        None
    } else {
        Some((lam * c_max) / denom)
    }
}

fn is_better_winner(
    score_cand: f64,
    tokens_cand: f64,
    name_cand: &str,
    score_best: f64,
    tokens_best: f64,
    name_best: &str,
) -> bool {
    let tol = 1e-12;
    if score_cand > score_best + tol {
        return true;
    }
    if score_best > score_cand + tol {
        return false;
    }
    if tokens_cand < tokens_best - tol {
        return true;
    }
    if tokens_best < tokens_cand - tol {
        return false;
    }
    name_cand < name_best
}

pub fn recommend_additive(methods: &[OwnedMethodStats], lam: f64) -> String {
    let mut best = &methods[0];
    let mut best_v = additive_value(best.accuracy, best.tokens, lam);
    for m in &methods[1..] {
        let v = additive_value(m.accuracy, m.tokens, lam);
        if is_better_winner(v, m.tokens, &m.name, best_v, best.tokens, &best.name) {
            best = m;
            best_v = v;
        }
    }
    best.name.clone()
}

pub fn recommend_ratio(methods: &[OwnedMethodStats], r: f64, c_max: f64) -> String {
    let mut best = &methods[0];
    let mut best_e = ratio_value(best.accuracy, best.tokens, r, c_max);
    for m in &methods[1..] {
        let e = ratio_value(m.accuracy, m.tokens, r, c_max);
        if is_better_winner(e, m.tokens, &m.name, best_e, best.tokens, &best.name) {
            best = m;
            best_e = e;
        }
    }
    best.name.clone()
}

pub fn pick_k_acc(methods: &[OwnedMethodStats]) -> &OwnedMethodStats {
    let mut best = &methods[0];
    for m in &methods[1..] {
        if is_better_winner(m.accuracy, m.tokens, &m.name, best.accuracy, best.tokens, &best.name) {
            best = m;
        }
    }
    best
}

pub fn pick_k_cheap(methods: &[OwnedMethodStats]) -> &OwnedMethodStats {
    let mut best = &methods[0];
    for m in &methods[1..] {
        if m.tokens < best.tokens - 1e-12 {
            best = m;
        } else if (m.tokens - best.tokens).abs() <= 1e-12 {
            if m.accuracy > best.accuracy + 1e-12 {
                best = m;
            } else if (m.accuracy - best.accuracy).abs() <= 1e-12 && m.name < best.name {
                best = m;
            }
        }
    }
    best
}

pub fn reordering_bound(methods: &[OwnedMethodStats]) -> ReorderingBound {
    let k_acc = pick_k_acc(methods);
    let k_cheap = pick_k_cheap(methods);
    if k_acc.name == k_cheap.name || (k_acc.tokens - k_cheap.tokens).abs() <= 1e-12 {
        return ReorderingBound {
            k_acc: k_acc.name.clone(),
            k_cheap: k_cheap.name.clone(),
            lambda_star: None,
            price_independent: true,
        };
    }
    let lam_star = ((k_acc.accuracy - k_cheap.accuracy) * TOKEN_UNIT) / (k_acc.tokens - k_cheap.tokens);
    ReorderingBound {
        k_acc: k_acc.name.clone(),
        k_cheap: k_cheap.name.clone(),
        lambda_star: Some(lam_star),
        price_independent: false,
    }
}

pub fn upper_left_hull(methods: &[OwnedMethodStats]) -> Vec<HullVertex> {
    let mut sorted: Vec<&OwnedMethodStats> = methods.iter().collect();
    sorted.sort_by(|a, b| {
        a.tokens
            .partial_cmp(&b.tokens)
            .unwrap()
            .then_with(|| b.accuracy.partial_cmp(&a.accuracy).unwrap())
            .then_with(|| a.name.cmp(&b.name))
    });

    // Deduplicate identical token counts (keep best accuracy, tie-break by name).
    let mut unique_t: Vec<&OwnedMethodStats> = Vec::new();
    for m in sorted {
        if let Some(last) = unique_t.last() {
            if (last.tokens - m.tokens).abs() == 0.0 {
                continue;
            }
        }
        unique_t.push(m);
    }

    // Keep strictly increasing accuracy from cheapest to most expensive.
    let mut candidates: Vec<&OwnedMethodStats> = Vec::new();
    let mut max_acc_seen = f64::NEG_INFINITY;
    for m in unique_t {
        if m.accuracy > max_acc_seen + 1e-12 {
            candidates.push(m);
            max_acc_seen = m.accuracy;
        }
    }

    // Prune so slopes strictly decrease as tokens increase.
    let mut hull: Vec<&OwnedMethodStats> = Vec::new();
    for m in candidates {
        while hull.len() >= 2 {
            let p1 = hull[hull.len() - 2];
            let p2 = hull[hull.len() - 1];
            let s12 = (p2.accuracy - p1.accuracy) * TOKEN_UNIT / (p2.tokens - p1.tokens);
            let s23 = (m.accuracy - p2.accuracy) * TOKEN_UNIT / (m.tokens - p2.tokens);
            if s12 <= s23 + 1e-12 {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(m);
    }

    hull.reverse();
    let mut vertices = Vec::with_capacity(hull.len());
    let mut lam_lo = 0.0;
    for i in 0..hull.len() {
        let m = hull[i];
        let lam_hi = if i + 1 < hull.len() {
            let nxt = hull[i + 1];
            Some((m.accuracy - nxt.accuracy) * TOKEN_UNIT / (m.tokens - nxt.tokens))
        } else {
            None
        };
        vertices.push(HullVertex {
            name: m.name.clone(),
            accuracy: m.accuracy,
            tokens: m.tokens,
            lam_lo,
            lam_hi,
        });
        if let Some(hi) = lam_hi {
            lam_lo = hi;
        }
    }
    vertices
}

pub fn first_change_price(methods: &[OwnedMethodStats]) -> Option<f64> {
    upper_left_hull(methods)[0].lam_hi
}

fn to_owned(rows: &[(&str, f64, f64)]) -> Vec<OwnedMethodStats> {
    rows.iter()
        .map(|&(n, a, t)| OwnedMethodStats {
            name: n.to_string(),
            accuracy: a,
            tokens: t,
        })
        .collect()
}

pub fn paper_table_panels() -> Vec<(&'static str, Vec<OwnedMethodStats>, Option<f64>)> {
    vec![
        (
            "deepseek_bfcl_ho",
            to_owned(&[
                ("ReAct", 0.912, 2100.0), ("SC-k3", 0.912, 6158.0), ("PaR", 0.863, 2850.0),
                ("Reflexion", 0.950, 1055.0), ("AdaPlanner", 0.950, 1054.0), ("Sherlock", 0.950, 1052.0),
                ("pi_sigma", 0.950, 1053.0), ("pi_sigma_alpha", 0.950, 1054.0), ("KAIJU", 0.950, 1053.0),
            ]),
            None,
        ),
        (
            "deepseek_movie_rec",
            to_owned(&[
                ("ReAct", 0.775, 15610.0), ("SC-k3", 0.775, 48275.0), ("PaR", 0.650, 17704.0),
                ("Reflexion", 0.850, 6064.0), ("AdaPlanner", 0.850, 6058.0), ("Sherlock", 0.850, 6070.0),
                ("pi_sigma", 0.850, 6064.0), ("pi_sigma_alpha", 0.825, 6072.0), ("KAIJU", 0.850, 6072.0),
            ]),
            None,
        ),
        (
            "deepseek_finqa",
            to_owned(&[
                ("ReAct", 0.366, 4924.0), ("SC-k3", 0.369, 14777.0), ("PaR", 0.386, 5743.0),
                ("Reflexion", 0.361, 2715.0), ("AdaPlanner", 0.375, 3385.0), ("Sherlock", 0.366, 5742.0),
                ("pi_sigma", 0.375, 2718.0), ("pi_sigma_alpha", 0.366, 3002.0), ("KAIJU", 0.290, 1789.0),
            ]),
            Some(0.244),
        ),
        (
            "deepseek_parallelqa",
            to_owned(&[
                ("ReAct", 0.248, 19312.0), ("SC-k3", 0.434, 96944.0), ("PaR", 0.796, 34684.0),
                ("Reflexion", 0.434, 11488.0), ("AdaPlanner", 0.389, 15021.0), ("Sherlock", 0.363, 27753.0),
                ("pi_sigma", 0.389, 12761.0), ("pi_sigma_alpha", 0.407, 12331.0), ("KAIJU", 0.301, 6100.0),
            ]),
            Some(0.173),
        ),
        (
            "deepseek_toolmaze_c1",
            to_owned(&[
                ("ReAct", 0.498, 19517.0), ("SC-k3", 0.502, 19155.0), ("PaR", 0.518, 20805.0),
                ("Reflexion", 0.350, 2323.0), ("AdaPlanner", 0.444, 6177.0), ("Sherlock", 0.272, 4369.0),
                ("pi_sigma", 0.500, 5013.0), ("pi_sigma_alpha", 0.476, 4687.0), ("KAIJU", 0.152, 1926.0),
            ]),
            Some(0.194),
        ),
        (
            "deepseek_toolmaze_c2",
            to_owned(&[
                ("ReAct", 0.688, 28193.0), ("SC-k3", 0.692, 27576.0), ("PaR", 0.664, 28360.0),
                ("Reflexion", 0.358, 2698.0), ("AdaPlanner", 0.594, 7323.0), ("Sherlock", 0.270, 4830.0),
                ("pi_sigma", 0.622, 5448.0), ("pi_sigma_alpha", 0.628, 5321.0), ("KAIJU", 0.168, 2350.0),
            ]),
            Some(0.208),
        ),
        (
            "deepseek_toolmaze_c3",
            to_owned(&[
                ("ReAct", 0.456, 35685.0), ("SC-k3", 0.460, 35946.0), ("PaR", 0.444, 36815.0),
                ("Reflexion", 0.264, 3609.0), ("AdaPlanner", 0.416, 10207.0), ("Sherlock", 0.134, 5521.0),
                ("pi_sigma", 0.290, 8702.0), ("pi_sigma_alpha", 0.262, 7855.0), ("KAIJU", 0.054, 2794.0),
            ]),
            Some(0.122),
        ),
        (
            "deepseek_toolmaze_c4",
            to_owned(&[
                ("ReAct", 0.438, 90253.0), ("SC-k3", 0.452, 92034.0), ("PaR", 0.422, 90841.0),
                ("Reflexion", 0.204, 5867.0), ("AdaPlanner", 0.296, 17874.0), ("Sherlock", 0.056, 8124.0),
                ("pi_sigma", 0.280, 15808.0), ("pi_sigma_alpha", 0.272, 14935.0), ("KAIJU", 0.056, 4431.0),
            ]),
            Some(0.045),
        ),
        (
            "kimi_bfcl_ho",
            to_owned(&[
                ("ReAct", 0.938, 1894.0), ("SC-k3", 0.938, 5634.0), ("PaR", 0.938, 2581.0),
                ("Reflexion", 0.963, 1008.0), ("AdaPlanner", 0.963, 1031.0), ("Sherlock", 0.963, 1009.0),
                ("pi_sigma", 0.938, 1014.0), ("pi_sigma_alpha", 0.938, 1015.0), ("KAIJU", 0.963, 1010.0),
            ]),
            None,
        ),
        (
            "kimi_movie_rec",
            to_owned(&[
                ("ReAct", 0.750, 25461.0), ("SC-k3", 0.750, 76832.0), ("PaR", 0.625, 26273.0),
                ("Reflexion", 0.800, 6386.0), ("AdaPlanner", 0.850, 6180.0), ("Sherlock", 0.775, 6127.0),
                ("pi_sigma", 0.775, 6162.0), ("pi_sigma_alpha", 0.825, 6171.0), ("KAIJU", 0.750, 6134.0),
            ]),
            Some(14.118),
        ),
        (
            "kimi_finqa",
            to_owned(&[
                ("ReAct", 0.378, 4742.0), ("SC-k3", 0.375, 14217.0), ("PaR", 0.352, 6642.0),
                ("Reflexion", 0.381, 2659.0), ("AdaPlanner", 0.389, 3327.0), ("Sherlock", 0.392, 5790.0),
                ("pi_sigma", 0.389, 2863.0), ("pi_sigma_alpha", 0.372, 2867.0), ("KAIJU", 0.344, 1757.0),
            ]),
            Some(0.120),
        ),
        (
            "kimi_parallelqa",
            to_owned(&[
                ("ReAct", 0.770, 40235.0), ("SC-k3", 0.770, 114922.0), ("PaR", 0.788, 42191.0),
                ("Reflexion", 0.363, 11592.0), ("AdaPlanner", 0.389, 15921.0), ("Sherlock", 0.327, 28854.0),
                ("pi_sigma", 0.407, 13075.0), ("pi_sigma_alpha", 0.407, 12687.0), ("KAIJU", 0.265, 5886.0),
            ]),
            Some(0.144),
        ),
        (
            "kimi_toolmaze_c1",
            to_owned(&[
                ("ReAct", 0.266, 7847.0), ("SC-k3", 0.264, 7883.0), ("PaR", 0.302, 8245.0),
                ("Reflexion", 0.310, 2519.0), ("AdaPlanner", 0.470, 7646.0), ("Sherlock", 0.232, 4674.0),
                ("pi_sigma", 0.424, 6509.0), ("pi_sigma_alpha", 0.426, 5732.0), ("KAIJU", 0.116, 1975.0),
            ]),
            Some(0.624),
        ),
        (
            "kimi_toolmaze_c2",
            to_owned(&[
                ("ReAct", 0.548, 11017.0), ("SC-k3", 0.570, 10979.0), ("PaR", 0.578, 11441.0),
                ("Reflexion", 0.332, 2734.0), ("AdaPlanner", 0.616, 8173.0), ("Sherlock", 0.262, 5192.0),
                ("pi_sigma", 0.722, 6445.0), ("pi_sigma_alpha", 0.668, 6213.0), ("KAIJU", 0.172, 2387.0),
            ]),
            Some(1.355),
        ),
        (
            "kimi_toolmaze_c3",
            to_owned(&[
                ("ReAct", 0.360, 14372.0), ("SC-k3", 0.354, 14229.0), ("PaR", 0.376, 14986.0),
                ("Reflexion", 0.264, 3766.0), ("AdaPlanner", 0.450, 11587.0), ("Sherlock", 0.048, 5938.0),
                ("pi_sigma", 0.278, 9559.0), ("pi_sigma_alpha", 0.298, 9404.0), ("KAIJU", 0.048, 2785.0),
            ]),
            Some(0.457),
        ),
        (
            "kimi_toolmaze_c4",
            to_owned(&[
                ("ReAct", 0.230, 34764.0), ("SC-k3", 0.240, 34448.0), ("PaR", 0.262, 35256.0),
                ("Reflexion", 0.152, 6443.0), ("AdaPlanner", 0.250, 19628.0), ("Sherlock", 0.024, 8564.0),
                ("pi_sigma", 0.190, 17044.0), ("pi_sigma_alpha", 0.150, 15533.0), ("KAIJU", 0.042, 4384.0),
            ]),
            Some(0.071),
        ),
    ]
}
