//! Rust port of the PURL certificate mechanism (arXiv:2612.39528):
//! parameter-interval IBP greedy cover + robust finite-horizon
//! certificate L(Theta) over interval-simplex MDP uncertainty.
//! Dependency-free; includes a minimal JSON parser for parity cases.

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> &Json {
        match self {
            Json::Obj(pairs) => pairs
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v)
                .unwrap_or(&Json::Null),
            _ => &Json::Null,
        }
    }
    pub fn as_f64(&self) -> f64 {
        match self {
            Json::Num(x) => *x,
            _ => f64::NAN,
        }
    }
    pub fn as_usize(&self) -> usize {
        self.as_f64() as usize
    }
    pub fn as_arr(&self) -> &[Json] {
        match self {
            Json::Arr(a) => a,
            _ => &[],
        }
    }
    pub fn f64_vec(&self) -> Vec<f64> {
        self.as_arr().iter().map(|v| v.as_f64()).collect()
    }
}

pub fn parse_json(s: &str) -> Result<Json, String> {
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let v = parse_value(bytes, &mut pos)?;
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err(format!("trailing bytes at {pos}"));
    }
    Ok(v)
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && matches!(b[*pos], b' ' | b'\t' | b'\n' | b'\r') {
        *pos += 1;
    }
}

fn parse_value(b: &[u8], pos: &mut usize) -> Result<Json, String> {
    skip_ws(b, pos);
    if *pos >= b.len() {
        return Err("unexpected eof".into());
    }
    match b[*pos] {
        b'{' => {
            *pos += 1;
            let mut pairs = Vec::new();
            skip_ws(b, pos);
            if *pos < b.len() && b[*pos] == b'}' {
                *pos += 1;
                return Ok(Json::Obj(pairs));
            }
            loop {
                let key = match parse_value(b, pos)? {
                    Json::Str(s) => s,
                    _ => return Err("object key not string".into()),
                };
                skip_ws(b, pos);
                if *pos >= b.len() || b[*pos] != b':' {
                    return Err("expected :".into());
                }
                *pos += 1;
                let val = parse_value(b, pos)?;
                pairs.push((key, val));
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(b',') => *pos += 1,
                    Some(b'}') => {
                        *pos += 1;
                        return Ok(Json::Obj(pairs));
                    }
                    _ => return Err("expected , or }".into()),
                }
            }
        }
        b'[' => {
            *pos += 1;
            let mut items = Vec::new();
            skip_ws(b, pos);
            if *pos < b.len() && b[*pos] == b']' {
                *pos += 1;
                return Ok(Json::Arr(items));
            }
            loop {
                items.push(parse_value(b, pos)?);
                skip_ws(b, pos);
                match b.get(*pos) {
                    Some(b',') => *pos += 1,
                    Some(b']') => {
                        *pos += 1;
                        return Ok(Json::Arr(items));
                    }
                    _ => return Err("expected , or ]".into()),
                }
            }
        }
        b'"' => {
            *pos += 1;
            let mut out = String::new();
            loop {
                if *pos >= b.len() {
                    return Err("unterminated string".into());
                }
                match b[*pos] {
                    b'"' => {
                        *pos += 1;
                        return Ok(Json::Str(out));
                    }
                    b'\\' => {
                        *pos += 1;
                        let c = *b.get(*pos).ok_or("bad escape")?;
                        *pos += 1;
                        match c {
                            b'n' => out.push('\n'),
                            b't' => out.push('\t'),
                            b'r' => out.push('\r'),
                            b'u' => {
                                let hex = std::str::from_utf8(
                                    b.get(*pos..*pos + 4).ok_or("bad \\u")?,
                                )
                                .map_err(|_| "bad \\u")?;
                                let code =
                                    u32::from_str_radix(hex, 16).map_err(|_| "bad \\u")?;
                                out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                                *pos += 4;
                            }
                            other => out.push(other as char),
                        }
                    }
                    c => {
                        // copy one UTF-8 char
                        let start = *pos;
                        let mut end = start + 1;
                        while end < b.len() && (b[end] & 0xC0) == 0x80 {
                            end += 1;
                        }
                        out.push_str(
                            std::str::from_utf8(&b[start..end])
                                .map_err(|_| "bad utf8")?,
                        );
                        let _ = c;
                        *pos = end;
                    }
                }
            }
        }
        b't' => {
            expect(b, pos, "true")?;
            Ok(Json::Bool(true))
        }
        b'f' => {
            expect(b, pos, "false")?;
            Ok(Json::Bool(false))
        }
        b'n' => {
            expect(b, pos, "null")?;
            Ok(Json::Null)
        }
        _ => {
            let start = *pos;
            while *pos < b.len()
                && matches!(b[*pos], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
            {
                *pos += 1;
            }
            let text = std::str::from_utf8(&b[start..*pos]).map_err(|_| "bad num")?;
            text.parse::<f64>()
                .map(Json::Num)
                .map_err(|_| format!("bad number {text}"))
        }
    }
}

fn expect(b: &[u8], pos: &mut usize, lit: &str) -> Result<(), String> {
    if b[*pos..].starts_with(lit.as_bytes()) {
        *pos += lit.len();
        Ok(())
    } else {
        Err(format!("expected {lit}"))
    }
}

/// min sum p_i v_i s.t. lo<=p<=hi, sum p = 1 (greedy residual allocation).
pub fn min_interval_simplex(values: &[f64], lo: &[f64], hi: &[f64]) -> Result<f64, String> {
    let n = values.len();
    if n == 0 || lo.len() != n || hi.len() != n {
        return Err("bad interval simplex shapes".into());
    }
    let slo: f64 = lo.iter().sum();
    let shi: f64 = hi.iter().sum();
    if slo > 1.0 + 1e-12 || shi < 1.0 - 1e-12 {
        return Err("infeasible interval simplex".into());
    }
    let mut p: Vec<f64> = lo.to_vec();
    let mut residual = 1.0 - slo;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| values[i].partial_cmp(&values[j]).unwrap());
    for i in order {
        if residual <= 0.0 {
            break;
        }
        let add = (hi[i] - lo[i]).min(residual);
        p[i] += add;
        residual -= add;
    }
    Ok(p.iter().zip(values).map(|(pi, vi)| pi * vi).sum())
}

fn offsets(n_in: usize, h: usize, n_a: usize) -> (usize, usize, usize, usize) {
    (0, h * n_in, h * n_in + h, h * n_in + h + n_a * h)
}

fn hidden_intervals(
    lo: &[f64],
    hi: &[f64],
    n_in: usize,
    h: usize,
    n_a: usize,
    active: &[(usize, f64)],
) -> (Vec<f64>, Vec<f64>) {
    let (o_w1, o_b1, _, _) = offsets(n_in, h, n_a);
    let mut h_lo = Vec::with_capacity(h);
    let mut h_hi = Vec::with_capacity(h);
    for j in 0..h {
        let (mut a, mut b) = (lo[o_b1 + j], hi[o_b1 + j]);
        let base = o_w1 + j * n_in;
        for &(i, val) in active {
            let (x, y) = (val * lo[base + i], val * hi[base + i]);
            a += x.min(y);
            b += x.max(y);
        }
        h_lo.push(a.max(0.0));
        h_hi.push(b.max(0.0));
    }
    (h_lo, h_hi)
}

/// Greedy action cover per state: a kept unless some b has lower bound
/// on logit_b - logit_a > 0 throughout the box. Ties retained.
pub fn greedy_cover(
    lo: &[f64],
    hi: &[f64],
    n_in: usize,
    h: usize,
    n_a: usize,
    actives: &[Vec<(usize, f64)>],
) -> Vec<Vec<usize>> {
    let (_, _, o_w2, o_b2) = offsets(n_in, h, n_a);
    // pair_c[(b,a)] = (bias_lo, coeff_lo per hidden unit)
    let mut pair_c: Vec<Vec<Option<(f64, Vec<f64>)>>> =
        (0..n_a).map(|_| (0..n_a).map(|_| None).collect()).collect();
    for b in 0..n_a {
        for a in 0..n_a {
            if b == a {
                continue;
            }
            let (bb, ba) = (o_w2 + b * h, o_w2 + a * h);
            let cs: Vec<f64> = (0..h).map(|j| lo[bb + j] - hi[ba + j]).collect();
            pair_c[b][a] = Some((lo[o_b2 + b] - hi[o_b2 + a], cs));
        }
    }
    let mut covers = Vec::with_capacity(actives.len());
    for active in actives {
        let (h_lo, h_hi) = hidden_intervals(lo, hi, n_in, h, n_a, active);
        let mut keep = Vec::new();
        for a in 0..n_a {
            let mut dominated = false;
            for b in 0..n_a {
                if b == a {
                    continue;
                }
                let (bias, cs) = pair_c[b][a].as_ref().unwrap();
                let mut total = *bias;
                for j in 0..h {
                    let c = cs[j];
                    total += if c < 0.0 { c * h_hi[j] } else { c * h_lo[j] };
                }
                if total - 1e-10 * (1.0 + total.abs()) > 0.0 {
                    dominated = true;
                    break;
                }
            }
            if !dominated {
                keep.push(a);
            }
        }
        covers.push(keep);
    }
    covers
}

pub struct Case {
    pub n_s: usize,
    pub n_a: usize,
    pub horizon: usize,
    pub gamma: f64,
    pub n_in: usize,
    pub h: usize,
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    pub terminal: Vec<bool>,
    pub rho_lo: Vec<f64>,
    pub rho_hi: Vec<f64>,
    pub r_lower: Vec<Vec<f64>>,
    /// trans_unc[s][a] = [(s', plo, phi)]
    pub trans_unc: Vec<Vec<Vec<(usize, f64, f64)>>>,
    pub actives: Vec<Vec<(usize, f64)>>,
}

impl Case {
    pub fn from_json(case: &Json) -> Case {
        let n_s = case.get("nS").as_usize();
        let n_a = case.get("nA").as_usize();
        let mut terminal = vec![false; n_s];
        for t in case.get("terminal").as_arr() {
            terminal[t.as_usize()] = true;
        }
        let r_lower = case
            .get("r_lower")
            .as_arr()
            .iter()
            .map(|row| row.f64_vec())
            .collect();
        let trans_unc = case
            .get("trans_unc")
            .as_arr()
            .iter()
            .map(|per_s| {
                per_s
                    .as_arr()
                    .iter()
                    .map(|per_a| {
                        per_a
                            .as_arr()
                            .iter()
                            .map(|e| {
                                let e = e.as_arr();
                                (e[0].as_usize(), e[1].as_f64(), e[2].as_f64())
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let actives = case
            .get("actives")
            .as_arr()
            .iter()
            .map(|per_s| {
                per_s
                    .as_arr()
                    .iter()
                    .map(|e| {
                        let e = e.as_arr();
                        (e[0].as_usize(), e[1].as_f64())
                    })
                    .collect()
            })
            .collect();
        Case {
            n_s,
            n_a,
            horizon: case.get("T").as_usize(),
            gamma: case.get("gamma").as_f64(),
            n_in: case.get("nIn").as_usize(),
            h: case.get("H").as_usize(),
            lo: case.get("lo").f64_vec(),
            hi: case.get("hi").f64_vec(),
            terminal,
            rho_lo: case.get("rho_lo").f64_vec(),
            rho_hi: case.get("rho_hi").f64_vec(),
            r_lower,
            trans_unc,
            actives,
        }
    }
}

/// Robust certificate L(Theta), eqs. 5-7. Returns (L, cover).
pub fn certificate(case: &Case) -> Result<(f64, Vec<Vec<usize>>), String> {
    let cover = greedy_cover(
        &case.lo,
        &case.hi,
        case.n_in,
        case.h,
        case.n_a,
        &case.actives,
    );
    let mut b = vec![0.0f64; case.n_s];
    for _ in 0..case.horizon {
        let mut new_b = vec![0.0f64; case.n_s];
        for s in 0..case.n_s {
            if case.terminal[s] {
                continue;
            }
            let mut best: Option<f64> = None;
            for &a in &cover[s] {
                let entries = &case.trans_unc[s][a];
                let q = if entries.iter().all(|e| e.1 == e.2) {
                    let psum: f64 = entries.iter().map(|e| e.1).sum();
                    case.r_lower[s][a] * psum
                        + case.gamma
                            * entries.iter().map(|e| e.1 * b[e.0]).sum::<f64>()
                } else {
                    let vals: Vec<f64> = entries
                        .iter()
                        .map(|e| case.r_lower[s][a] + case.gamma * b[e.0])
                        .collect();
                    let plo: Vec<f64> = entries.iter().map(|e| e.1).collect();
                    let phi: Vec<f64> = entries.iter().map(|e| e.2).collect();
                    min_interval_simplex(&vals, &plo, &phi)?
                };
                best = Some(match best {
                    None => q,
                    Some(x) => x.min(q),
                });
            }
            new_b[s] = best.ok_or("empty cover")?;
        }
        b = new_b;
    }
    let l = min_interval_simplex(&b, &case.rho_lo, &case.rho_hi)?;
    Ok((l, cover))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lp_known_value() {
        let v = min_interval_simplex(&[3.0, 1.0], &[0.2, 0.5], &[0.5, 0.8]).unwrap();
        assert!((v - (3.0 * 0.2 + 0.8)).abs() < 1e-12);
    }

    #[test]
    fn lp_infeasible() {
        assert!(min_interval_simplex(&[1.0, 2.0], &[0.6, 0.6], &[0.7, 0.7]).is_err());
        assert!(min_interval_simplex(&[1.0, 2.0], &[0.0, 0.0], &[0.3, 0.3]).is_err());
    }

    #[test]
    fn lp_singleton() {
        assert_eq!(min_interval_simplex(&[5.0], &[1.0], &[1.0]).unwrap(), 5.0);
    }

    #[test]
    fn ties_retained() {
        // zero policy, nIn=3,H=2,nA=3: all logits equal
        let theta = vec![0.0; 2 * 3 + 2 + 3 * 2 + 3];
        let actives: Vec<Vec<(usize, f64)>> =
            (0..3).map(|s| vec![(s, 1.0)]).collect();
        let cover = greedy_cover(&theta, &theta, 3, 2, 3, &actives);
        assert_eq!(cover, vec![vec![0, 1, 2]; 3]);
    }

    #[test]
    fn dominated_removed() {
        let mut theta = vec![0.0; 2 * 2 + 2 + 2 * 2 + 2];
        *theta.last_mut().unwrap() = -5.0;
        let actives = vec![vec![(0, 1.0)], vec![(1, 1.0)]];
        let cover = greedy_cover(&theta, &theta, 2, 2, 2, &actives);
        assert_eq!(cover, vec![vec![0], vec![0]]);
    }

    #[test]
    fn json_roundtrip_shapes() {
        let v = parse_json(r#"{"a":[1,2.5,-3e2],"b":"x\n","c":true,"d":null}"#).unwrap();
        assert_eq!(v.get("a").as_arr()[1].as_f64(), 2.5);
        assert_eq!(v.get("a").as_arr()[2].as_f64(), -300.0);
        assert_eq!(v.get("b"), &Json::Str("x\n".into()));
        assert_eq!(v.get("c"), &Json::Bool(true));
        assert_eq!(v.get("missing"), &Json::Null);
    }

    #[test]
    fn certificate_terminal_zero() {
        // rho concentrated on terminal state -> L = 0
        let case_json = parse_json(
            r#"{"nS":2,"nA":2,"T":5,"gamma":0.9,"nIn":2,"H":2,
                "lo":[0,0,0,0,0,0,0,0,0,0,0,0],"hi":[0,0,0,0,0,0,0,0,0,0,0,0],
                "terminal":[1],"rho_lo":[0,1],"rho_hi":[0,1],
                "r_lower":[[1,0],[0,0]],
                "trans_unc":[[[[1,1,1]],[[0,1,1]]],[[[1,1,1]],[[1,1,1]]]],
                "actives":[[[0,1]],[[1,1]]]}"#,
        )
        .unwrap();
        let case = Case::from_json(&case_json);
        let (l, _) = certificate(&case).unwrap();
        assert_eq!(l, 0.0);
    }

    #[test]
    fn certificate_known_value() {
        // 1 state, 2 actions, cover={0} via b2, reward 2, gamma 0.5, T=3
        // L = 2 + 0.5*2 + 0.25*2 = 3.5 (self-loop)
        let mut theta = vec![0.0; 1 * 1 + 1 + 2 * 1 + 2];
        *theta.last_mut().unwrap() = -5.0;
        let case = Case {
            n_s: 1,
            n_a: 2,
            horizon: 3,
            gamma: 0.5,
            n_in: 1,
            h: 1,
            lo: theta.clone(),
            hi: theta,
            terminal: vec![false],
            rho_lo: vec![1.0],
            rho_hi: vec![1.0],
            r_lower: vec![vec![2.0, -1.0]],
            trans_unc: vec![vec![vec![(0, 1.0, 1.0)], vec![(0, 1.0, 1.0)]]],
            actives: vec![vec![(0, 1.0)]],
        };
        let (l, cover) = certificate(&case).unwrap();
        assert_eq!(cover, vec![vec![0]]);
        assert!((l - 3.5).abs() < 1e-12);
    }

    #[test]
    fn wider_box_not_higher_l() {
        // random-ish fixed case via JSON, box scale sweep
        let base = parse_json(
            r#"{"nS":3,"nA":2,"T":10,"gamma":0.9,"nIn":3,"H":4,
                "lo":[],"hi":[],"terminal":[2],"rho_lo":[1,0,0],"rho_hi":[1,0,0],
                "r_lower":[[0,-0.1],[0.9,-0.1],[0,0]],
                "trans_unc":[[[[1,0.8,0.8],[0,0.2,0.2]],[[0,1,1]]],
                              [[[2,0.9,0.9],[1,0.1,0.1]],[[0,1,1]]],
                              [[[2,1,1]],[[2,1,1]]]],
                "actives":[[[0,1]],[[1,1]],[[2,1]]]}"#,
        )
        .unwrap();
        let theta: Vec<f64> = (0..3 * 4 + 4 + 2 * 4 + 2)
            .map(|i| ((i * 37 % 11) as f64 - 5.0) * 0.13)
            .collect();
        let mut prev = f64::INFINITY;
        for w in [0.0, 0.01, 0.05, 0.2, 0.8] {
            let mut case = Case::from_json(&base);
            case.lo = theta.iter().map(|t| t - w).collect();
            case.hi = theta.iter().map(|t| t + w).collect();
            let (l, _) = certificate(&case).unwrap();
            assert!(l <= prev + 1e-12, "L increased: {l} > {prev}");
            prev = l;
        }
    }
}
