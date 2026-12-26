//! Certified Escalation (arXiv:2612.41020) — Rust parity port.
//! f(S) = weighted coverage + GF(2) rank; Algorithm 1 exactly as Python.

#[derive(Clone, Debug)]
pub struct Case {
    pub weights: Vec<i64>,
    pub items: Vec<(i64, i64)>, // (cover_mask, gf2_mask)
    pub k: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub selected: Vec<usize>,
    pub value: i64,
    pub accepted: bool,
    pub valid: bool,
    pub queries: [i64; 4], // singleton, pair, joint, audit
    pub optimum: i64,
    pub surface_value: i64,
    pub pairwise_value: i64,
}

pub fn gf2_rank(masks: &[i64]) -> i64 {
    let mut basis: std::collections::HashMap<u32, i64> = Default::default();
    let mut rank = 0i64;
    for &m in masks {
        let mut x = m;
        while x != 0 {
            let bit = 63 - x.leading_zeros();
            if let Some(&b) = basis.get(&bit) {
                x ^= b;
            } else {
                basis.insert(bit, x);
                rank += 1;
                break;
            }
        }
    }
    rank
}

pub fn value(case: &Case, subset: &[usize]) -> i64 {
    let mut cover: i64 = 0;
    let mut masks = Vec::new();
    for &i in subset {
        cover |= case.items[i].0;
        masks.push(case.items[i].1);
    }
    let mut total = 0i64;
    let mut c = cover;
    while c != 0 {
        let bit = c.trailing_zeros() as usize;
        total += case.weights[bit];
        c &= c - 1;
    }
    total + gf2_rank(&masks)
}

fn singletons(case: &Case) -> Vec<i64> {
    (0..case.items.len()).map(|i| value(case, &[i])).collect()
}

fn order(indices: &[usize], sing: &[i64]) -> Vec<usize> {
    let mut v = indices.to_vec();
    v.sort_by(|&a, &b| sing[b].cmp(&sing[a]).then(a.cmp(&b)));
    v
}

// labels: 0=COPY 1=INDEP 2=PARTIAL
fn representatives(case: &Case, sing: &[i64], live: &[usize]) -> (Vec<usize>, usize, bool) {
    let n = case.items.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            let nxt = p[p[x]];
            p[x] = nxt;
            x = p[x];
        }
        x
    }
    let mut labels: Vec<(usize, usize, u8)> = Vec::new();
    for a in 0..live.len() {
        for b in (a + 1)..live.len() {
            let (i, j) = (live[a], live[b]);
            let pair = value(case, &[i, j]);
            let lab = if pair == sing[i].max(sing[j]) {
                0
            } else if pair == sing[i] + sing[j] {
                1
            } else {
                2
            };
            labels.push((i, j, lab));
            if lab == 0 {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                parent[ri] = rj;
            }
        }
    }
    let mut valid = true;
    for &(i, j, lab) in &labels {
        if find(&mut parent, i) == find(&mut parent, j) {
            if lab != 0 {
                valid = false;
            }
        } else if lab != 1 {
            valid = false;
        }
    }
    let mut blocks: std::collections::HashMap<usize, Vec<usize>> = Default::default();
    for &i in live {
        blocks.entry(find(&mut parent, i)).or_default().push(i);
    }
    let reps: Vec<usize> = blocks.values().map(|m| order(m, sing)[0]).collect();
    (reps, labels.len(), valid)
}

pub fn solve(case: &Case) -> Row {
    let n = case.items.len();
    let sing = singletons(case);
    let live: Vec<usize> = (0..n).filter(|&i| sing[i] > 0).collect();
    let (reps, npairs, valid) = representatives(case, &sing, &live);
    let mut queries = [n as i64, npairs as i64, 0, 0];
    let ranked = order(&reps, &sing);
    let mut accepted = false;
    if valid {
        queries[2] = 1;
        if value(case, &reps) == reps.iter().map(|&i| sing[i]).sum::<i64>() {
            accepted = true;
        }
    }
    let selected: Vec<usize> = if accepted {
        ranked.iter().take(case.k.min(ranked.len())).cloned().collect()
    } else {
        let mut sel: Vec<usize> = Vec::new();
        let mut cur = 0i64;
        for &e in &ranked {
            if sel.len() >= case.k {
                break;
            }
            queries[3] += 1;
            let mut trial = sel.clone();
            trial.push(e);
            let v = value(case, &trial);
            if v > cur {
                sel.push(e);
                cur = v;
            }
        }
        sel
    };
    // surface + pairwise baselines
    let all: Vec<usize> = (0..n).collect();
    let surf_sel: Vec<usize> = order(&all, &sing).into_iter().take(case.k).collect();
    let pair_sel: Vec<usize> = ranked.iter().take(case.k).cloned().collect();
    // brute optimum
    let mut optimum = 0i64;
    for mask in 0..(1usize << n) {
        if mask.count_ones() as usize > case.k {
            continue;
        }
        let subset: Vec<usize> = (0..n).filter(|&i| mask >> i & 1 == 1).collect();
        optimum = optimum.max(value(case, &subset));
    }
    Row {
        value: value(case, &selected),
        selected,
        accepted,
        valid,
        queries,
        optimum,
        surface_value: value(case, &surf_sel),
        pairwise_value: value(case, &pair_sel),
    }
}

// ---- minimal JSON parser (ints, arrays, objects, strings) ----
#[derive(Clone, Debug)]
pub enum Json {
    Int(i64),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn as_arr(&self) -> &[Json] {
        match self {
            Json::Arr(a) => a,
            _ => panic!("expected array"),
        }
    }
    pub fn as_int(&self) -> i64 {
        match self {
            Json::Int(i) => *i,
            _ => panic!("expected int"),
        }
    }
    pub fn get(&self, key: &str) -> &Json {
        match self {
            Json::Obj(m) => &m.iter().find(|(k, _)| k == key).expect("key").1,
            _ => panic!("expected object"),
        }
    }
}

pub struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    pub fn new(text: &'a str) -> Self {
        Parser { bytes: text.as_bytes(), pos: 0 }
    }
    fn ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    pub fn parse(&mut self) -> Json {
        self.ws();
        match self.bytes[self.pos] {
            b'[' => {
                self.pos += 1;
                let mut out = Vec::new();
                loop {
                    self.ws();
                    if self.bytes[self.pos] == b']' {
                        self.pos += 1;
                        break;
                    }
                    out.push(self.parse());
                    self.ws();
                    if self.bytes[self.pos] == b',' {
                        self.pos += 1;
                    }
                }
                Json::Arr(out)
            }
            b'{' => {
                self.pos += 1;
                let mut out = Vec::new();
                loop {
                    self.ws();
                    if self.bytes[self.pos] == b'}' {
                        self.pos += 1;
                        break;
                    }
                    let key = self.parse_string();
                    self.ws();
                    assert_eq!(self.bytes[self.pos], b':');
                    self.pos += 1;
                    let val = self.parse();
                    out.push((key, val));
                    self.ws();
                    if self.bytes[self.pos] == b',' {
                        self.pos += 1;
                    }
                }
                Json::Obj(out)
            }
            b'"' => {
                // strings only appear as keys in our input; parse as int 0 guard
                let _ = self.parse_string();
                Json::Int(0)
            }
            _ => {
                let start = self.pos;
                if self.bytes[self.pos] == b'-' {
                    self.pos += 1;
                }
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                Json::Int(std::str::from_utf8(&self.bytes[start..self.pos])
                    .unwrap()
                    .parse()
                    .unwrap())
            }
        }
    }
    fn parse_string(&mut self) -> String {
        self.ws();
        assert_eq!(self.bytes[self.pos], b'"');
        self.pos += 1;
        let start = self.pos;
        while self.bytes[self.pos] != b'"' {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .unwrap()
            .to_string();
        self.pos += 1;
        s
    }
}

pub fn case_from_json(j: &Json) -> Case {
    Case {
        weights: j.get("weights").as_arr().iter().map(|x| x.as_int()).collect(),
        items: j
            .get("items")
            .as_arr()
            .iter()
            .map(|it| (it.as_arr()[0].as_int(), it.as_arr()[1].as_int()))
            .collect(),
        k: j.get("k").as_int() as usize,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn case(weights: Vec<i64>, items: Vec<(i64, i64)>, k: usize) -> Case {
        Case { weights, items, k }
    }

    #[test]
    fn rank_xor() {
        assert_eq!(gf2_rank(&[1, 2, 3]), 2);
        assert_eq!(gf2_rank(&[]), 0);
        assert_eq!(gf2_rank(&[5, 5]), 1);
    }

    #[test]
    fn xor_triple_rejects_and_audits() {
        let c = case(vec![1], vec![(0, 1), (0, 2), (0, 3), (1, 0)], 3);
        let r = solve(&c);
        assert!(r.valid && !r.accepted);
        assert_eq!(r.value, 3);
        assert_eq!(r.pairwise_value, 2);
        assert_eq!(r.optimum, 3);
    }

    #[test]
    fn copy_blocks_accept() {
        let c = case(vec![3, 2, 1], vec![(1, 0), (1, 0), (2, 0), (4, 0), (4, 0)], 2);
        let r = solve(&c);
        assert!(r.accepted && r.valid);
        assert_eq!(r.value, 5);
        assert_eq!(r.selected, vec![0, 2]);
        assert_eq!(r.queries, [5, 10, 1, 0]);
    }

    #[test]
    fn surface_trap() {
        let k = 4;
        let mut items = vec![(1, 0); k];
        for i in 0..k {
            items.push((1 << (i + 1), 0));
        }
        let c = case(vec![1; k + 1], items, k);
        let r = solve(&c);
        assert_eq!(r.surface_value, 1);
        assert_eq!(r.value, 4);
    }

    #[test]
    fn partial_invalid_no_joint() {
        let c = case(vec![1, 1, 1, 1], vec![(0b011, 0), (0b110, 0), (0b1000, 0)], 2);
        let r = solve(&c);
        assert!(!r.valid && !r.accepted);
        assert_eq!(r.queries[2], 0);
        assert_eq!(r.value, r.optimum);
    }

    #[test]
    fn chain_invalid() {
        let c = case(vec![1], vec![(0, 1), (1, 1), (1, 0)], 2);
        let r = solve(&c);
        assert!(!r.valid);
        assert_eq!(r.value, r.optimum);
    }

    #[test]
    fn edges() {
        assert_eq!(solve(&case(vec![1], vec![(1, 0)], 0)).selected.len(), 0);
        assert_eq!(solve(&case(vec![1, 1], vec![(1, 0), (2, 0)], 5)).value, 2);
        assert_eq!(solve(&case(vec![], vec![], 3)).value, 0);
        let r = solve(&case(vec![1], vec![(0, 0), (1, 0)], 2));
        assert_eq!(r.selected, vec![1]);
    }

    #[test]
    fn recap_menu() {
        // r=3, K=6: 6 nonzero masks rank 3 + 3 private facts
        let items = vec![
            (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6),
            (1, 0), (2, 0), (4, 0),
        ];
        let c = case(vec![1, 1, 1], items, 6);
        let r = solve(&c);
        assert!(!r.accepted && r.valid);
        assert_eq!(r.pairwise_value, 3);
        assert_eq!(r.value, 6);
    }

    #[test]
    fn json_roundtrip_case() {
        let text = r#"[{"weights":[1,1],"items":[[1,0],[2,0]],"k":1}]"#;
        let parsed = Parser::new(text).parse();
        let c = case_from_json(&parsed.as_arr()[0]);
        assert_eq!(solve(&c).value, 1);
    }
}
