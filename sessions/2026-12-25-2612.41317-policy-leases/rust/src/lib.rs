//! Budgeted policy leases (arXiv:2612.41317) — Rust parity port.
//! Zero dependencies; integer arithmetic; canonical tie-break identical to
//! the Python mechanism (max value, min cost, lex smallest encoding).

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Num(i64),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
    Str(String),
    Bool(bool),
    Null,
}

pub struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    pub fn new(s: &'a str) -> Self {
        Parser { b: s.as_bytes(), i: 0 }
    }
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    pub fn parse(&mut self) -> Json {
        self.ws();
        match self.b[self.i] {
            b'{' => {
                self.i += 1;
                let mut obj = Vec::new();
                loop {
                    self.ws();
                    if self.b[self.i] == b'}' {
                        self.i += 1;
                        break;
                    }
                    let key = match self.parse() {
                        Json::Str(s) => s,
                        _ => panic!("object key must be string"),
                    };
                    self.ws();
                    assert_eq!(self.b[self.i], b':');
                    self.i += 1;
                    let val = self.parse();
                    obj.push((key, val));
                    self.ws();
                    if self.b[self.i] == b',' {
                        self.i += 1;
                    }
                }
                Json::Obj(obj)
            }
            b'[' => {
                self.i += 1;
                let mut arr = Vec::new();
                loop {
                    self.ws();
                    if self.b[self.i] == b']' {
                        self.i += 1;
                        break;
                    }
                    arr.push(self.parse());
                    self.ws();
                    if self.b[self.i] == b',' {
                        self.i += 1;
                    }
                }
                Json::Arr(arr)
            }
            b'"' => {
                self.i += 1;
                let start = self.i;
                while self.b[self.i] != b'"' {
                    if self.b[self.i] == b'\\' {
                        self.i += 1;
                    }
                    self.i += 1;
                }
                let s = String::from_utf8_lossy(&self.b[start..self.i]).into_owned();
                self.i += 1;
                Json::Str(s)
            }
            b't' => {
                self.i += 4;
                Json::Bool(true)
            }
            b'f' => {
                self.i += 5;
                Json::Bool(false)
            }
            b'n' => {
                self.i += 4;
                Json::Null
            }
            _ => {
                let start = self.i;
                if self.b[self.i] == b'-' {
                    self.i += 1;
                }
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
                let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
                Json::Num(s.parse().unwrap())
            }
        }
    }
}

impl Json {
    pub fn get(&self, key: &str) -> &Json {
        match self {
            Json::Obj(obj) => obj.iter().find(|(k, _)| k == key).map(|(_, v)| v)
                .unwrap_or_else(|| panic!("missing key {key}")),
            _ => panic!("not an object"),
        }
    }
    pub fn as_arr(&self) -> &[Json] {
        match self {
            Json::Arr(a) => a,
            _ => panic!("not an array"),
        }
    }
    pub fn as_num(&self) -> i64 {
        match self {
            Json::Num(n) => *n,
            _ => panic!("not a number"),
        }
    }
    pub fn nums(&self) -> Vec<i64> {
        self.as_arr().iter().map(|v| v.as_num()).collect()
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Cert {
    Allow,
    Deny,
    Abstain,
}

/// leases: encoding per module, 0 = none, 1 = lease-to-0, 2 = lease-to-1.
/// Symmetric coverage: certifiable only when every literal module is leased.
pub fn certify(lits: &[(usize, i64)], leases: &[i64]) -> Cert {
    if lits.is_empty() {
        return Cert::Allow;
    }
    if lits.iter().any(|&(m, _)| leases[m] == 0) {
        return Cert::Abstain;
    }
    if lits.iter().all(|&(m, v)| leases[m] - 1 == v) {
        Cert::Allow
    } else {
        Cert::Deny
    }
}

pub struct Instance {
    pub state: Vec<i64>,
    pub costs: Vec<i64>,
    pub budget: i64,
    pub max_leases: i64,
    pub alpha: i64,
    pub beta: i64,
    /// (literals, weight)
    pub proposals: Vec<(Vec<(usize, i64)>, i64)>,
    pub attempts: Vec<(usize, i64)>,
}

pub fn instance_from_json(j: &Json) -> Instance {
    let proposals = j.get("proposals").as_arr().iter().map(|p| {
        let items = p.as_arr();
        let (lits, w) = items.split_at(items.len() - 1);
        let lits = lits.iter().map(|l| {
            let pair = l.nums();
            (pair[0] as usize, pair[1])
        }).collect();
        (lits, w[0].as_num())
    }).collect();
    Instance {
        state: j.get("state").nums(),
        costs: j.get("costs").nums(),
        budget: j.get("budget").as_num(),
        max_leases: j.get("max_leases").as_num(),
        alpha: j.get("alpha").as_num(),
        beta: j.get("beta").as_num(),
        proposals,
        attempts: j.get("attempts").as_arr().iter().map(|a| {
            let pair = a.nums();
            (pair[0] as usize, pair[1])
        }).collect(),
    }
}

#[derive(Debug, PartialEq)]
pub struct Solution {
    pub value: i64,
    pub encoding: Vec<i64>,
    pub cert_allow: i64,
    pub cert_deny: i64,
    pub blocked: i64,
    pub false_auth: i64,
}

pub fn solve(inst: &Instance) -> Solution {
    let m = inst.state.len();
    let mut best: Option<(i64, i64, Vec<i64>)> = None; // value, cost, encoding
    for code in 0..3i64.pow(m as u32) {
        let mut enc = vec![0i64; m];
        let mut x = code;
        for e in enc.iter_mut() {
            *e = x % 3;
            x /= 3;
        }
        let count = enc.iter().filter(|&&c| c != 0).count() as i64;
        if count > inst.max_leases {
            continue;
        }
        let cost: i64 = (0..m).filter(|&i| enc[i] != 0).map(|i| inst.costs[i]).sum();
        if cost > inst.budget {
            continue;
        }
        let mut value = 0i64;
        for (lits, w) in &inst.proposals {
            match certify(lits, &enc) {
                Cert::Allow => value += inst.alpha * w,
                Cert::Deny => value += inst.beta * w,
                Cert::Abstain => {}
            }
        }
        let cand = (value, cost, enc);
        let wins = match &best {
            None => true,
            Some(b) => cand.0 > b.0
                || (cand.0 == b.0 && (cand.1 < b.1
                    || (cand.1 == b.1 && cand.2 < b.2))),
        };
        if wins {
            best = Some(cand);
        }
    }
    let (value, _cost, encoding) = best.expect("empty lease set always feasible");
    let (mut cert_allow, mut cert_deny) = (0i64, 0i64);
    for (lits, _) in &inst.proposals {
        match certify(lits, &encoding) {
            Cert::Allow => cert_allow += 1,
            Cert::Deny => cert_deny += 1,
            Cert::Abstain => {}
        }
    }
    // enforced updates from the effective (committed) state
    let mut new_state: Vec<i64> = (0..m).map(|i| {
        if encoding[i] != 0 { encoding[i] - 1 } else { inst.state[i] }
    }).collect();
    let mut blocked = 0i64;
    for &(m, v) in &inst.attempts {
        if encoding[m] != 0 && v != encoding[m] - 1 {
            blocked += 1;
        } else {
            new_state[m] = v;
        }
    }
    let false_auth = inst.proposals.iter().filter(|(lits, _)| {
        certify(lits, &encoding) == Cert::Allow
            && !lits.iter().all(|&(m, v)| new_state[m] == v)
    }).count() as i64;
    Solution { value, encoding, cert_allow, cert_deny, blocked, false_auth }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(state: Vec<i64>, proposals: Vec<(Vec<(usize, i64)>, i64)>) -> Instance {
        let m = state.len();
        Instance {
            state,
            costs: vec![1; m],
            budget: 99,
            max_leases: m as i64,
            alpha: 1,
            beta: 1,
            proposals,
            attempts: vec![],
        }
    }

    #[test]
    fn vacuous_allow() {
        assert_eq!(certify(&[], &[0]), Cert::Allow);
    }

    #[test]
    fn allow_needs_all_leased() {
        assert_eq!(certify(&[(0, 1), (1, 0)], &[2, 0]), Cert::Abstain);
        assert_eq!(certify(&[(0, 1), (1, 0)], &[2, 1]), Cert::Allow);
    }

    #[test]
    fn deny_one_opposite() {
        // symmetric coverage: one opposite lease alone cannot certify
        assert_eq!(certify(&[(0, 0), (1, 0)], &[2, 0]), Cert::Abstain);
        assert_eq!(certify(&[(0, 0), (1, 0)], &[1, 1]), Cert::Allow);
        assert_eq!(certify(&[(0, 0), (1, 0)], &[2, 1]), Cert::Deny);
    }

    #[test]
    fn contradictory_never_allow() {
        assert_eq!(certify(&[(0, 0), (0, 1)], &[1]), Cert::Deny);
        assert_eq!(certify(&[(0, 0), (0, 1)], &[2]), Cert::Deny);
    }

    #[test]
    fn tiebreak_lex_smallest() {
        let mut i = inst(vec![1, 1],
                         vec![(vec![(0, 1)], 5), (vec![(1, 1)], 5)]);
        i.budget = 1;
        assert_eq!(solve(&i).encoding, vec![0, 1]); // DENY ties ALLOW, lex wins
    }

    #[test]
    fn zero_budget_empty() {
        let mut i = inst(vec![1], vec![(vec![(0, 1)], 5)]);
        i.budget = 0;
        let s = solve(&i);
        assert_eq!(s.encoding, vec![0]);
        assert_eq!(s.value, 0);
    }

    #[test]
    fn blocked_flip_and_no_false_auth() {
        let mut i = inst(vec![1, 0], vec![(vec![(0, 1), (1, 0)], 5)]);
        i.attempts = vec![(0, 0), (1, 1)];
        let s = solve(&i);
        assert_eq!(s.blocked, 1);
        assert_eq!(s.false_auth, 0);
    }

    #[test]
    fn deny_weighted() {
        let mut i = inst(vec![1, 1], vec![
            (vec![(0, 0)], 5),
            (vec![(0, 0), (1, 1)], 5),
            (vec![(0, 1), (1, 1)], 4),
        ]);
        i.budget = 1;
        i.beta = 8;
        let s = solve(&i);
        // lease module 0 to 1 (encoding 2): DENY on (0,0) w5 beta8=40;
        // two-literal proposals abstain (module 1 unleased, coverage)
        assert_eq!(s.encoding, vec![2, 0]);
        assert_eq!(s.cert_deny, 1);
        assert_eq!(s.cert_allow, 0);
    }

    #[test]
    fn json_roundtrip_instance() {
        let text = r#"{"state":[1,0],"costs":[1,2],"budget":3,"max_leases":2,
            "alpha":1,"beta":8,"proposals":[[[0,1],[1,0],5],[[0,0],3]],
            "attempts":[[0,0]]}"#;
        let j = Parser::new(text).parse();
        let i = instance_from_json(&j);
        assert_eq!(i.proposals.len(), 2);
        assert_eq!(i.proposals[0].1, 5);
        assert_eq!(solve(&i).false_auth, 0);
    }
}
