//! AGER / AskCert: certificate-guided evidence reinspection.
//!
//! Rust port of `src/arxiv_lab/agent/askcert.py` (arXiv:2612.07766,
//! "Which Facts Deserve a Second Look? Certificate-Guided Evidence
//! Reinspection for Neuro-Symbolic LLM Reasoning").  Same definitions:
//! Dec(g,K) over completions of partial evidence K (unassigned =
//! unknown, not 0); AskCert compiles f_g to an ROBDD (lexicographic
//! variable order), restricts on K -- constant residual = decided,
//! residual variables = Rel(g,K) exactly -- and extracts a
//! subset-minimal certificate by greedy deletion in lexicographic
//! order.  Ground accepts only verbatim-quoted extractions; Revise
//! (certificate verification) accepts only quoted changes; Commit
//! (unknown resolution) submits all returned Booleans (unquoted =
//! assumed) and defaults still-unresolved Rel atoms to 0/assumed.
//! Algorithm 1 always ends decided with a subset-minimal certificate.
//!
//! Std only.  Deterministic: SplitMix64 for all test randomness.

use std::collections::{BTreeMap, BTreeSet, HashMap};

pub type Assignment = BTreeMap<String, bool>;
pub type Provenance = BTreeMap<String, String>;
/// Reader returns: atom -> (value, quotation).
pub type Entries = BTreeMap<String, (bool, String)>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decision {
    True,
    False,
    Unknown,
}

impl Decision {
    pub fn as_str(&self) -> &'static str {
        match self {
            Decision::True => "TRUE",
            Decision::False => "FALSE",
            Decision::Unknown => "UNKNOWN",
        }
    }
}

// ------------------------------------------------------------ formula AST

#[derive(Clone, Debug, PartialEq)]
pub enum Formula {
    Var(String),
    Const(bool),
    Not(Box<Formula>),
    And(Vec<Formula>),
    Or(Vec<Formula>),
    Xor(Box<Formula>, Box<Formula>),
    Implies(Box<Formula>, Box<Formula>),
    Iff(Box<Formula>, Box<Formula>),
}

pub fn var(name: &str) -> Formula {
    Formula::Var(name.to_string())
}
pub fn not(f: Formula) -> Formula {
    Formula::Not(Box::new(f))
}
pub fn and(fs: Vec<Formula>) -> Formula {
    if fs.len() == 1 {
        fs.into_iter().next().unwrap()
    } else {
        Formula::And(fs)
    }
}
pub fn or(fs: Vec<Formula>) -> Formula {
    if fs.len() == 1 {
        fs.into_iter().next().unwrap()
    } else {
        Formula::Or(fs)
    }
}

pub fn atoms_of(f: &Formula) -> Vec<String> {
    fn walk(f: &Formula, out: &mut BTreeSet<String>) {
        match f {
            Formula::Var(a) => {
                out.insert(a.clone());
            }
            Formula::Const(_) => {}
            Formula::Not(g) => walk(g, out),
            Formula::And(fs) | Formula::Or(fs) => {
                for g in fs {
                    walk(g, out);
                }
            }
            Formula::Xor(a, b) | Formula::Implies(a, b) | Formula::Iff(a, b) => {
                walk(a, out);
                walk(b, out);
            }
        }
    }
    let mut set = BTreeSet::new();
    walk(f, &mut set);
    set.into_iter().collect()
}

pub fn evaluate(f: &Formula, w: &Assignment) -> bool {
    match f {
        Formula::Var(a) => w[a],
        Formula::Const(v) => *v,
        Formula::Not(g) => !evaluate(g, w),
        Formula::And(fs) => fs.iter().all(|g| evaluate(g, w)),
        Formula::Or(fs) => fs.iter().any(|g| evaluate(g, w)),
        Formula::Xor(a, b) => evaluate(a, w) != evaluate(b, w),
        Formula::Implies(a, b) => !evaluate(a, w) || evaluate(b, w),
        Formula::Iff(a, b) => evaluate(a, w) == evaluate(b, w),
    }
}

/// Parse the parity-file encoding: var(a) const(0|1) not(f)
/// and(f;f;...) or(...) xor(f;f) implies(f;f) iff(f;f).
pub fn parse_formula(s: &str) -> Formula {
    fn parse(chars: &[char], pos: &mut usize) -> Formula {
        let start = *pos;
        while *pos < chars.len() && (chars[*pos].is_alphanumeric() || chars[*pos] == '_') {
            *pos += 1;
        }
        let name: String = chars[start..*pos].iter().collect();
        assert!(*pos < chars.len() && chars[*pos] == '(', "expected ( in {name}");
        *pos += 1;
        match name.as_str() {
            "var" | "const" => {
                let start = *pos;
                while *pos < chars.len() && chars[*pos] != ')' {
                    *pos += 1;
                }
                let arg: String = chars[start..*pos].iter().collect();
                *pos += 1; // )
                if name == "var" {
                    Formula::Var(arg)
                } else {
                    Formula::Const(arg == "1")
                }
            }
            "not" => {
                let f = parse(chars, pos);
                assert!(chars[*pos] == ')');
                *pos += 1;
                not(f)
            }
            "and" | "or" | "xor" | "implies" | "iff" => {
                let mut fs = vec![parse(chars, pos)];
                while chars[*pos] == ';' {
                    *pos += 1;
                    fs.push(parse(chars, pos));
                }
                assert!(chars[*pos] == ')');
                *pos += 1;
                match name.as_str() {
                    "and" => and(fs),
                    "or" => or(fs),
                    "xor" => {
                        let b = fs.pop().unwrap();
                        let a = fs.pop().unwrap();
                        Formula::Xor(Box::new(a), Box::new(b))
                    }
                    "implies" => {
                        let b = fs.pop().unwrap();
                        let a = fs.pop().unwrap();
                        Formula::Implies(Box::new(a), Box::new(b))
                    }
                    _ => {
                        let b = fs.pop().unwrap();
                        let a = fs.pop().unwrap();
                        Formula::Iff(Box::new(a), Box::new(b))
                    }
                }
            }
            other => panic!("unknown formula node {other}"),
        }
    }
    let chars: Vec<char> = s.chars().collect();
    let mut pos = 0;
    let f = parse(&chars, &mut pos);
    assert_eq!(pos, chars.len(), "trailing input in formula");
    f
}

// ------------------------------------------------------------------- ROBDD
// Node ids: 0 = FALSE, 1 = TRUE, >= 2 internal (var_index, low, high).

struct Bdd {
    atoms: Vec<String>,
    index: HashMap<String, usize>,
    nodes: Vec<Option<(usize, usize, usize)>>,
    unique: HashMap<(usize, usize, usize), usize>,
    apply_cache: HashMap<(u8, usize, usize), usize>,
    not_cache: HashMap<usize, usize>,
}

impl Bdd {
    fn new(atoms: Vec<String>) -> Self {
        let index = atoms.iter().enumerate().map(|(i, a)| (a.clone(), i)).collect();
        Bdd {
            atoms,
            index,
            nodes: vec![None, None],
            unique: HashMap::new(),
            apply_cache: HashMap::new(),
            not_cache: [(0, 1), (1, 0)].into_iter().collect(),
        }
    }

    fn mk(&mut self, v: usize, lo: usize, hi: usize) -> usize {
        if lo == hi {
            return lo;
        }
        if let Some(&id) = self.unique.get(&(v, lo, hi)) {
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(Some((v, lo, hi)));
        self.unique.insert((v, lo, hi), id);
        id
    }

    fn negate(&mut self, u: usize) -> usize {
        if let Some(&r) = self.not_cache.get(&u) {
            return r;
        }
        let (v, lo, hi) = self.nodes[u].unwrap();
        let lo = self.negate(lo);
        let hi = self.negate(hi);
        let r = self.mk(v, lo, hi);
        self.not_cache.insert(u, r);
        r
    }

    /// Binary apply; op_table is a 4-bit truth table indexed (u<<1)|v.
    fn apply(&mut self, op_table: u8, u: usize, v: usize) -> usize {
        if u <= 1 && v <= 1 {
            return ((op_table >> ((u << 1) | v)) & 1) as usize;
        }
        if let Some(&r) = self.apply_cache.get(&(op_table, u, v)) {
            return r;
        }
        let n = self.atoms.len();
        let uv = if u > 1 { self.nodes[u].unwrap().0 } else { n };
        let vv = if v > 1 { self.nodes[v].unwrap().0 } else { n };
        let top = uv.min(vv);
        let (u_lo, u_hi) = if uv == top {
            let (_, lo, hi) = self.nodes[u].unwrap();
            (lo, hi)
        } else {
            (u, u)
        };
        let (v_lo, v_hi) = if vv == top {
            let (_, lo, hi) = self.nodes[v].unwrap();
            (lo, hi)
        } else {
            (v, v)
        };
        let lo = self.apply(op_table, u_lo, v_lo);
        let hi = self.apply(op_table, u_hi, v_hi);
        let r = self.mk(top, lo, hi);
        self.apply_cache.insert((op_table, u, v), r);
        r
    }

    fn compile(&mut self, f: &Formula) -> usize {
        match f {
            Formula::Var(a) => {
                let i = self.index[a];
                self.mk(i, 0, 1)
            }
            Formula::Const(v) => usize::from(*v),
            Formula::Not(g) => {
                let u = self.compile(g);
                self.negate(u)
            }
            Formula::And(fs) => {
                let mut r = 1;
                for g in fs {
                    let u = self.compile(g);
                    r = self.apply(0b1000, r, u);
                }
                r
            }
            Formula::Or(fs) => {
                let mut r = 0;
                for g in fs {
                    let u = self.compile(g);
                    r = self.apply(0b1110, r, u);
                }
                r
            }
            Formula::Xor(a, b) => {
                let (u, v) = (self.compile(a), self.compile(b));
                self.apply(0b0110, u, v)
            }
            Formula::Implies(a, b) => {
                let (u, v) = (self.compile(a), self.compile(b));
                self.apply(0b1011, u, v)
            }
            Formula::Iff(a, b) => {
                let (u, v) = (self.compile(a), self.compile(b));
                self.apply(0b1001, u, v)
            }
        }
    }

    fn restrict(&mut self, u: usize, assignment: &HashMap<usize, bool>) -> usize {
        if u <= 1 {
            return u;
        }
        let (v, lo, hi) = self.nodes[u].unwrap();
        if let Some(&val) = assignment.get(&v) {
            self.restrict(if val { hi } else { lo }, assignment)
        } else {
            let lo = self.restrict(lo, assignment);
            let hi = self.restrict(hi, assignment);
            self.mk(v, lo, hi)
        }
    }

    fn residual_vars(&self, u: usize) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let mut stack = vec![u];
        let mut seen = BTreeSet::new();
        while let Some(node) = stack.pop() {
            if node <= 1 || !seen.insert(node) {
                continue;
            }
            let (v, lo, hi) = self.nodes[node].unwrap();
            out.insert(self.atoms[v].clone());
            stack.push(lo);
            stack.push(hi);
        }
        out
    }
}

// ----------------------------------------------------------------- AskCert

pub struct AskCertResult {
    pub decision: Decision,
    pub certificate: Assignment,
    pub relevant: Vec<String>,
}

pub struct RuleCard {
    pub formula: Formula,
    pub atoms: Vec<String>,
    bdd: Bdd,
    root: usize,
    dec_cache: HashMap<Vec<(String, bool)>, Decision>,
}

impl RuleCard {
    pub fn new(formula: Formula, atoms: Option<Vec<String>>) -> Self {
        let mut set: BTreeSet<String> = atoms_of(&formula).into_iter().collect();
        if let Some(extra) = atoms {
            set.extend(extra);
        }
        let atoms: Vec<String> = set.into_iter().collect();
        let mut bdd = Bdd::new(atoms.clone());
        let root = bdd.compile(&formula);
        RuleCard {
            formula,
            atoms,
            bdd,
            root,
            dec_cache: HashMap::new(),
        }
    }

    fn restrict(&mut self, k: &Assignment) -> usize {
        let idx: HashMap<usize, bool> = k
            .iter()
            .filter_map(|(a, v)| self.bdd.index.get(a).map(|&i| (i, *v)))
            .collect();
        self.bdd.restrict(self.root, &idx)
    }

    pub fn dec(&mut self, k: &Assignment) -> Decision {
        let key: Vec<(String, bool)> = k.iter().map(|(a, v)| (a.clone(), *v)).collect();
        if let Some(&d) = self.dec_cache.get(&key) {
            return d;
        }
        let r = self.restrict(k);
        let d = if r == 1 {
            Decision::True
        } else if r == 0 {
            Decision::False
        } else {
            Decision::Unknown
        };
        self.dec_cache.insert(key, d);
        d
    }

    pub fn relevant(&mut self, k: &Assignment) -> Vec<String> {
        let r = self.restrict(k);
        self.bdd.residual_vars(r).into_iter().collect()
    }

    pub fn askcert(&mut self, k: &Assignment) -> AskCertResult {
        let decision = self.dec(k);
        if decision == Decision::Unknown {
            let relevant = self.relevant(k);
            return AskCertResult {
                decision,
                certificate: Assignment::new(),
                relevant,
            };
        }
        // Greedy deletion, lexicographic order, single pass.
        let mut s = k.clone();
        for a in k.keys() {
            let mut trial = s.clone();
            trial.remove(a);
            if self.dec(&trial) == decision {
                s = trial;
            }
        }
        AskCertResult {
            decision,
            certificate: s,
            relevant: Vec::new(),
        }
    }
}

// ------------------------------------------------- Ground / Revise / Commit

fn quoted(quotation: &str, source: &str) -> bool {
    !quotation.is_empty() && source.contains(quotation)
}

pub fn ground(source: &str, extraction: &Entries) -> (Assignment, Provenance, Vec<String>) {
    let mut k = Assignment::new();
    let mut pi = Provenance::new();
    let mut rejected = Vec::new();
    for (a, (value, quotation)) in extraction {
        if quoted(quotation, source) {
            k.insert(a.clone(), *value);
            pi.insert(a.clone(), "quoted".to_string());
        } else {
            rejected.push(a.clone());
        }
    }
    (k, pi, rejected)
}

pub fn revise(
    k: &Assignment,
    pi: &Provenance,
    source: &str,
    revisions: &Entries,
) -> (Assignment, Provenance, Vec<String>, Vec<String>) {
    let (mut k, mut pi) = (k.clone(), pi.clone());
    let (mut accepted, mut rejected) = (Vec::new(), Vec::new());
    for (a, (value, quotation)) in revisions {
        if quoted(quotation, source) {
            k.insert(a.clone(), *value);
            pi.insert(a.clone(), "revised".to_string());
            accepted.push(a.clone());
        } else {
            rejected.push(a.clone());
        }
    }
    (k, pi, accepted, rejected)
}

pub fn commit(
    k: &Assignment,
    pi: &Provenance,
    source: &str,
    returns: &Entries,
    q: &[String],
) -> (Assignment, Provenance, Vec<String>) {
    let (mut k, mut pi) = (k.clone(), pi.clone());
    for a in q {
        if let Some((value, quotation)) = returns.get(a) {
            k.insert(a.clone(), *value);
            pi.insert(
                a.clone(),
                if quoted(quotation, source) {
                    "quoted"
                } else {
                    "assumed"
                }
                .to_string(),
            );
        }
    }
    let mut defaulted = Vec::new();
    for a in q {
        if !returns.contains_key(a) {
            k.insert(a.clone(), false);
            pi.insert(a.clone(), "assumed".to_string());
            defaulted.push(a.clone());
        }
    }
    (k, pi, defaulted)
}

// --------------------------------------------------------------- Algorithm 1

pub struct AgerResult {
    pub decision: Decision,
    pub certificate: Assignment,
    pub k: Assignment,
    pub provenance: Provenance,
    pub revisited: Vec<String>,
}

pub fn run_ager(
    card: &mut RuleCard,
    source: &str,
    extractor: &mut dyn FnMut(&str) -> Entries,
    verifier: &mut dyn FnMut(&[String], &str, &Assignment) -> Entries,
    resolver: &mut dyn FnMut(&[String], &str, &Assignment) -> Entries,
) -> AgerResult {
    let (mut k, mut pi, _rejected) = ground(source, &extractor(source));
    let mut revisited: Vec<String> = Vec::new();
    let mut result = card.askcert(&k);

    if result.decision != Decision::Unknown {
        let query: Vec<String> = result.certificate.keys().cloned().collect();
        revisited.extend(query.iter().cloned());
        let returns = verifier(&query, source, &k);
        let (k2, pi2, _, _) = revise(&k, &pi, source, &returns);
        k = k2;
        pi = pi2;
        result = card.askcert(&k);
    }
    if result.decision == Decision::Unknown {
        let query = result.relevant.clone();
        revisited.extend(query.iter().cloned());
        let returns = resolver(&query, source, &k);
        let (k2, pi2, _) = commit(&k, &pi, source, &returns, &query);
        k = k2;
        pi = pi2;
        result = card.askcert(&k);
    }
    assert_ne!(
        result.decision,
        Decision::Unknown,
        "Prop. 2: final state must be decided"
    );
    AgerResult {
        decision: result.decision,
        certificate: result.certificate,
        k,
        provenance: pi,
        revisited,
    }
}

// ------------------------------------------------------------ RNG + helpers

pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn chance(&mut self, p: f64) -> bool {
        self.next_f64() < p
    }
    pub fn sample(&mut self, atoms: &[String], m: usize) -> Vec<String> {
        let mut pool = atoms.to_vec();
        for i in 0..m {
            let j = i + self.below(pool.len() - i);
            pool.swap(i, j);
        }
        pool.truncate(m);
        pool
    }
}

fn lit(rng: &mut SplitMix64, a: &str) -> Formula {
    if rng.chance(0.7) {
        var(a)
    } else {
        not(var(a))
    }
}

pub fn rand_tree(rng: &mut SplitMix64, atoms: &[String], depth: usize) -> Formula {
    if depth == 0 || rng.chance(0.25) {
        let f = var(&atoms[rng.below(atoms.len())]);
        return if rng.chance(0.3) { not(f) } else { f };
    }
    match rng.below(6) {
        0 => not(rand_tree(rng, atoms, depth - 1)),
        1 | 2 => {
            let n = if rng.chance(0.66) { 2 } else { 3 };
            let fs: Vec<Formula> = (0..n).map(|_| rand_tree(rng, atoms, depth - 1)).collect();
            if rng.chance(0.5) {
                and(fs)
            } else {
                or(fs)
            }
        }
        3 => Formula::Xor(
            Box::new(rand_tree(rng, atoms, depth - 1)),
            Box::new(rand_tree(rng, atoms, depth - 1)),
        ),
        4 => Formula::Implies(
            Box::new(rand_tree(rng, atoms, depth - 1)),
            Box::new(rand_tree(rng, atoms, depth - 1)),
        ),
        _ => Formula::Iff(
            Box::new(rand_tree(rng, atoms, depth - 1)),
            Box::new(rand_tree(rng, atoms, depth - 1)),
        ),
    }
}

pub fn rand_formula(rng: &mut SplitMix64, kind: &str, atoms: &[String]) -> Formula {
    match kind {
        "tree" => {
            let depth = if rng.chance(0.5) { 3 } else { 4 };
            rand_tree(rng, atoms, depth)
        }
        "dnf" => {
            let terms = [2usize, 3, 3, 4][rng.below(4)];
            or((0..terms)
                .map(|_| {
                    let m = [3usize, 3, 4][rng.below(3)];
                    and(rng.sample(atoms, m).iter().map(|a| lit(rng, a)).collect())
                })
                .collect())
        }
        "cnf" => {
            let clauses = [3usize, 4, 5][rng.below(3)];
            and((0..clauses)
                .map(|_| {
                    let m = [2usize, 3][rng.below(2)];
                    or(rng.sample(atoms, m).iter().map(|a| lit(rng, a)).collect())
                })
                .collect())
        }
        "nested" => {
            let mut groups: Vec<Formula> = (0..3)
                .map(|_| or(rng.sample(atoms, 2).iter().map(|a| lit(rng, a)).collect()))
                .collect();
            groups.push(not(var(&atoms[rng.below(atoms.len())])));
            groups.push(var(&atoms[rng.below(atoms.len())]));
            and(groups)
        }
        "threshold" => {
            let m = [7usize, 8, 9][rng.below(3)].min(atoms.len());
            let subset = rng.sample(atoms, m);
            let k = if rng.chance(0.5) { m / 2 } else { m / 2 + 1 };
            let mut terms = Vec::new();
            fn combos(
                subset: &[String],
                k: usize,
                start: usize,
                cur: &mut Vec<String>,
                out: &mut Vec<Formula>,
            ) {
                if cur.len() == k {
                    out.push(and(cur.iter().map(|a| var(a)).collect()));
                    return;
                }
                for i in start..subset.len() {
                    cur.push(subset[i].clone());
                    combos(subset, k, i + 1, cur, out);
                    cur.pop();
                }
            }
            combos(&subset, k, 0, &mut Vec::new(), &mut terms);
            or(terms)
        }
        other => panic!("unknown kind {other}"),
    }
}

// ------------------------------------------------------- enumeration oracle

pub fn oracle_dec(formula: &Formula, atoms: &[String], k: &Assignment) -> Decision {
    let mut seen_true = false;
    let mut seen_false = false;
    for mask in 0..(1u64 << atoms.len()) {
        let w: Assignment = atoms
            .iter()
            .enumerate()
            .map(|(i, a)| (a.clone(), (mask >> i) & 1 == 1))
            .collect();
        if k.iter().all(|(a, v)| w[a] == *v) {
            if evaluate(formula, &w) {
                seen_true = true;
            } else {
                seen_false = true;
            }
            if seen_true && seen_false {
                return Decision::Unknown;
            }
        }
    }
    if seen_true {
        Decision::True
    } else {
        Decision::False
    }
}

pub fn oracle_rel(formula: &Formula, atoms: &[String], k: &Assignment) -> Vec<String> {
    let mut out = Vec::new();
    for a in atoms {
        if k.contains_key(a) {
            continue;
        }
        let mut essential = false;
        for mask in 0..(1u64 << atoms.len()) {
            let w: Assignment = atoms
                .iter()
                .enumerate()
                .map(|(i, x)| (x.clone(), (mask >> i) & 1 == 1))
                .collect();
            if k.iter().all(|(x, v)| w[x] == *v) {
                let mut w2 = w.clone();
                w2.insert(a.clone(), !w[a]);
                if evaluate(formula, &w) != evaluate(formula, &w2) {
                    essential = true;
                    break;
                }
            }
        }
        if essential {
            out.push(a.clone());
        }
    }
    out.sort(); // lexicographic, matching RuleCard::relevant / Python
    out
}

pub fn oracle_cert_ok(
    formula: &Formula,
    atoms: &[String],
    s: &Assignment,
    decision: Decision,
) -> bool {
    if oracle_dec(formula, atoms, s) != decision {
        return false;
    }
    s.keys().all(|a| {
        let mut trial = s.clone();
        trial.remove(a);
        oracle_dec(formula, atoms, &trial) != decision
    })
}
