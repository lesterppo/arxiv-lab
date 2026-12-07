"""AGER / AskCert: certificate-guided evidence reinspection.

Implements arXiv:2612.07766 ("Which Facts Deserve a Second Look?
Certificate-Guided Evidence Reinspection for Neuro-Symbolic LLM
Reasoning"): a symbolic rule card decides over partial, source-grounded
evidence extracted by a noisy reader, and reinspection is spent only on
the atoms that can matter -- the subset-minimal certificate when the
decision is already forced, or the decision-relevant unknowns when it
is not.  The paper reports certificate-guided reinspection matching or
beating exhaustive all-fact reinspection accuracy while revisiting
24-31% fewer atoms.

Mechanism, per the paper's definitions:
  * Rule card (A, R, g): Boolean atoms A, target compiles to
    f_g : {0,1}^A -> {0,1} (here a Boolean formula AST).
  * Evidence is a partial assignment K : A -> {0,1}; unassigned means
    UNKNOWN, not 0.  Completions Omega(K) = all total assignments
    extending K.  Dec(g, K) = TRUE if f_g(w) = 1 for every w in
    Omega(K), FALSE if 0 for every w, else UNKNOWN.
  * Certificate: S subset of K with Dec(g, S) = s in {TRUE, FALSE};
    subset-minimal if removing any single pair breaks sufficiency
    (not unique, not minimum-cardinality).
  * Decision-relevant unknowns Rel(g, K): essential variables of f_g
    restricted to Omega(K), among the unassigned atoms.
  * AskCert: compile f_g to a reduced ordered BDD (ROBDD), condition
    (restrict) on K.  A constant residual means decided; otherwise the
    residual variables are exactly Rel(g, K).  When decided, greedy
    deletion from S = K in lexicographic atom order, single pass,
    yields a subset-minimal certificate.
  * Ground: an extracted value is accepted only if its verbatim
    quotation appears in the source text x (source-grounded); otherwise
    the atom stays unassigned.  Provenance pi in {quoted, revised,
    assumed}.
  * Certificate verification (decided): reinspect dom(S) only; Revise
    accepts ONLY changes carrying a matching quotation.  The decision
    may maintain, flip, or become UNKNOWN (then unknown resolution).
  * Unknown resolution (undecided): reinspect Q = Rel(g, K) only;
    Commit submits ALL returned Booleans (quoted if the quotation
    matches, else assumed -- never dropped); still-unresolved Q atoms
    get the targeted default K(a) = 0, pi = assumed.  The asymmetry
    between Revise (drop unquoted) and Commit (keep unquoted) is
    deliberate in the paper.
  * Algorithm 1: Ground -> AskCert -> verify if decided -> resolve if
    UNKNOWN -> final AskCert.  The final state is always decided with a
    subset-minimal certificate (paper Prop. 2): after Commit every
    Rel atom is assigned, so the residual BDD is constant.

Formula ASTs are immutable tuples:
    ("var", name) ("const", bool) ("not", f)
    ("and", (f, ...)) ("or", (f, ...))          -- n-ary
    ("xor", f, g) ("implies", f, g) ("iff", f, g)
Build them with Var/Not/And/Or/Xor/Implies/Iff/Const.

Stdlib only, deterministic (variable order = lexicographic atom order,
which is also the greedy-deletion order).  ROBDD size is worst-case
exponential in |A|; fine for rule cards, not for arbitrary circuits.
Portable Linux; no network, no secrets.
"""

from dataclasses import dataclass, field

__all__ = [
    "Var", "Const", "Not", "And", "Or", "Xor", "Implies", "Iff",
    "atoms_of", "evaluate", "RuleCard", "AskCertResult",
    "dec", "askcert", "ground", "revise", "commit", "run_ager",
    "TRUE", "FALSE", "UNKNOWN",
]

TRUE = "TRUE"
FALSE = "FALSE"
UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------------- formula AST

def Var(name):
    return ("var", str(name))


def Const(value):
    return ("const", bool(value))


def Not(f):
    return ("not", f)


def And(*fs):
    if len(fs) == 1:
        return fs[0]
    return ("and", tuple(fs))


def Or(*fs):
    if len(fs) == 1:
        return fs[0]
    return ("or", tuple(fs))


def Xor(f, g):
    return ("xor", f, g)


def Implies(f, g):
    return ("implies", f, g)


def Iff(f, g):
    return ("iff", f, g)


def atoms_of(formula):
    """Sorted list of atoms occurring in the formula."""
    seen = set()
    stack = [formula]
    while stack:
        node = stack.pop()
        op = node[0]
        if op == "var":
            seen.add(node[1])
        elif op == "const":
            pass
        elif op == "not":
            stack.append(node[1])
        elif op in ("and", "or"):
            stack.extend(node[1])
        elif op in ("xor", "implies", "iff"):
            stack.append(node[1])
            stack.append(node[2])
        else:
            raise ValueError(f"unknown formula node {op!r}")
    return sorted(seen)


def evaluate(formula, assignment):
    """f_g(w) for a total assignment w (dict atom -> bool)."""
    op = formula[0]
    if op == "var":
        return bool(assignment[formula[1]])
    if op == "const":
        return bool(formula[1])
    if op == "not":
        return not evaluate(formula[1], assignment)
    if op == "and":
        return all(evaluate(f, assignment) for f in formula[1])
    if op == "or":
        return any(evaluate(f, assignment) for f in formula[1])
    if op == "xor":
        return evaluate(formula[1], assignment) != evaluate(formula[2], assignment)
    if op == "implies":
        return (not evaluate(formula[1], assignment)) or evaluate(formula[2], assignment)
    if op == "iff":
        return evaluate(formula[1], assignment) == evaluate(formula[2], assignment)
    raise ValueError(f"unknown formula node {op!r}")


# --------------------------------------------------------------------- ROBDD
# Node ids: 0 = FALSE terminal, 1 = TRUE terminal, >=2 internal.
# Internal node = (var_index, low, high); var_index into RuleCard.atoms
# (lexicographic order).  mk() enforces reduction (low == high collapses)
# and uniqueness (hash-consing), so equal functions share a node id.

class _BDD:
    def __init__(self, atoms):
        self.atoms = atoms
        self.index = {a: i for i, a in enumerate(atoms)}
        self.nodes = [None, None]          # id -> (var_index, low, high)
        self.unique = {}
        self._apply_cache = {}
        self._not_cache = {0: 1, 1: 0}
        self._restrict_cache = {}

    def mk(self, var_index, low, high):
        if low == high:
            return low
        key = (var_index, low, high)
        node_id = self.unique.get(key)
        if node_id is None:
            node_id = len(self.nodes)
            self.nodes.append(key)
            self.unique[key] = node_id
        return node_id

    def var_node(self, name):
        return self.mk(self.index[name], 0, 1)

    def negate(self, u):
        r = self._not_cache.get(u)
        if r is None:
            v, lo, hi = self.nodes[u]
            r = self.mk(v, self.negate(lo), self.negate(hi))
            self._not_cache[u] = r
        return r

    def apply(self, op_table, u, v):
        """Binary apply; op_table is a 4-bit truth table indexed by
        (u_bit << 1) | v_bit."""
        if u <= 1 and v <= 1:
            return (op_table >> ((u << 1) | v)) & 1
        key = (op_table, u, v)
        r = self._apply_cache.get(key)
        if r is not None:
            return r
        uv = self.nodes[u][0] if u > 1 else len(self.atoms)
        vv = self.nodes[v][0] if v > 1 else len(self.atoms)
        top = min(uv, vv)
        u_lo, u_hi = (self.nodes[u][1], self.nodes[u][2]) if uv == top else (u, u)
        v_lo, v_hi = (self.nodes[v][1], self.nodes[v][2]) if vv == top else (v, v)
        r = self.mk(top,
                    self.apply(op_table, u_lo, v_lo),
                    self.apply(op_table, u_hi, v_hi))
        self._apply_cache[key] = r
        return r

    def compile(self, formula):
        op = formula[0]
        if op == "var":
            return self.var_node(formula[1])
        if op == "const":
            return 1 if formula[1] else 0
        if op == "not":
            return self.negate(self.compile(formula[1]))
        if op == "and":
            r = 1
            for f in formula[1]:
                r = self.apply(0b1000, r, self.compile(f))   # AND
            return r
        if op == "or":
            r = 0
            for f in formula[1]:
                r = self.apply(0b1110, r, self.compile(f))   # OR
            return r
        if op == "xor":
            return self.apply(0b0110, self.compile(formula[1]),
                              self.compile(formula[2]))
        if op == "implies":
            return self.apply(0b1011, self.compile(formula[1]),
                              self.compile(formula[2]))
        if op == "iff":
            return self.apply(0b1001, self.compile(formula[1]),
                              self.compile(formula[2]))
        raise ValueError(f"unknown formula node {op!r}")

    def restrict(self, u, assignment_idx):
        """Condition node u on {var_index: bool}; returns residual node."""
        if u <= 1:
            return u
        key = (u, tuple(sorted(assignment_idx.items())))
        r = self._restrict_cache.get(key)
        if r is not None:
            return r
        v, lo, hi = self.nodes[u]
        if v in assignment_idx:
            r = self.restrict(hi if assignment_idx[v] else lo, assignment_idx)
        else:
            r = self.mk(v, self.restrict(lo, assignment_idx),
                        self.restrict(hi, assignment_idx))
        self._restrict_cache[key] = r
        return r

    def residual_vars(self, u):
        """Atom names occurring in the residual BDD rooted at u."""
        out = set()
        stack = [u]
        seen = set()
        while stack:
            node = stack.pop()
            if node <= 1 or node in seen:
                continue
            seen.add(node)
            v, lo, hi = self.nodes[node]
            out.add(self.atoms[v])
            stack.append(lo)
            stack.append(hi)
        return out


# ------------------------------------------------------------------- AskCert

@dataclass
class AskCertResult:
    decision: str                    # TRUE / FALSE / UNKNOWN
    certificate: dict = field(default_factory=dict)   # S, when decided
    relevant: list = field(default_factory=list)      # Rel(g,K), when UNKNOWN


class RuleCard:
    """A compiled rule card: formula + its ROBDD (lexicographic order)."""

    def __init__(self, formula, atoms=None):
        self.formula = formula
        # A may name atoms beyond those occurring in f_g; they are never
        # essential, hence never in Rel and never survive in a certificate.
        self.atoms = sorted(set(atoms) | set(atoms_of(formula))) if atoms \
            else atoms_of(formula)
        self._bdd = _BDD(self.atoms)
        self._root = self._bdd.compile(formula)
        self._dec_cache = {}

    def _restrict(self, K):
        idx = {self._bdd.index[a]: bool(v) for a, v in K.items()
               if a in self._bdd.index}
        return self._bdd.restrict(self._root, idx)

    def dec(self, K):
        """Dec(g, K) in {TRUE, FALSE, UNKNOWN}."""
        key = tuple(sorted((a, bool(v)) for a, v in K.items()))
        decision = self._dec_cache.get(key)
        if decision is None:
            r = self._restrict(K)
            decision = TRUE if r == 1 else FALSE if r == 0 else UNKNOWN
            self._dec_cache[key] = decision
        return decision

    def relevant(self, K):
        """Rel(g, K): essential unassigned atoms (residual BDD vars)."""
        return sorted(self._bdd.residual_vars(self._restrict(K)))

    def askcert(self, K):
        """AskCert(g, K): decision plus subset-minimal certificate when
        decided (greedy deletion, lexicographic order, single pass), or
        Rel(g, K) when UNKNOWN."""
        K = {a: bool(v) for a, v in K.items()}
        decision = self.dec(K)
        if decision == UNKNOWN:
            return AskCertResult(decision=UNKNOWN, relevant=self.relevant(K))
        S = dict(K)
        for a in sorted(K):
            trial = {x: v for x, v in S.items() if x != a}
            if self.dec(trial) == decision:
                S = trial
        return AskCertResult(decision=decision, certificate=S)


def dec(formula, K):
    return RuleCard(formula).dec(K)


def askcert(formula, K):
    return RuleCard(formula).askcert(K)


# ------------------------------------------------- Ground / Revise / Commit
# Reader returns are dicts atom -> (value, quotation).  A quotation
# "matches" iff it is non-empty and appears verbatim in the source text.

def _quoted(quotation, source_text):
    return bool(quotation) and quotation in source_text


def ground(source_text, extraction):
    """Ground: accept only source-quoted extracted values.

    Returns (K, provenance, rejected): unquoted atoms stay unassigned.
    """
    K, pi, rejected = {}, {}, []
    for a in sorted(extraction):
        value, quotation = extraction[a]
        if _quoted(quotation, source_text):
            K[a] = bool(value)
            pi[a] = "quoted"
        else:
            rejected.append(a)
    return K, pi, rejected


def revise(K, pi, source_text, revisions):
    """Revise (certificate verification): accept ONLY quoted changes.

    Unquoted revisions are rejected and the old value/provenance stand.
    Accepted changes get provenance "revised".  Returns
    (K, pi, accepted, rejected); inputs are not mutated.
    """
    K, pi = dict(K), dict(pi)
    accepted, rejected = [], []
    for a in sorted(revisions):
        value, quotation = revisions[a]
        if _quoted(quotation, source_text):
            K[a] = bool(value)
            pi[a] = "revised"
            accepted.append(a)
        else:
            rejected.append(a)
    return K, pi, accepted, rejected


def commit(K, pi, source_text, returns, Q):
    """Commit (unknown resolution): submit ALL returned Booleans for Q.

    Quoted returns get provenance "quoted", unquoted ones "assumed"
    (kept, not dropped -- the deliberate asymmetry vs Revise).
    Still-unresolved Q atoms get the targeted default 0 / "assumed";
    atoms outside Q are never defaulted.  Returns
    (K, pi, defaulted); inputs are not mutated.
    """
    K, pi = dict(K), dict(pi)
    for a in sorted(Q):
        if a in returns:
            value, quotation = returns[a]
            K[a] = bool(value)
            pi[a] = "quoted" if _quoted(quotation, source_text) else "assumed"
    defaulted = []
    for a in sorted(Q):
        if a not in returns:
            K[a] = False
            pi[a] = "assumed"
            defaulted.append(a)
    return K, pi, defaulted


# --------------------------------------------------------------- Algorithm 1

@dataclass
class AgerResult:
    decision: str
    certificate: dict
    K: dict
    provenance: dict
    revisited: list                  # atoms sent back for reinspection
    stages: list                     # trace of stage dicts


def run_ager(card, source_text, extractor, verifier, resolver):
    """Algorithm 1 (AGER).

    card: RuleCard.  Callables (all receive the source text):
      extractor(source) -> {atom: (value, quotation)}
      verifier(atoms, source, K) -> {atom: (value, quotation)}
          asked only about dom(S) of the current certificate;
      resolver(atoms, source, K) -> {atom: (value, quotation)}
          asked only about Rel(g, K).
    Final state is decided with a subset-minimal certificate.
    """
    if not isinstance(card, RuleCard):
        card = RuleCard(card)
    stages = []
    K, pi, rejected = ground(source_text, extractor(source_text))
    stages.append({"stage": "ground", "K": dict(K), "rejected": rejected})
    revisited = []

    result = card.askcert(K)
    stages.append({"stage": "askcert", "decision": result.decision,
                   "certificate": dict(result.certificate),
                   "relevant": list(result.relevant)})

    if result.decision != UNKNOWN:
        query = sorted(result.certificate)
        revisited.extend(query)
        K, pi, accepted, rej = revise(
            K, pi, source_text, verifier(list(query), source_text, dict(K)))
        stages.append({"stage": "verify", "queried": query,
                       "accepted": accepted, "rejected": rej})
        result = card.askcert(K)
        stages.append({"stage": "askcert", "decision": result.decision,
                       "certificate": dict(result.certificate),
                       "relevant": list(result.relevant)})

    if result.decision == UNKNOWN:
        query = list(result.relevant)
        revisited.extend(query)
        K, pi, defaulted = commit(
            K, pi, source_text,
            resolver(list(query), source_text, dict(K)), query)
        stages.append({"stage": "resolve", "queried": query,
                       "defaulted": defaulted})
        result = card.askcert(K)
        stages.append({"stage": "askcert", "decision": result.decision,
                       "certificate": dict(result.certificate),
                       "relevant": list(result.relevant)})

    assert result.decision != UNKNOWN, "Prop. 2: final state must be decided"
    return AgerResult(decision=result.decision,
                      certificate=result.certificate, K=K, provenance=pi,
                      revisited=revisited, stages=stages)
