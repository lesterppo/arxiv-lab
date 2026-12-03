"""Copula: sound sharing of stochastic nodes across runs of agentic
systems (arXiv:2612.00629).

The paper's claim: a run is a DAG of model and non-model calls; sharing
a stochastic node's sample never changes the distribution any one run
sees, only the correlation between runs -- so whether runs share is an
experimental-design choice set by how outputs are used. Sharing is a
pure saving for a run whose output is not combined with other runs',
usually lowers the variance of the difference between compared runs
(an edit vs its base), and raises the variance of the mean of
replicates. Copula keys sharing by purpose: single-run outputs share,
A/B comparisons share the nodes the edit did not change, and replicate
means draw independently. The numbered-cache baseline numbers
repeated calls (the k-th identical call reads the k-th stored sample,
model calls only): repeated calls stay independent, but a replicate
meant to be averaged re-reads earlier runs' samples, and a random
non-model call upstream changes every downstream request, so costly
downstream calls re-run.

This module reproduces the mechanism deterministically on synthetic
DAGs: stochastic nodes with seeded draws, a numbered-cache baseline
and the Copula purpose-keyed sharing policy, and experiments that
measure the single-run output distribution, the A/B difference
variance, the replicate-mean variance, and the token/CPU savings of
pipeline and code-repair edits against the paper's numbers.

Sharing semantics, as implemented here. A cache key is (node index,
version, the exact float bits of the node's dependency values), so a
downstream node's key changes exactly when its inputs change, and an
edit bumps the version of the nodes it changes. The store's own RNG
draws every stored sample, so a stored sample depends only on the
store seed, never on which run populated the store. Seeding rule:
a store's RNG and a run's RNG must never share a seed -- SplitMix64
streams from equal seeds are identical, so a run seeded like its
store would re-draw the store's first sample as its own first fresh
draw. Callers offset run seeds by 1000003 wherever a run and its
store are both used (see `run_replicate_set`,
`experiment_distribution`, `experiment_nonmodel`). Policies:

- "independent": no cache, every call draws fresh from the run RNG.
- "numbered": the baseline. Model nodes only: the k-th identical
  call in a run reads the k-th stored sample for that key, drawn from
  the store RNG on first miss; the store persists across runs, so a
  replicate re-reads earlier runs' samples. Non-model nodes always
  draw fresh, so a random non-model node upstream changes every
  downstream request and forces downstream re-execution.
- "shared": the Copula policy for the "single" and "ab" purposes.
  One stored sample per key, read on hit, drawn from the store RNG
  and stored on miss. An A/B pair shares one store: the base run
  populates it, the edit run hits every node the edit did not change
  (or downstream of one it changed) and re-draws the rest.
- "replicate": the Copula policy for the replicate-mean purpose.
  Never shares; every call draws fresh, exactly like "independent"
  (kept as a separate name so the purpose is explicit at call sites).

One deliberate modelling choice, documented here: "shared" also
shares a repeated identical call *within* one run (one sample per
key), while "numbered" keeps repeated calls independent by design.
A repeat that must be independent (e.g. a self-consistency vote)
is a replicate purpose and must use "replicate", not "shared" --
this is the same distinction the paper's numbering exists to make.

Pure stdlib. Determinism flows through SplitMix64 (same u64
arithmetic and draw order as the Rust port); normals use an
Irwin-Hall-12 sum so the only float operations anywhere are +, -, *
and /, which are bit-identical across Python and Rust. Float sums
that feed a decision use `_fsum` (plain left-to-right): CPython
3.12+ built-in sum() uses Neumaier compensated summation for floats,
which can differ by 1 ulp from a naive left-to-right sum. Cache keys
embed the exact float bits of dependency values (`struct.pack(">d",
v)`; the Rust port uses `f64::to_bits`).
"""

import bisect
import math
import struct

CANONICAL_SEED = 20261203
N_DIST = 5000        # runs per group, experiment A (distribution)
N_AB_PAIRS = 5000    # A/B pairs, experiment B (difference variance)
N_REP_SETS = 5000    # replicate sets, experiment C (replicate mean)
N_REPS = 8           # replicates per set
AB_DELTA = 0.5       # true mean shift of the edited node
AB_CHANGED = 3       # node index changed by the A/B edit (0-based)

POLICIES = ("independent", "numbered", "shared", "replicate")
PURPOSES = {"single": "shared", "ab": "shared", "replicate": "replicate"}

_MASK64 = (1 << 64) - 1


class SplitMix64:
    """Deterministic RNG; bit-identical to the Rust port."""

    def __init__(self, seed):
        self.state = seed & _MASK64

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return (z ^ (z >> 31)) & _MASK64

    def uniform(self):
        """Uniform in [0, 1)."""
        return (self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    def normal01(self):
        """Approx N(0, 1) via Irwin-Hall-12: sum of 12 uniforms minus 6.

        Addition only, so the result is bit-identical in Python and Rust
        (no log/cos/sin, whose libm results need not match bit for bit).
        """
        s = 0.0
        for _ in range(12):
            s += self.uniform()
        return s - 6.0


def _fsum(values):
    """Plain left-to-right float sum (see module docstring)."""
    s = 0.0
    for v in values:
        s += v
    return s


def _mean(values):
    return _fsum(values) / len(values)


def _var(values):
    """Sample variance (ddof=1), two-pass, plain left-to-right sums."""
    m = _mean(values)
    return _fsum([(v - m) * (v - m) for v in values]) / (len(values) - 1)


def _bits(value):
    """Exact float bits, for cache keys (Rust: f64::to_bits)."""
    return struct.pack(">d", value)


def policy_for_purpose(purpose):
    """Map a Copula purpose ("single" / "ab" / "replicate") to the
    cache policy that serves it."""
    if purpose not in PURPOSES:
        raise ValueError("unknown purpose: %r" % (purpose,))
    return PURPOSES[purpose]


class Node:
    """One stochastic DAG node: a model or non-model call.

    `deps` are indices of upstream nodes (must precede this node in
    the DAG's list); `input_scale` weights how much each dependency's
    sampled value shifts this node's value (0.0 = the value does not
    depend on its inputs, but the cache key still does -- a changed
    input is a changed request, so the node re-executes); `weight`
    is the node's weight in the run output.
    """

    __slots__ = ("name", "kind", "mean", "sd", "tokens", "cpu", "deps",
                 "input_scale", "weight")

    def __init__(self, name, kind, mean, sd, tokens, cpu, deps=(),
                 input_scale=0.0, weight=1.0):
        if kind not in ("model", "nonmodel"):
            raise ValueError("unknown kind: %r" % (kind,))
        self.name = name
        self.kind = kind
        self.mean = mean
        self.sd = sd
        self.tokens = tokens
        self.cpu = cpu
        self.deps = tuple(deps)
        self.input_scale = input_scale
        self.weight = weight


class Dag:
    """A run: an ordered list of nodes (topological order)."""

    def __init__(self, nodes):
        self.nodes = list(nodes)
        for i, node in enumerate(self.nodes):
            for d in node.deps:
                if not 0 <= d < i:
                    raise ValueError(
                        "node %d depends on %d, not an earlier node"
                        % (i, d))

    def output(self, values):
        """Run output: weighted sum of node values. Nodes a partial
        plan never executed contribute nothing (their value is None)."""
        return _fsum([n.weight * v for n, v in zip(self.nodes, values)
                      if v is not None])


class Store:
    """The shared sample store for one cache.

    `shared` maps a key to the one stored sample (Copula policy);
    `numbered` maps a key to the list of samples in draw order
    (numbered-cache baseline). A key is (node index, version, the
    exact float bits of the node's dependency values). The store's
    own RNG draws every stored sample.
    """

    def __init__(self, seed):
        self.rng = SplitMix64(seed)
        self.shared = {}
        self.numbered = {}


def _fresh(node, rng, values, shift):
    """Draw a node's value: mean + shift + sd * z + input_scale *
    each dependency's sampled value, in that order."""
    v = node.mean + shift + node.sd * rng.normal01()
    for d in node.deps:
        v += node.input_scale * values[d]
    return v


def run_dag(dag, policy, store, run_seed, versions=None, mean_shift=None,
            plan=None):
    """Execute a DAG run under a cache policy; return a result dict.

    `policy` is one of "independent", "numbered", "shared",
    "replicate" (see the module docstring). `store` is the shared
    sample store (ignored by "independent"/"replicate"; a fresh
    store per A/B pair or replicate set is what makes pairs/sets
    independent of each other). `versions` maps node index ->
    version (an edit bumps the version of the nodes it changes);
    `mean_shift` maps node index -> added mean (the edit's effect).
    `plan` is the execution order as node indices (default: every
    node once, in DAG order); repeats are allowed, which is how a
    repeated identical call inside one run is modelled.

    Returns a dict: per-node final values, per-call values in plan
    order, run output, token/CPU cost of the nodes actually executed,
    per-node executed flags, and cache-hit count.
    """
    if policy not in POLICIES:
        raise ValueError("unknown policy: %r" % (policy,))
    versions = versions or {}
    mean_shift = mean_shift or {}
    run_rng = SplitMix64(run_seed)
    n = len(dag.nodes)
    values = [None] * n
    executed = [False] * n
    call_values = []
    call_counts = {}
    hits = 0
    cost_tokens = 0
    cost_cpu = 0
    if plan is None:
        plan = list(range(n))
    for idx in plan:
        node = dag.nodes[idx]
        for d in node.deps:
            if values[d] is None:
                raise ValueError(
                    "node %d executed before dependency %d" % (idx, d))
        key = (idx, versions.get(idx, 0),
               tuple(_bits(values[d]) for d in node.deps))
        shift = mean_shift.get(idx, 0.0)
        if policy in ("independent", "replicate"):
            value = _fresh(node, run_rng, values, shift)
            executed[idx] = True
            cost_tokens += node.tokens
            cost_cpu += node.cpu
        elif policy == "numbered":
            if node.kind != "model":
                # Numbered caches number model calls only: a random
                # non-model node always draws fresh.
                value = _fresh(node, run_rng, values, shift)
                executed[idx] = True
                cost_tokens += node.tokens
                cost_cpu += node.cpu
            else:
                k = call_counts.get(key, 0)
                call_counts[key] = k + 1
                samples = store.numbered.get(key)
                if samples is not None and k < len(samples):
                    value = samples[k]
                    hits += 1
                else:
                    value = _fresh(node, store.rng, values, shift)
                    if samples is None:
                        store.numbered[key] = [value]
                    else:
                        samples.append(value)
                    executed[idx] = True
                    cost_tokens += node.tokens
                    cost_cpu += node.cpu
        elif policy == "shared":
            if key in store.shared:
                value = store.shared[key]
                hits += 1
            else:
                value = _fresh(node, store.rng, values, shift)
                store.shared[key] = value
                executed[idx] = True
                cost_tokens += node.tokens
                cost_cpu += node.cpu
        values[idx] = value
        call_values.append(value)
    return {
        "values": values,
        "call_values": call_values,
        "output": dag.output(values),
        "cost_tokens": cost_tokens,
        "cost_cpu": cost_cpu,
        "executed": executed,
        "hits": hits,
    }


# --- DAGs ---------------------------------------------------------------
#
# AB_DAG (experiments A-C): four parallel nodes, no dependencies, so
# the variance arithmetic is exact. Node 3 ("answer") carries half
# the output variance (sd 2.0 of 1+1+1+4): the A/B edit changes only
# node 3, so the shared-vs-independent difference-variance ratio is
# 4/7 = 0.571, inside the paper's 0.51-0.59. Node 1 ("exec") is the
# non-model node: under the numbered cache it is never shared, so
# the replicate-mean variance ratio is 7.0 for the numbered cache
# (model nodes shared, non-model fresh) and 8.0 for full sharing.

def ab_dag():
    return Dag([
        Node("retrieve", "model", 0.0, 1.0, 100, 10),
        Node("exec", "nonmodel", 0.0, 1.0, 100, 10),
        Node("draft", "model", 0.0, 1.0, 100, 10),
        Node("answer", "model", 0.0, 2.0, 100, 10),
    ])


AB_DAG = ab_dag()

# PIPELINE_DAG (experiment D): a synthetic-data pipeline, two chains
# off a shared root. The edit changes node 5 ("paraphrase"), so nodes
# 5-8 re-execute (4 of 9 nodes): token ratio 4/9 = 0.444, inside the
# paper's 0.39-0.49 for pipeline edits. input_scale 0.5 makes
# downstream values genuinely depend on upstream ones, so the
# re-execution is necessary, not an artefact of keying.

def pipeline_dag():
    return Dag([
        Node("ingest", "model", 0.0, 1.0, 100, 10),
        Node("clean", "model", 0.0, 1.0, 100, 10,
             deps=(0,), input_scale=0.5),
        Node("filter", "model", 0.0, 1.0, 100, 10,
             deps=(1,), input_scale=0.5),
        Node("augment", "model", 0.0, 1.0, 100, 10,
             deps=(2,), input_scale=0.5),
        Node("validate", "model", 0.0, 1.0, 100, 10,
             deps=(3,), input_scale=0.5),
        Node("paraphrase", "model", 0.0, 1.0, 100, 10,
             deps=(0,), input_scale=0.5),
        Node("translate", "model", 0.0, 1.0, 100, 10,
             deps=(5,), input_scale=0.5),
        Node("dedup", "model", 0.0, 1.0, 100, 10,
             deps=(6,), input_scale=0.5),
        Node("package", "model", 0.0, 1.0, 100, 10,
             deps=(7,), input_scale=0.5),
    ])


PIPELINE_DAG = pipeline_dag()
PIPELINE_CHANGED = (5,)

# REPAIR_DAG (experiment D): a code-repair agent. The edit changes
# the two leaf nodes (3 "draft_fix", 5 "verify"): token ratio
# (250+100)/1000 = 0.35 (paper 0.34), CPU ratio (40+20)/150 = 0.40
# (paper 0.39).

def repair_dag():
    return Dag([
        Node("read_issue", "model", 0.0, 1.0, 120, 15),
        Node("locate", "model", 0.0, 1.0, 180, 20,
             deps=(0,), input_scale=0.5),
        Node("read_tests", "model", 0.0, 1.0, 200, 30),
        Node("draft_fix", "model", 0.0, 1.0, 250, 40,
             deps=(1,), input_scale=0.5),
        Node("run_tests", "nonmodel", 0.0, 1.0, 150, 25,
             deps=(2,), input_scale=0.5),
        Node("verify", "model", 0.0, 1.0, 100, 20,
             deps=(4,), input_scale=0.5),
    ])


REPAIR_DAG = repair_dag()
REPAIR_CHANGED = (3, 5)

# NONMODEL_DAG (experiment E): a random non-model call (code
# execution) upstream of a model call whose request embeds its
# output. Under the numbered cache (model calls only) the second
# run re-draws the non-model node, the model call's request changes,
# and it re-executes at full cost; under Copula both nodes are
# shared and the second run costs nothing.

def nonmodel_dag():
    return Dag([
        Node("code_exec", "nonmodel", 0.0, 1.0, 500, 100),
        Node("model_call", "model", 0.0, 1.0, 1000, 10,
             deps=(0,), input_scale=1.0),
    ])


NONMODEL_DAG = nonmodel_dag()


# --- Analytic oracles ---------------------------------------------------

def analytic_ab_var_ratio(dag, changed):
    """Var(D) shared / Var(D) independent for an A/B edit, from the
    node variances alone: only the changed nodes' variance survives
    sharing, everything else cancels."""
    num = _fsum([dag.nodes[c].sd * dag.nodes[c].sd for c in changed])
    den = _fsum([nd.sd * nd.sd for nd in dag.nodes])
    return num / den


def analytic_replicate_ratio(dag, policy, n_rep):
    """Var(mean of n_rep replicates) under `policy`, divided by the
    independent-replicates value. Shared nodes contribute their full
    variance to the mean (all replicates identical); fresh nodes
    contribute variance / n_rep. For the numbered cache only model
    nodes are shared; for "shared" every node is."""
    total = _fsum([nd.sd * nd.sd for nd in dag.nodes])
    if policy == "shared":
        shared_var = total
    elif policy == "numbered":
        shared_var = _fsum([nd.sd * nd.sd for nd in dag.nodes
                            if nd.kind == "model"])
    elif policy in ("replicate", "independent"):
        shared_var = 0.0
    else:
        raise ValueError("unknown policy: %r" % (policy,))
    fresh_var = total - shared_var
    return (shared_var + fresh_var / n_rep) / (total / n_rep)


# --- Experiments ---------------------------------------------------------

def ks_statistic(a, b):
    """Two-sample Kolmogorov-Smirnov statistic: max over x of
    |F1(x) - F2(x)|, F counting values <= x."""
    sa = sorted(a)
    sb = sorted(b)
    n, m = len(sa), len(sb)
    d = 0.0
    for x in sa:
        f1 = bisect.bisect_right(sa, x) / n
        f2 = bisect.bisect_right(sb, x) / m
        if abs(f1 - f2) > d:
            d = abs(f1 - f2)
    for x in sb:
        f1 = bisect.bisect_right(sa, x) / n
        f2 = bisect.bisect_right(sb, x) / m
        if abs(f1 - f2) > d:
            d = abs(f1 - f2)
    return d


def experiment_distribution(n_runs=N_DIST, seed0=CANONICAL_SEED):
    """Claim 1: sharing never changes the distribution any one run
    sees. Each iteration populates a fresh store with a source run
    and reads the subject run's output from it; the control draws
    fresh. The two output samples must be indistinguishable (KS,
    mean, variance). Also: two runs sharing one store are identical
    (perfect correlation), while the marginal is unchanged."""
    dag = AB_DAG
    shared_out, indep_out = [], []
    for i in range(n_runs):
        seed = seed0 + i
        store = Store(seed)
        run_dag(dag, "shared", store, seed)  # source run populates
        subj = run_dag(dag, "shared", store, seed)  # subject reads
        shared_out.append(subj["output"])
        # Control: an independent RNG stream (different seed offset),
        # so the KS test genuinely compares two independent samples
        # from the alleged same distribution -- not the same stream
        # twice, which would make KS = 0 by construction.
        ind = run_dag(dag, "independent", None, seed0 + 1000003 + i)
        indep_out.append(ind["output"])
    store = Store(seed0)
    r1 = run_dag(dag, "shared", store, seed0)
    r2 = run_dag(dag, "shared", store, seed0)
    var_s = _var(shared_out)
    var_i = _var(indep_out)
    return {
        "n_runs": n_runs,
        "ks": ks_statistic(shared_out, indep_out),
        "mean_shared": _mean(shared_out),
        "mean_indep": _mean(indep_out),
        "var_shared": var_s,
        "var_indep": var_i,
        "var_ratio": var_s / var_i,
        "shared_runs_identical": r1["values"] == r2["values"],
        "second_run_cost_tokens": r2["cost_tokens"],
        "second_run_hits": r2["hits"],
    }


def run_ab_pair(dag, pair_seed, changed, delta, policy):
    """One A/B pair: base vs edited run.

    "shared" (Copula, one fresh store per pair): base and edit share
    within the pair -- the edit run hits every node the edit did not
    change. "independent": no sharing at all. Pairs are independent
    of each other in both cases (fresh store / fresh run RNGs)."""
    if policy == "shared":
        store = Store(pair_seed)
        base = run_dag(dag, "shared", store, pair_seed)
        edit = run_dag(dag, "shared", store, pair_seed + 1,
                       versions={c: 1 for c in changed},
                       mean_shift={c: delta for c in changed})
    elif policy == "independent":
        base = run_dag(dag, "independent", None, pair_seed)
        edit = run_dag(dag, "independent", None, pair_seed + 7919,
                       mean_shift={c: delta for c in changed})
    else:
        raise ValueError("unknown policy: %r" % (policy,))
    return base, edit


def experiment_ab(n_pairs=N_AB_PAIRS, seed0=CANONICAL_SEED):
    """Claim 2: sharing lowers the variance of the difference between
    compared runs. Also reports the cost of reaching matched
    precision: pairs needed scale with Var(D), and a shared pair
    costs 5 node executions against 8 independent (base 4 + edit 1
    changed node, vs 4 + 4)."""
    dag = AB_DAG
    d_shared, d_indep = [], []
    cost_shared = cost_indep = 0
    for i in range(n_pairs):
        seed = seed0 + i
        base, edit = run_ab_pair(dag, seed, {AB_CHANGED}, AB_DELTA,
                                 "shared")
        d_shared.append(edit["output"] - base["output"])
        cost_shared += base["cost_tokens"] + edit["cost_tokens"]
        base, edit = run_ab_pair(dag, seed, {AB_CHANGED}, AB_DELTA,
                                 "independent")
        d_indep.append(edit["output"] - base["output"])
        cost_indep += base["cost_tokens"] + edit["cost_tokens"]
    var_s = _var(d_shared)
    var_i = _var(d_indep)
    var_ratio = var_s / var_i
    pair_cost_ratio = (cost_shared / n_pairs) / (cost_indep / n_pairs)
    return {
        "n_pairs": n_pairs,
        "true_delta": AB_DELTA,
        "mean_diff_shared": _mean(d_shared),
        "mean_diff_indep": _mean(d_indep),
        "var_diff_shared": var_s,
        "var_diff_indep": var_i,
        "var_ratio": var_ratio,
        "analytic_var_ratio": analytic_ab_var_ratio(dag, {AB_CHANGED}),
        "pair_cost_ratio": pair_cost_ratio,
        "pairs_needed_ratio": var_ratio,
        "matched_precision_cost_ratio": var_ratio * pair_cost_ratio,
    }


def run_replicate_set(dag, set_seed, policy, n_rep=N_REPS):
    """One set of n_rep replicates of the same run: a fresh store per
    set, so sets are independent of each other. Under "numbered" the
    replicates re-read the stored model samples; under "shared" they
    re-read everything; under "replicate"/"independent" each draws
    fresh."""
    store = Store(set_seed)
    # Run seeds are offset by 1000003 from the store seed (see the
    # seeding rule in the module docstring): a run seeded like its
    # store would re-draw the store's first sample. They are also
    # spaced by 7919 per replicate -- seeding consecutive replicates
    # as set_seed + r would make neighbouring sets share 7 of 8
    # replicate seeds (a sliding window), so the set means would not
    # be independent samples and the variance estimate's standard
    # error would be ~3x the naive value.
    return [run_dag(dag, policy, store,
                    set_seed * 7919 + 1000003 + r)["output"]
            for r in range(n_rep)]


def experiment_replicates(n_sets=N_REP_SETS, n_rep=N_REPS,
                          seed0=CANONICAL_SEED):
    """Claim 3: sharing raises the variance of the mean of
    replicates. The numbered cache (the paper's baseline) has the
    same flaw for model nodes; the Copula replicate purpose draws
    independently and matches the independent control."""
    dag = AB_DAG
    means = {p: [] for p in
             ("numbered", "shared", "replicate", "independent")}
    # Fraction of sets whose replicates are all bit-identical: 1.0
    # for full sharing (the correlation claim 3 is about), 0.0 for
    # independent draws. The numbered cache sits in between -- model
    # nodes shared, the non-model node fresh -- so its sets differ.
    all_identical = {p: 0 for p in means}
    for i in range(n_sets):
        seed = seed0 + i
        for p in means:
            outs = run_replicate_set(dag, seed, p, n_rep)
            means[p].append(_mean(outs))
            if all(v == outs[0] for v in outs):
                all_identical[p] += 1
    var_m = {p: _var(v) for p, v in means.items()}
    base = var_m["independent"]
    return {
        "n_sets": n_sets,
        "n_reps": n_rep,
        "var_mean_numbered": var_m["numbered"],
        "var_mean_shared": var_m["shared"],
        "var_mean_replicate": var_m["replicate"],
        "var_mean_independent": base,
        "ratio_numbered": var_m["numbered"] / base,
        "ratio_shared": var_m["shared"] / base,
        "ratio_replicate": var_m["replicate"] / base,
        "frac_sets_all_identical_numbered": all_identical["numbered"] / n_sets,
        "frac_sets_all_identical_shared": all_identical["shared"] / n_sets,
        "frac_sets_all_identical_replicate": all_identical["replicate"] / n_sets,
        "frac_sets_all_identical_independent": all_identical["independent"] / n_sets,
        "analytic_ratio_numbered": analytic_replicate_ratio(
            dag, "numbered", n_rep),
        "analytic_ratio_shared": analytic_replicate_ratio(
            dag, "shared", n_rep),
    }


def _edit_savings(dag, changed, seed):
    """Full-rerun cost vs edit-run cost under Copula sharing."""
    store = Store(seed)
    base = run_dag(dag, "shared", store, seed)
    edit = run_dag(dag, "shared", store, seed + 1,
                   versions={c: 1 for c in changed},
                   mean_shift={c: AB_DELTA for c in changed})
    return {
        "full_tokens": base["cost_tokens"],
        "edit_tokens": edit["cost_tokens"],
        "token_ratio": edit["cost_tokens"] / base["cost_tokens"],
        "full_cpu": base["cost_cpu"],
        "edit_cpu": edit["cost_cpu"],
        "cpu_ratio": edit["cost_cpu"] / base["cost_cpu"],
        "speedup": base["cost_tokens"] / edit["cost_tokens"],
        "executed_edit": [i for i, e in enumerate(edit["executed"]) if e],
    }


def experiment_savings(seed0=CANONICAL_SEED):
    """Claim 4: token/compute savings at matched quality -- a
    pipeline edit and a code-repair edit, each measured as the
    edit run's executed-node cost over a full rerun's."""
    return {
        "pipeline": _edit_savings(PIPELINE_DAG, PIPELINE_CHANGED, seed0),
        "repair": _edit_savings(REPAIR_DAG, REPAIR_CHANGED, seed0 + 100),
    }


def experiment_nonmodel(seed0=CANONICAL_SEED):
    """The numbered cache numbers model calls only: a random
    non-model call upstream changes every downstream request, so
    the second run re-executes at full cost. Copula also caches the
    non-model node, so the second run costs nothing."""
    dag = NONMODEL_DAG
    out = {}
    for policy in ("numbered", "shared"):
        store = Store(seed0)
        # Run seeds offset by 1000003 from the store seed (seeding
        # rule, see the module docstring).
        r1 = run_dag(dag, policy, store, seed0 + 1000003)
        r2 = run_dag(dag, policy, store, seed0 + 1000004)
        out[policy] = {
            "run1_tokens": r1["cost_tokens"],
            "run2_tokens": r2["cost_tokens"],
            "run2_cost_ratio": r2["cost_tokens"] / r1["cost_tokens"],
            "a_identical": r1["values"][0] == r2["values"][0],
            "b_identical": r1["values"][1] == r2["values"][1],
        }
    return out


def run_all_experiments():
    """All five experiments; returns the metrics dict the CPU test
    asserts on and writes to results.json."""
    return {
        "distribution": experiment_distribution(),
        "ab": experiment_ab(),
        "replicates": experiment_replicates(),
        "savings": experiment_savings(),
        "nonmodel": experiment_nonmodel(),
    }
