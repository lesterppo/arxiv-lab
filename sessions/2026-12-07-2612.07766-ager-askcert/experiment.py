#!/usr/bin/env python3
"""AGER / AskCert (arXiv:2612.07766) -- exactness + simulated noisy reader.

PRE-REGISTERED VERDICT CRITERIA (written before running):
  SUPPORTED requires ALL of:
    (E1) exactness vs brute-force enumeration oracle: 0 mismatches on
         Dec, Rel, certificate sufficiency and subset-minimality, and
         final pipeline state (decided + valid certificate), over
         >= 4000 random formulas (8-14 atoms) with random partial K;
    (E2) provenance/asymmetry checks all pass (unquoted extraction
         rejected, unquoted revision rejected, unquoted resolution
         committed as assumed, targeted default 0 only on unresolved
         Rel atoms, quoted revision flips the decision);
    (S1) simulated noisy-reader study, PRIMARY equal-error reader
         (reinspection per-atom drop/flip rates identical to extraction,
         so any gain comes from targeting + independence, not a smarter
         reader): AGER accuracy >= exhaustive All-Fact accuracy - 1pp;
    (S2) AGER accuracy >= no-reinspection accuracy + 2pp;
    (S3) AGER revisits >= 15% fewer atoms than exhaustive;
    (S4) AGER accuracy > random-subset control (matched revisited count).
  VERIFIED is not claimable here: the paper's empirical claim is about
  LLM readers on legal-style tasks; this study uses a synthetic reader,
  so SUPPORTED is the ceiling.  If exactness fails -> NEGATIVE (the
  mechanism as implemented does not reproduce the definitions).  If
  exactness holds but any of S1-S4 fails -> NEGATIVE for the empirical
  targeting claim under this reader model, unless the design cannot
  discriminate (then INCONCLUSIVE, with the reason stated).

Simulation design (paired): DNF rule cards over 12 atoms (2-4 terms of
3-4 literals, 70% positive), ground truth w* uniform, source text with
one verbatim sentence per atom.  A reader outcome per atom is pre-drawn
once per case and shared across arms (extraction outcomes and
reinspection outcomes are independent draws): drop p=0.30 (no return),
else flip p=0.12, quotation verbatim-in-source p=0.90 else a paraphrase
that fails Ground/Revise quote checks (a flipped value quoting the true
sentence still passes: the check is quotation presence, not entailment
-- that is exactly the paper's grounding rule).  Arms:
  none       Ground -> AskCert -> targeted default on Rel if UNKNOWN
  ager       Algorithm 1 (verify dom(S) / resolve Rel)
  exhaustive reinspect all 12 atoms (Revise rule for assigned atoms,
             Commit rule for unassigned), then default Rel if UNKNOWN
  random     reinspect a random subset matched in size to AGER's
             revisited count for that case, same rules as exhaustive
Primary: 3 seeds x 4000 cases.  Secondary focused-reader variant
(reinspection flip p=0.06, extraction unchanged; justified only as a
sensitivity check for the paper's setting where a focused re-read is
plausibly more careful): 1 seed x 4000, arms none/ager/exhaustive.

Also writes rust/parity_cases.txt (600 random pipeline cases with
expected Dec/certificate/K/provenance/revisited) for the Rust port.
"""
import itertools
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from arxiv_lab.agent.askcert import (  # noqa: E402
    FALSE, TRUE, UNKNOWN, And, Const, Iff, Implies, Not, Or, RuleCard,
    Var, Xor, commit, evaluate, ground, revise, run_ager,
)

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------ formula gen

def rand_tree(rng, atoms, depth):
    if depth == 0 or rng.random() < 0.25:
        f = Var(rng.choice(atoms))
        return Not(f) if rng.random() < 0.3 else f
    op = rng.choice(["and", "or", "xor", "implies", "iff", "not"])
    if op == "not":
        return Not(rand_tree(rng, atoms, depth - 1))
    if op in ("and", "or"):
        fs = [rand_tree(rng, atoms, depth - 1)
              for _ in range(rng.choice([2, 2, 3]))]
        return And(*fs) if op == "and" else Or(*fs)
    a, b = rand_tree(rng, atoms, depth - 1), rand_tree(rng, atoms, depth - 1)
    return {"xor": Xor, "implies": Implies, "iff": Iff}[op](a, b)


def lit(rng, a, p_pos=0.7):
    return Var(a) if rng.random() < p_pos else Not(Var(a))


def rand_formula(rng, kind, atoms):
    if kind == "tree":
        return rand_tree(rng, atoms, rng.choice([3, 4]))
    if kind == "dnf":      # legal-style: any sufficient ground
        return Or(*[And(*[lit(rng, a) for a in
                          rng.sample(atoms, rng.choice([3, 3, 4]))])
                    for _ in range(rng.choice([2, 3, 3, 4]))])
    if kind == "cnf":      # legal-style: all requirements, alternatives
        return And(*[Or(*[lit(rng, a) for a in
                          rng.sample(atoms, rng.choice([2, 3]))])
                     for _ in range(rng.choice([3, 4, 5]))])
    if kind == "nested":   # eligibility: (A or B) and (C or D) and not E ...
        groups = [Or(*[lit(rng, a) for a in rng.sample(atoms, 2)])
                  for _ in range(3)]
        groups.append(Not(Var(rng.choice(atoms))))
        groups.append(Var(rng.choice(atoms)))
        return And(*groups)
    if kind == "threshold":  # at-least-k of a subset, as DNF
        m = min(rng.choice([7, 8, 9]), len(atoms))
        subset = rng.sample(atoms, m)
        k = rng.choice([m // 2, m // 2 + 1])
        return Or(*[And(*[Var(a) for a in combo])
                    for combo in itertools.combinations(subset, k)])
    raise ValueError(kind)


# ------------------------------------------------- brute-force oracle
# Truth tables as Python big ints: bit x = f(assignment x), atom i = bit i.

def var_pattern(i, n):
    block = 1 << i
    unit = ((1 << block) - 1) << block
    period = block << 1
    total = 1 << n
    while period < total:
        unit |= unit << period
        period <<= 1
    return unit


def truth_table(formula, index, patterns, full):
    op = formula[0]
    if op == "var":
        return patterns[index[formula[1]]]
    if op == "const":
        return full if formula[1] else 0
    if op == "not":
        return full ^ truth_table(formula[1], index, patterns, full)
    if op == "and":
        t = full
        for f in formula[1]:
            t &= truth_table(f, index, patterns, full)
        return t
    if op == "or":
        t = 0
        for f in formula[1]:
            t |= truth_table(f, index, patterns, full)
        return t
    a = truth_table(formula[1], index, patterns, full)
    b = truth_table(formula[2], index, patterns, full)
    if op == "xor":
        return a ^ b
    if op == "implies":
        return (full ^ a) | b
    if op == "iff":
        return full ^ (a ^ b)
    raise ValueError(op)


class Oracle:
    def __init__(self, formula, atoms):
        self.atoms = atoms
        self.index = {a: i for i, a in enumerate(atoms)}
        n = len(atoms)
        self.full = (1 << (1 << n)) - 1
        self.patterns = [var_pattern(i, n) for i in range(n)]
        self.table = truth_table(formula, self.index, self.patterns, self.full)

    def _mask(self, K):
        m = self.full
        for a, v in K.items():
            p = self.patterns[self.index[a]]
            m &= p if v else (self.full ^ p)
        return m

    def dec(self, K):
        m = self._mask(K)
        vals = self.table & m
        if vals == m:
            return TRUE
        if vals == 0:
            return FALSE
        return UNKNOWN

    def relevant(self, K):
        m = self._mask(K)
        out = []
        for a in self.atoms:
            if a in K:
                continue
            i = self.index[a]
            block = 1 << i
            pat = self.patterns[i]
            swapped = ((self.table & (self.full ^ pat)) << block) | \
                      ((self.table & pat) >> block)
            if (self.table ^ swapped) & m:
                out.append(a)
        return sorted(out)

    def cert_ok(self, S, decision):
        """Sufficient + subset-minimal, by enumeration."""
        if self.dec(S) != decision:
            return False
        return all(self.dec({x: v for x, v in S.items() if x != a}) != decision
                   for a in S)


# ------------------------------------------------------------- exactness

def exactness(n_cases=4200, seed=20261207):
    rng = random.Random(seed)
    kinds = (["tree"] * 14 + ["dnf"] * 10 + ["cnf"] * 8 +
             ["nested"] * 6 + ["threshold"] * 2)
    stats = {"cases": 0, "decided": 0, "unknown": 0, "dec_mismatch": 0,
             "rel_mismatch": 0, "cert_bad": 0, "pipeline_bad": 0,
             "pipeline_random_bad": 0, "by_kind": {}}
    for case in range(n_cases):
        kind = kinds[case % len(kinds)]
        n = rng.randint(8, 14)
        atoms = [f"a{i}" for i in range(n)]
        formula = rand_formula(rng, kind, atoms)
        card = RuleCard(formula, atoms)
        oracle = Oracle(formula, atoms)
        p_assign = rng.choice([0.3, 0.5, 0.7])
        K = {a: rng.random() < 0.5 for a in atoms if rng.random() < p_assign}
        stats["cases"] += 1
        stats["by_kind"][kind] = stats["by_kind"].get(kind, 0) + 1

        result = card.askcert(K)
        o_dec = oracle.dec(K)
        if result.decision != o_dec:
            stats["dec_mismatch"] += 1
        if o_dec == UNKNOWN:
            stats["unknown"] += 1
            if result.relevant != oracle.relevant(K):
                stats["rel_mismatch"] += 1
        else:
            stats["decided"] += 1
            if not oracle.cert_ok(result.certificate, o_dec):
                stats["cert_bad"] += 1
            if not set(result.certificate.items()) <= set(K.items()):
                stats["cert_bad"] += 1

        # pipeline, silent readers: verify returns nothing, resolve
        # returns nothing (targeted defaults must still decide, Prop. 2)
        src = " ".join(f"q_{a}" for a in atoms)
        ext = {a: (v, f"q_{a}") for a, v in K.items()}
        res = run_ager(card, src, lambda s: ext,
                       lambda q, s, Kk: {}, lambda q, s, Kk: {})
        if res.decision == UNKNOWN or \
                not oracle.cert_ok(res.certificate, res.decision):
            stats["pipeline_bad"] += 1

        # pipeline, noisy readers (subset): random quoted/unquoted returns
        if case % 4 == 0:
            def noisy(q, s, Kk, rng=rng):
                return {a: (rng.random() < 0.5,
                            f"q_{a}" if rng.random() < 0.7 else "paraphrase")
                        for a in q if rng.random() < 0.8}
            res = run_ager(card, src, lambda s: ext, noisy, noisy)
            if res.decision == UNKNOWN or \
                    not oracle.cert_ok(res.certificate, res.decision):
                stats["pipeline_random_bad"] += 1
    return stats


# ------------------------------------------------- provenance / asymmetry

def asymmetry_checks():
    checks = {}

    def check(name, cond):
        checks[name] = bool(cond)
        assert cond, name

    src = "The applicant is employed. The applicant has a licence."
    # unquoted extraction rejected -> stays unknown (not 0)
    K, pi, rej = ground(src, {"employed": (True, "The applicant is employed."),
                              "licence": (True, "holds a licence"),
                              "resident": (False, "")})
    check("ground_quoted_accepted", K == {"employed": True} and
          pi == {"employed": "quoted"})
    check("ground_unquoted_rejected_unknown",
          "licence" not in K and "resident" not in K and
          rej == ["licence", "resident"])

    # unquoted revision rejected; quoted revision accepted as "revised"
    K2, pi2, acc, rej2 = revise(K, pi, src,
                                {"employed": (False, "not employed anymore")})
    check("revise_unquoted_rejected",
          K2 == {"employed": True} and acc == [] and rej2 == ["employed"])
    K3, pi3, acc3, _ = revise(K, pi, src,
                               {"employed": (False,
                                             "The applicant has a licence.")})
    check("revise_quoted_accepted",
          K3 == {"employed": False} and pi3 == {"employed": "revised"}
          and acc3 == ["employed"])

    # quoted revision flips the decision through the full pipeline
    card = RuleCard(And(Var("employed"), Var("licence")))
    res = run_ager(
        card, src,
        lambda s: {"employed": (True, "The applicant is employed."),
                   "licence": (True, "The applicant has a licence.")},
        lambda q, s, Kk: {"employed": (False, "The applicant has a licence.")},
        lambda q, s, Kk: {})
    check("quoted_revision_flips_decision",
          res.decision == FALSE and res.certificate == {"employed": False}
          and res.provenance["employed"] == "revised")

    # unquoted resolution committed as assumed (not dropped)
    K4, pi4, defaulted = commit({}, {}, src,
                                {"employed": (True, "paraphrase")},
                                ["employed", "licence"])
    check("commit_unquoted_assumed",
          K4["employed"] is True and pi4["employed"] == "assumed")
    # targeted default 0 only on unresolved Rel atoms, not all unknowns
    check("commit_default_only_Q",
          K4 == {"employed": True, "licence": False}
          and pi4["licence"] == "assumed" and defaulted == ["licence"])
    K5, pi5, d5 = commit({"resident": True}, {"resident": "quoted"}, src,
                         {}, ["employed"])
    check("commit_no_default_outside_Q",
          K5 == {"resident": True, "employed": False} and d5 == ["employed"])

    # UNKNOWN is not FALSE: partial evidence that does not force f
    check("unknown_not_false",
          card.dec({"employed": True}) == UNKNOWN
          and card.relevant({"employed": True}) == ["licence"])
    # irrelevant atoms never in Rel, never survive in a certificate
    card2 = RuleCard(And(Var("employed"), Var("licence")),
                     atoms=["employed", "licence", "shoe_size"])
    r = card2.askcert({"employed": True, "licence": True, "shoe_size": True})
    check("irrelevant_atom_excluded",
          r.certificate == {"employed": True, "licence": True}
          and card2.relevant({}) == ["employed", "licence"])
    return checks


# ------------------------------------------------------- noisy-reader sim

DROP, FLIP, QUOTE_PASS, N_ATOMS = 0.30, 0.12, 0.90, 12


def reader_outcomes(rng, atoms, w, drop, flip):
    out = {}
    for a in atoms:
        if rng.random() < drop:
            continue
        v = w[a] if rng.random() >= flip else not w[a]
        q = (f"Fact {a} is {int(w[a])}." if rng.random() < QUOTE_PASS
             else f"Fact {a} is {int(v)} (paraphrase).")
        out[a] = (v, q)
    return out


def finish(card, K, pi, src):
    r = card.askcert(K)
    if r.decision == UNKNOWN:
        K, pi, _ = commit(K, pi, src, {}, r.relevant)
        r = card.askcert(K)
    return r.decision


def reinspect_arm(card, K0, pi0, src, query, re_out):
    K, pi = dict(K0), dict(pi0)
    assigned = [a for a in query if a in K]
    unassigned = [a for a in query if a not in K]
    K, pi, _, _ = revise(K, pi, src,
                         {a: re_out[a] for a in assigned if a in re_out})
    K, pi, _ = commit(K, pi, src,
                      {a: re_out[a] for a in unassigned if a in re_out},
                      unassigned)
    return finish(card, K, pi, src)


def simulate(seeds, cases_per_seed, re_flip=FLIP, arms=("none", "ager",
                                                        "exhaustive",
                                                        "random")):
    per_seed = []
    diffs = []          # per-case AGER - exhaustive correctness (paired)
    totals = {a: {"correct": 0, "revisited": 0} for a in arms}
    total_cases = 0
    for seed in seeds:
        rng = random.Random(seed)
        seed_tot = {a: {"correct": 0, "revisited": 0} for a in arms}
        for _ in range(cases_per_seed):
            atoms = [f"a{i}" for i in range(N_ATOMS)]
            formula = rand_formula(rng, "dnf", atoms)
            card = RuleCard(formula, atoms)
            w = {a: rng.random() < 0.5 for a in atoms}
            src = " ".join(f"Fact {a} is {int(w[a])}." for a in atoms)
            truth = evaluate(formula, w)
            ext = reader_outcomes(rng, atoms, w, DROP, FLIP)
            re_out = reader_outcomes(rng, atoms, w, DROP, re_flip)
            K0, pi0, _ = ground(src, ext)
            got = {}
            if "none" in arms:
                got["none"] = (finish(card, dict(K0), dict(pi0), src), 0)
            res = run_ager(card, src, lambda s: ext,
                           lambda q, s, Kk: {a: re_out[a] for a in q
                                              if a in re_out},
                           lambda q, s, Kk: {a: re_out[a] for a in q
                                              if a in re_out})
            if "ager" in arms:
                got["ager"] = (res.decision, len(res.revisited))
            if "exhaustive" in arms:
                got["exhaustive"] = (reinspect_arm(card, K0, pi0, src, atoms,
                                                   re_out), len(atoms))
            if "random" in arms:
                m = min(len(res.revisited), len(atoms))
                query = rng.sample(atoms, m)
                got["random"] = (reinspect_arm(card, K0, pi0, src, query,
                                               re_out), m)
            for arm, (decision, revisited) in got.items():
                ok = int((decision == TRUE) == truth)
                seed_tot[arm]["correct"] += ok
                seed_tot[arm]["revisited"] += revisited
                totals[arm]["correct"] += ok
                totals[arm]["revisited"] += revisited
                if arm == "ager":
                    ager_ok = ok
                if arm == "exhaustive":
                    exh_ok = ok
            if "ager" in arms and "exhaustive" in arms:
                diffs.append(ager_ok - exh_ok)
            total_cases += 1
        per_seed.append({a: {"accuracy": seed_tot[a]["correct"] / cases_per_seed,
                             "mean_revisited":
                                 seed_tot[a]["revisited"] / cases_per_seed}
                         for a in arms})
    summary = {}
    for arm in arms:
        acc = totals[arm]["correct"] / total_cases
        se = math.sqrt(acc * (1 - acc) / total_cases)
        summary[arm] = {"accuracy": acc, "ci95": [acc - 1.96 * se,
                                                  acc + 1.96 * se],
                        "mean_revisited":
                            totals[arm]["revisited"] / total_cases}
    if diffs:
        mean_d = sum(diffs) / len(diffs)
        var = sum((d - mean_d) ** 2 for d in diffs) / (len(diffs) - 1)
        se_d = math.sqrt(var / len(diffs))
        summary["ager_minus_exhaustive_pp"] = {
            "mean": 100 * mean_d,
            "ci95": [100 * (mean_d - 1.96 * se_d), 100 * (mean_d + 1.96 * se_d)]}
    summary["cases"] = total_cases
    summary["per_seed"] = per_seed
    return summary


# ------------------------------------------------------------ parity file

def encode_formula(f):
    op = f[0]
    if op == "var":
        return f"var({f[1]})"
    if op == "const":
        return f"const({int(f[1])})"
    if op == "not":
        return f"not({encode_formula(f[1])})"
    if op in ("and", "or"):
        return f"{op}({';'.join(encode_formula(x) for x in f[1])})"
    return f"{op}({encode_formula(f[1])};{encode_formula(f[2])})"


def encode_entries(entries):
    return ",".join(f"{a}={int(v)}:{int(q)}"
                    for a, (v, q) in sorted(entries.items()))


def gen_parity(n_cases=600, seed=20261208):
    """Random pipeline cases; quote flag 1 = quotation q_<atom> is in the
    source, 0 = quotation bad_<atom> is not."""
    rng = random.Random(seed)
    lines = []
    for case in range(n_cases):
        kind = ["tree", "dnf", "cnf", "nested"][case % 4]
        n = rng.randint(5, 10)
        atoms = [f"a{i}" for i in range(n)]
        formula = rand_formula(rng, kind, atoms)
        card = RuleCard(formula, atoms)

        def entries(p):
            return {a: (rng.random() < 0.5, rng.random() < 0.75)
                    for a in atoms if rng.random() < p}
        ext_e, ver_e, res_e = entries(0.7), entries(0.8), entries(0.8)
        src = " ".join(f"q_{a}" for e in (ext_e, ver_e, res_e)
                       for a, (v, q) in e.items() if q)

        def materialize(e):
            return {a: (v, f"q_{a}" if q else f"bad_{a}")
                    for a, (v, q) in e.items()}
        ext, ver, resd = materialize(ext_e), materialize(ver_e), \
            materialize(res_e)
        res = run_ager(card, src, lambda s: ext,
                       lambda q, s, Kk: {a: ver[a] for a in q if a in ver},
                       lambda q, s, Kk: {a: resd[a] for a in q if a in resd})
        expected = ";".join([
            res.decision,
            ",".join(f"{a}={int(v)}" for a, v in
                     sorted(res.certificate.items())),
            ",".join(f"{a}={int(v)}" for a, v in sorted(res.K.items())),
            ",".join(f"{a}={p}" for a, p in sorted(res.provenance.items())),
            ",".join(res.revisited),
        ])
        lines.append("\t".join([encode_formula(formula), ",".join(atoms),
                                encode_entries(ext_e), encode_entries(ver_e),
                                encode_entries(res_e), expected]))
    path = os.path.join(HERE, "rust", "parity_cases.txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return {"cases": n_cases, "path": "rust/parity_cases.txt"}


# ------------------------------------------------------------------- main

def main():
    exact = exactness()
    print("exactness:", json.dumps(exact))
    asym = asymmetry_checks()
    print("asymmetry:", json.dumps(asym))
    sim = simulate(seeds=[11, 22, 33], cases_per_seed=4000)
    print("sim primary (equal-error):", json.dumps(
        {k: v for k, v in sim.items() if k != "per_seed"}))
    print("sim per-seed accuracy:",
          [{a: round(s[a]["accuracy"], 4) for a in
            ("none", "ager", "exhaustive", "random")}
           for s in sim["per_seed"]])
    focused = simulate(seeds=[44], cases_per_seed=4000, re_flip=0.06,
                       arms=("none", "ager", "exhaustive"))
    print("sim focused-reader variant:", json.dumps(
        {k: v for k, v in focused.items() if k != "per_seed"}))
    parity = gen_parity()
    print("parity:", parity)

    exact_ok = (exact["dec_mismatch"] == 0 and exact["rel_mismatch"] == 0
                and exact["cert_bad"] == 0 and exact["pipeline_bad"] == 0
                and exact["pipeline_random_bad"] == 0 and all(asym.values()))
    fewer = 1 - sim["ager"]["mean_revisited"] / sim["exhaustive"]["mean_revisited"]
    criteria = {
        "E1_exactness_zero_mismatch": exact_ok,
        "S1_ager_ge_exhaustive_minus_1pp":
            sim["ager"]["accuracy"] >= sim["exhaustive"]["accuracy"] - 0.01,
        "S2_ager_ge_none_plus_2pp":
            sim["ager"]["accuracy"] >= sim["none"]["accuracy"] + 0.02,
        "S3_revisits_ge_15pct_fewer": fewer >= 0.15,
        "S4_ager_beats_random":
            sim["ager"]["accuracy"] > sim["random"]["accuracy"],
        "pct_fewer_revisited": 100 * fewer,
    }
    verdict = "SUPPORTED" if all(v for k, v in criteria.items()
                                 if k != "pct_fewer_revisited") else "NEGATIVE"
    print("criteria:", json.dumps(criteria))
    print("VERDICT:", verdict)

    results = {"article": "arXiv:2612.07766", "exactness": exact,
               "asymmetry": asym,
               "sim_primary_equal_error": sim,
               "sim_focused_reader": focused,
               "sim_params": {"drop": DROP, "flip": FLIP,
                              "quote_pass": QUOTE_PASS, "atoms": N_ATOMS,
                              "focused_reinspection_flip": 0.06},
               "parity": parity, "criteria": criteria, "verdict": verdict}
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    return verdict


if __name__ == "__main__":
    main()
