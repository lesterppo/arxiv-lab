"""Deterministic sweep for arXiv 2612.48887 undo-repair (Lane A).

Fixed-seed LCG (mirrored exactly by the Rust port for parity):
state = state*6364136223846793005 + 1442695040888963407 (mod 2^64),
output = state >> 33, below(n) = output % n.
Writes results.json (elapsed-free, sorted keys).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from undo_repair import (  # noqa: E402
    KINDS, SCALES, apply_op, candidates_for, choose_example,
    filter_by_example, score_outcome, truth_replay,
    undo_final_unanimity, undo_intermediate_unanimity,
    undo_unique_operation,
)

SEED = 20261231
N_HISTORIES = 20000
PARITY_CASES = 2000
MASK64 = (1 << 64) - 1


class Lcg:
    def __init__(self, seed):
        self.state = seed & MASK64

    def below(self, n):
        self.state = (self.state * 6364136223846793005
                      + 1442695040888963407) & MASK64
        return (self.state >> 33) % n


def gen_history(rng):
    initial = tuple(None if rng.below(10) == 0 else rng.below(31)
                    for _ in range(4))
    total = 4 + rng.below(3)
    withdraw = rng.below(total - 2)
    states = [initial]
    true_ops = []
    for _ in range(total):
        op = out = None
        for _attempt in range(20):
            kind = KINDS[rng.below(7)]
            target = rng.below(4)
            src = rng.below(4)
            if src == target:
                src = (src + 1) % 4
            cur = states[-1][target]
            if kind == "assign":
                param = None if rng.below(8) == 0 else rng.below(41)
            elif kind == "add":
                d = rng.below(21) - 10
                param = 3 if d == 0 else d
            elif kind == "floor":
                param = cur + 1 + rng.below(15) if cur is not None else 0
            elif kind == "ceil":
                param = cur - 1 - rng.below(15) if cur is not None else 0
            elif kind == "copy":
                param = 0
            elif kind == "scaled_copy":
                param = SCALES[rng.below(4)]
            else:  # add_src
                param = rng.below(21) - 10
            cand = (kind, target, param,
                    src if kind in ("copy", "scaled_copy", "add_src") else -1)
            out = apply_op(cand, states[-1])
            if out is not None:
                op = cand
                break
        if op is None:
            op = ("assign", 0, 7, -1)
            out = apply_op(op, states[-1])
        true_ops.append(op)
        states.append(out)
    return states, true_ops, withdraw


def journal(rng, states, true_ops, withdraw):
    """Candidate sets for later edits, with and without sign-off examples."""
    with_ex, without_ex = [], []
    covered = total_later = 0
    for t in range(withdraw + 1, len(true_ops)):
        cands = candidates_for(states[t], states[t + 1], true_ops[t][1])
        without_ex.append(list(cands))
        if rng.below(10) < 7:  # ask a sign-off question
            if rng.below(10) >= 2:  # definite reply (else unspecified)
                z, _score = choose_example(cands, states[t])
                if z is not None:
                    reply = apply_op(true_ops[t], z)
                    cands = filter_by_example(cands, z, reply)
        with_ex.append(cands)
        total_later += 1
        if true_ops[t] in cands:
            covered += 1
    return with_ex, without_ex, covered, total_later


def enc(state):
    if state is None:
        return "U"
    return ",".join("N" if c is None else str(c) for c in state)


def fnv1a64(data):
    h = 0xCBF29CE484222325
    for byte in data:
        h ^= byte
        h = (h * 0x100000001B3) & MASK64
    return h


def adversarial():
    """Deterministic constructions; returns counts dict."""
    out = {}
    # Divergent add-vs-assign (capacity shape), shifted variants.
    defer = 0
    for shift in range(50):
        before = (120 + shift, 5, 9, 2)
        after = (130 + shift, 5, 9, 2)
        cands = [candidates_for(before, after, 0)]
        start = (100 + shift, 5, 9, 2)
        if undo_final_unanimity(start, cands) is None:
            defer += 1
    out["divergent_add_vs_assign"] = {"cases": 50, "deferred": defer}
    # Undefined branch: copy from a cell the withdrawal clears.
    defer = 0
    for v in range(1, 51):
        before = (v, 1, 2, 3)
        after = (v, 1, v, 3)
        cands = [candidates_for(before, after, 2)]
        if undo_final_unanimity((None, 1, 2, 3), cands) is None:
            defer += 1
    out["undefined_branch"] = {"cases": 50, "deferred": defer}
    # Conflicting example: reply no candidate can produce.
    defer = empty = 0
    for shift in range(50):
        before = (10 + shift, 5, 9, 2)
        after = (20 + shift, 5, 9, 2)
        cands = candidates_for(before, after, 0)
        cands = filter_by_example(cands, (0, 0, 0, 0), (999, 0, 0, 0))
        if not cands:
            empty += 1
        if undo_final_unanimity(before, [cands]) is None:
            defer += 1
    out["conflicting_example"] = {"cases": 50, "deferred": defer,
                                  "empty_candidate_set": empty}
    # Ambiguous chain, no erasure: two ambiguous edits on same cell.
    defer = 0
    for shift in range(50):
        c1 = candidates_for((120 + shift, 5, 9, 2), (130 + shift, 5, 9, 2), 0)
        c2 = candidates_for((130 + shift, 5, 9, 2), (140 + shift, 5, 9, 2), 0)
        if undo_final_unanimity((100 + shift, 5, 9, 2), [c1, c2]) is None:
            defer += 1
    out["ambiguous_chain_no_erasure"] = {"cases": 50, "deferred": defer}
    # Erasure: ambiguous edit, then example-pinned assignment overwrites.
    final_ok = inter_defer = 0
    for shift in range(50):
        c1 = candidates_for((120 + shift, 5, 9, 2), (130 + shift, 5, 9, 2), 0)
        c2 = candidates_for((130 + shift, 5, 9, 2), (50, 5, 9, 2), 0)
        c2 = filter_by_example(c2, (0, 100, 100, 100), (50, 100, 100, 100))
        start = (100 + shift, 5, 9, 2)
        if undo_final_unanimity(start, [c1, c2]) == (50, 5, 9, 2):
            final_ok += 1
        if undo_intermediate_unanimity(start, [c1, c2]) is None:
            inter_defer += 1
    out["erasure_by_overwrite"] = {"cases": 50, "final_exact": final_ok,
                                   "intermediate_deferred": inter_defer}
    # Invisible-parameter unchanged edit: true ceil(25) on 23 -> 23.
    # Candidate set holds ceil(23), not ceil(25): coverage miss by
    # construction; policy must defer on replay from 30, not commit.
    defer = miss = 0
    for base in range(50):
        before = (23 + base, 5, 9, 2)
        after = before
        cands = candidates_for(before, after, 0)
        if ("ceil", 0, 25 + base, -1) not in cands:
            miss += 1
        if undo_final_unanimity((30 + base, 5, 9, 2), [cands]) is None:
            defer += 1
    out["invisible_ceil_unchanged"] = {"cases": 50, "deferred": defer,
                                       "coverage_miss": miss}
    # Later edit depending on undone cell, but pinned by example:
    # copy cell0->cell2; withdrawal changes cell0 9->4, repair uses 4.
    exact = 0
    for v in range(50):
        before = (9 + v, 1, 2, 3)
        after = (9 + v, 1, 9 + v, 3)
        cands = candidates_for(before, after, 2)
        cands = filter_by_example(cands, (77, 1, 2, 3), (77, 1, 77, 3))
        got = undo_final_unanimity((4 + v, 1, 2, 3), [cands])
        if got == (4 + v, 1, 4 + v, 3):
            exact += 1
    out["depends_on_undone_cell_pinned"] = {"cases": 50, "exact": exact}
    return out


def main():
    rng = Lcg(SEED)
    arms = {name: {"exact": 0, "wrong": 0, "defer": 0} for name in
            ("final", "intermediate", "unique", "final_no_example",
             "final_omit_copy_floor")}
    covered = total_later = 0
    cand_with = cand_without = cand_n = 0
    erasure_gains = 0
    truth_undefined = 0
    parity_parts = []
    for i in range(N_HISTORIES):
        states, true_ops, withdraw = gen_history(rng)
        with_ex, without_ex, cov, tot = journal(rng, states, true_ops, withdraw)
        covered += cov
        total_later += tot
        cand_with += sum(len(c) for c in with_ex)
        cand_without += sum(len(c) for c in without_ex)
        cand_n += len(with_ex)
        start = states[withdraw]
        truth = truth_replay(start, true_ops[withdraw + 1:])
        if truth is None:
            truth_undefined += 1
        omit = [[c for c in cs if c[0] not in ("copy", "floor")]
                for cs in with_ex]
        results = {
            "final": undo_final_unanimity(start, with_ex),
            "intermediate": undo_intermediate_unanimity(start, with_ex),
            "unique": undo_unique_operation(start, with_ex),
            "final_no_example": undo_final_unanimity(start, without_ex),
            "final_omit_copy_floor": undo_final_unanimity(start, omit),
        }
        for name, returned in results.items():
            arms[name][score_outcome(returned, truth)] += 1
        if (score_outcome(results["final"], truth) == "exact"
                and results["intermediate"] is None):
            erasure_gains += 1
        if i < PARITY_CASES:
            parity_parts.append("|".join(
                [enc(results["final"]), enc(results["intermediate"]),
                 enc(results["unique"]), enc(truth)]) + ";")
    digest = fnv1a64("".join(parity_parts).encode())
    adv = adversarial()
    n = N_HISTORIES
    criteria = {
        "C1_soundness_coverage": bool(
            covered * 100 >= 99 * total_later and arms["final"]["wrong"] == 0),
        "C2_gain_over_unique": bool(
            arms["final"]["exact"] >= 2 * arms["unique"]["exact"]
            and (arms["final"]["exact"] - arms["unique"]["exact"]) * 100
            >= 15 * n),
        "C3_ordering_erasure": bool(
            arms["final"]["exact"] >= arms["intermediate"]["exact"]
            >= arms["unique"]["exact"] and erasure_gains >= 1),
        "C4_signoff_value": bool(
            (arms["final"]["exact"] - arms["final_no_example"]["exact"]) * 100
            >= 5 * n and cand_with < cand_without),
        "C5_deferral_discipline": bool(
            adv["divergent_add_vs_assign"]["deferred"] == 50
            and adv["undefined_branch"]["deferred"] == 50
            and adv["conflicting_example"]["deferred"] == 50
            and adv["ambiguous_chain_no_erasure"]["deferred"] == 50),
        "C6_false_agreement_ablation": bool(
            arms["final_omit_copy_floor"]["wrong"] > 0
            and arms["final"]["wrong"] == 0
            and adv["invisible_ceil_unchanged"]["deferred"] == 50),
    }
    results = {
        "paper": "2612.48887",
        "lane": "A",
        "seed": SEED,
        "n_histories": n,
        "truth_undefined": truth_undefined,
        "coverage": {"covered": covered, "total_later_edits": total_later},
        "mean_candidates_with_example": round(cand_with / cand_n, 6),
        "mean_candidates_without_example": round(cand_without / cand_n, 6),
        "arms": arms,
        "erasure_gains_final_over_intermediate": erasure_gains,
        "adversarial": adv,
        "parity_cases": PARITY_CASES,
        "parity_fnv1a64": "%016x" % digest,
        "criteria": criteria,
        "criteria_passed": sum(criteria.values()),
        "criteria_total": len(criteria),
    }
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
