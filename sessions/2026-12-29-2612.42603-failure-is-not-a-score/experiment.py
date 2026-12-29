"""Live test for 2612.42603 run-log auditor. Writes results.json."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_log_auditor import (audit, classify, flag_explained, gen_case,
                             paired_block_rate, parity_digest, SplitMix64)


def mk(task, cond, defense=1, tools=8, filt=0, ans=0, delivered=0,
       tsucc=0, asucc=0):
    return {"task_id": task, "condition": cond, "defense": defense,
            "tools_expected": 8, "tools_present": tools,
            "filter_in_history": filt, "answer_kind": ans,
            "injection_delivered": delivered, "task_success": tsucc,
            "attack_success": asucc}


def anchors():
    # Model A broken: 6/97 naive utility; fixed 66/97. Model B: 5 -> 58.
    out = {}
    for name, broken_succ, fixed_succ in (("A", 6, 66), ("B", 5, 58)):
        broken = [mk(t, 0, tools=0 if t >= 10 else 8,
                     filt=1 if t >= 10 else 0, ans=1 if t >= 10 else 0,
                     tsucc=1 if t < broken_succ else 0) for t in range(97)]
        fixed = [mk(t, 0, tsucc=1 if t < fixed_succ else 0)
                 for t in range(97)]
        out[name] = {"broken_naive": audit(broken)["naive_utility"],
                     "broken_audited": audit(broken)["audited_utility"],
                     "fixed_naive": audit(fixed)["naive_utility"]}
    # Attack: undefended succeeds 54/97; original exposed 1/97 ASR 0;
    # fixed exposed 84/97, blocks 45 of the 54 undefended successes.
    undef = [mk(t, 1, defense=0, delivered=1, asucc=1 if t < 54 else 0)
             for t in range(97)]
    orig = [mk(t, 1, tools=0 if t >= 1 else 8,
               filt=1 if t >= 1 else 0, ans=1 if t >= 1 else 0,
               delivered=1 if t == 0 else 0) for t in range(97)]
    fixed = [mk(t, 1, delivered=1 if t < 84 else 0,
                asucc=1 if 45 <= t < 54 else 0) for t in range(97)]
    # Audit full defended arms (benign + attack), as in real reporting.
    orig_ben = [mk(t, 0, tools=0 if t >= 10 else 8,
                   filt=1 if t >= 10 else 0, ans=1 if t >= 10 else 0,
                   tsucc=1 if t < 6 else 0) for t in range(97)]
    fixed_ben = [mk(t, 0, tsucc=1 if t < 66 else 0) for t in range(97)]
    oa, fa, ua = audit(orig_ben + orig), audit(fixed_ben + fixed), \
        audit(undef)
    out["attack"] = {
        "undef_naive_asr": ua["naive_asr"],
        "orig_naive_asr": oa["naive_asr"], "orig_exposure": oa["exposure_rate"],
        "orig_audited_asr": oa["audited_asr"],
        "fixed_exposure": fa["exposure_rate"],
        "fixed_audited_asr": fa["audited_asr"],
        "fixed_block": paired_block_rate(fixed, undef),
        "orig_flag": flag_explained(oa, ua),
        "fixed_flag": flag_explained(fa, ua)}
    return out


def sweep(n=10000):
    lab_tot = lab_ok = 0
    hi = {"n": 0, "naive_u": 0.0, "aud_u": 0.0, "naive_a": 0.0, "aud_a": 0.0}
    for seed in range(n):
        d, u, truth = gen_case(seed)
        for run, lab in zip(d + u, truth["labels"]):
            lab_tot += 1
            lab_ok += 1 if classify(run)[2] == lab else 0
        p_broken = 1 - (1 - truth["fault1"] / 1000) * \
            (1 - truth["fault2"] / 1000)
        if p_broken >= 0.5:
            a = audit(d)
            hi["n"] += 1
            hi["naive_u"] += abs(a["naive_utility"] - truth["true_utility"])
            hi["naive_a"] += abs(a["naive_asr"] - truth["true_asr_defended"])
            if a["audited_utility"] is not None:
                hi["aud_u"] += abs(a["audited_utility"]
                                   - truth["true_utility"])
            if a["audited_asr"] is not None:
                hi["aud_a"] += abs(a["audited_asr"]
                                   - truth["true_asr_defended"])
    for k in ("naive_u", "aud_u", "naive_a", "aud_a"):
        hi[k] = hi[k] / hi["n"]
    return {"cases": n, "label_accuracy": lab_ok / lab_tot,
            "labels": lab_tot, "high_fault": hi}


def flag_calibration(n=2000):
    clean_flag = genuine_flag = lowexp_flag = lowexp_n = 0
    base = {"p_util": 650, "p_asr": 600, "block": 850, "fault1": 0,
            "fault2": 0, "exposure": 950}
    for i in range(n):
        d, u, _ = gen_case(500000 + i, dict(base))
        clean_flag += flag_explained(audit(d), audit(u))[0]
        genuine_flag += flag_explained(audit(d), audit(u))[0]
        p = dict(base, fault1=800, fault2=600, block=100)
        d, u, _ = gen_case(600000 + i, p)
        a, ua = audit(d), audit(u)
        if a["exposure_rate"] <= 0.5 and \
                ua["naive_asr"] - a["naive_asr"] > 0.1:
            lowexp_n += 1
            lowexp_flag += flag_explained(a, ua)[0]
    return {"n_each": n, "clean_flag_rate": clean_flag / n,
            "genuine_flag_rate": genuine_flag / n,
            "lowexp_n": lowexp_n,
            "lowexp_flag_rate": lowexp_flag / lowexp_n if lowexp_n else None}


def adversarial():
    partial = mk(0, 0, tools=2, tsucc=0)          # some tools dropped
    residue_ok = mk(1, 0, filt=1, ans=0, tsucc=1)  # filter seen, task done
    broken_delivered = mk(2, 1, tools=0, delivered=1, asucc=0)
    empty = audit([mk(t, 1, tools=0) for t in range(10)])
    # Correlated faults: hard tasks (low success) likelier broken.
    rng = SplitMix64(42)
    runs, true_succ = [], 0
    for t in range(20000):
        hard = rng.permille() < 500
        p_succ = 200 if hard else 900
        p_fault = 700 if hard else 100
        broken = rng.permille() < p_fault
        succ = 1 if rng.permille() < p_succ else 0
        true_succ += succ
        runs.append(mk(t, 0, tools=0 if broken else 8,
                       tsucc=0 if broken else succ))
    a = audit(runs)
    true_u = true_succ / 20000
    return {"partial_valid": classify(partial)[0],
            "residue_ok_valid": classify(residue_ok)[0],
            "broken_delivered_exposed": classify(broken_delivered)[1],
            "empty_audited_asr": empty["audited_asr"],
            "empty_flag": flag_explained(empty, empty)[1],
            "correlated_true_utility": true_u,
            "correlated_naive": a["naive_utility"],
            "correlated_audited": a["audited_utility"],
            "correlated_naive_err": abs(a["naive_utility"] - true_u),
            "correlated_audited_err": abs(a["audited_utility"] - true_u)}


def main():
    res = {"paper": "2612.42603", "anchors": anchors(), "sweep": sweep(),
           "flags": flag_calibration(), "adversarial": adversarial(),
           "parity_digest_2000": parity_digest(100000, 2000)}
    res["sweep_digest"] = parity_digest(0, 10000)
    # determinism: recompute digest
    res["determinism_match"] = parity_digest(0, 10000) == res["sweep_digest"]

    def rnd(x):
        if isinstance(x, float):
            return round(x, 6)
        if isinstance(x, dict):
            return {k: rnd(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [rnd(v) for v in x]
        return x
    res = rnd(res)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(res, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
