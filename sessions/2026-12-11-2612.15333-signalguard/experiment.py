#!/usr/bin/env python3
"""SignalGuard (arXiv:2612.15333) bounded live test, deterministic CPU.

Paper: unassisted LLM data agents reported spurious subgroups in 18/28 null
sessions vs 0/28 for SignalGuard (a ledger counting every hypothesis the
database evaluates, certifying against correlation-adjusted search breadth);
planted-signal recovery 55.6% SignalGuard vs 13.9% statistician prompt;
BH-without-ledger was about as safe and recovered more (69.4%).

Bounded implementation: no LLM in the loop -- the *mechanism* is tested.
Synthetic credit warehouse n=1500, 8 binary attributes (p=0.4), outcome
base rate 0.20. The agent exhaustively tests all 92 subgroups (singles,
pairs, triples) for elevated outcome rate (one-sided two-proportion z).
Null warehouses: outcome independent. Planted: subgroup (attr0 & attr1)
elevated by +0.10. 400 sessions each, fixed seeds.

Arms (same p-values; only certification differs):
- naive: report any p < 0.05 (multiplicity amnesia).
- bonferroni_ledger: p < 0.05 / m, m = ledger count (92).
- signalguard: p < 0.05 / m_eff, m_eff = Li-Ji effective tests from the
  subgroup-indicator correlation eigenvalues (correlation-adjusted breadth;
  our estimator choice -- abstract does not name theirs).
- bh_no_ledger: Benjamini-Hochberg q=0.05 over all p-values (generous to
  BH: in the paper the no-ledger arm may not retain every test).
- perm_maxt: permutation max-z threshold (199 label shuffles/session),
  the exact correlation-adjusted certification, as an upper-bound check.

Pre-registered criteria:
- SUPPORTED: naive null-session spurious rate >= 0.40 AND signalguard null
  rate <= 0.15 AND signalguard planted recovery >= bonferroni + 5pp.
- NEGATIVE: signalguard null rate > 0.25 or recovery <= bonferroni.
- INCONCLUSIVE: naive null rate < 0.40 (search too narrow to discriminate)
  or intermediate outcomes.
"""
import itertools, json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.agent.signalguard import (HypothesisLedger, bh_reject,
                                         certify, fisher_exact_greater)

SUBS = [c for r in (1, 2, 3) for c in itertools.combinations(range(8), r)]
PLANTED = SUBS.index((0, 1))
N, EFFECT, SESSIONS, PERMS = 1500, 0.10, 400, 199
ARMS = ["naive", "bonferroni_ledger", "signalguard", "bh_no_ledger",
        "perm_maxt"]


def session(rng, planted):
    A = rng.random((N, 8)) < 0.4
    X = np.stack([A[:, list(c)].all(1) for c in SUBS], 1).astype(float)
    p = 0.20 + (EFFECT * (A[:, 0] & A[:, 1]) if planted else 0.0)
    y = (rng.random(N) < p).astype(float)
    cnt = X.sum(0)
    s = X.T @ y
    pp = y.mean()
    se = np.sqrt(pp * (1 - pp) * (1 / cnt + 1 / (N - cnt)))
    z = (s / cnt - (y.sum() - s) / (N - cnt)) / se
    pv = 0.5 * np.array([math.erfc(v / math.sqrt(2)) for v in z])
    # correlation eigenvalues of subgroup indicators (for Li-Ji m_eff)
    Xc = (X - X.mean(0)) / X.std(0)
    ev = np.maximum(np.linalg.eigvalsh((Xc.T @ Xc) / N), 0)
    # permutation max-z threshold
    Yp = np.stack([rng.permutation(y) for _ in range(PERMS)], 1)
    sp = X.T @ Yp
    zp = (sp / cnt[:, None] - (y.sum() - sp) / (N - cnt)[:, None]) / se[:, None]
    z_thr = float(np.quantile(zp.max(0), 0.95))
    return pv, z, ev, z_thr


def main():
    results = {}
    for planted in (False, True):
        any_rep = {a: 0 for a in ARMS}
        recovered = {a: 0 for a in ARMS}
        m_effs, z_thrs, n_rep = [], [], {a: [] for a in ARMS}
        for s in range(SESSIONS):
            rng = np.random.default_rng(20000 + s + (100000 if planted else 0))
            pv, z, ev, z_thr = session(rng, planted)
            ledger = HypothesisLedger()
            for c, p in zip(SUBS, pv):
                ledger.record(str(c), float(p))
            sg = certify(ledger, eigenvalues=ev.tolist())
            m_effs.append(sg["m_eff"]); z_thrs.append(z_thr)
            m = ledger.count
            masks = {
                "naive": pv < 0.05,
                "bonferroni_ledger": pv < 0.05 / m,
                "signalguard": pv < sg["threshold"],
                "bh_no_ledger": np.array(bh_reject(pv.tolist(), 0.05)),
                "perm_maxt": z > z_thr,
            }
            for a in ARMS:
                any_rep[a] += bool(masks[a].any())
                recovered[a] += bool(masks[a][PLANTED])
                n_rep[a].append(int(masks[a].sum()))
        key = "planted" if planted else "null"
        results[key] = {
            a: dict(any_report_rate=round(any_rep[a] / SESSIONS, 4),
                    planted_recovery=round(recovered[a] / SESSIONS, 4),
                    mean_reports=round(float(np.mean(n_rep[a])), 3))
            for a in ARMS}
        results[key]["m"] = len(SUBS)
        results[key]["m_eff_mean"] = round(float(np.mean(m_effs)), 2)
        results[key]["perm_z_thr_mean"] = round(float(np.mean(z_thrs)), 3)
        print(key, json.dumps(results[key], indent=1))
    # Fisher: naive vs signalguard null spurious sessions
    a = round(results["null"]["naive"]["any_report_rate"] * SESSIONS)
    b = round(results["null"]["signalguard"]["any_report_rate"] * SESSIONS)
    results["fisher_naive_vs_sg_null_p"] = fisher_exact_greater(
        a, SESSIONS - a, b, SESSIONS - b)
    naive_null = results["null"]["naive"]["any_report_rate"]
    sg_null = results["null"]["signalguard"]["any_report_rate"]
    sg_rec = results["planted"]["signalguard"]["planted_recovery"]
    bonf_rec = results["planted"]["bonferroni_ledger"]["planted_recovery"]
    if naive_null >= 0.40 and sg_null <= 0.15 and sg_rec >= bonf_rec + 0.05:
        verdict = "SUPPORTED"
    elif sg_null > 0.25 or sg_rec <= bonf_rec:
        verdict = "NEGATIVE"
    else:
        verdict = "INCONCLUSIVE"
    results["verdict"] = verdict
    print("Fisher naive-vs-SG null p =", results["fisher_naive_vs_sg_null_p"])
    print("VERDICT", verdict)
    out = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    assert verdict == "SUPPORTED", verdict


if __name__ == "__main__":
    main()
