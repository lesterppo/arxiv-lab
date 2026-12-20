#!/usr/bin/env python3
"""Fit log-linear vs MARINER mixing models to colab_mariner.py output
and apply the preregistered verdict criteria (see driver docstring).
Usage: analysis.py mariner_results.json"""
import json, math, sys
from pathlib import Path

def solve(A, b):
    n = len(b); M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12: return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col:
                f = M[r][col] / M[col][col]
                for c in range(col, n + 1): M[r][c] -= f * M[col][c]
    return [M[i][n] / M[i][i] for i in range(n)]

def lstsq(X, y):
    n = len(X[0])
    A = [[sum(X[k][i] * X[k][j] for k in range(len(X))) for j in range(n)]
         for i in range(n)]
    b = [sum(X[k][i] * y[k] for k in range(len(X))) for i in range(n)]
    return solve(A, b)

def fit_predict(train, held, feats):
    beta = lstsq([feats(w) for w, _ in train], [l for _, l in train])
    if beta is None: return None, None
    pred = {w: sum(beta[i] * f for i, f in enumerate(feats(w))) for w, _ in held}
    rmse = math.sqrt(sum((pred[w] - l) ** 2 for w, l in held) / len(held))
    return beta, (pred, rmse)

def main():
    res = json.loads(Path(sys.argv[1]).read_text())
    arms = {v["w"]: v for k, v in res["arms"].items() if k != "base"}
    base = res["arms"]["base"]
    ws = sorted(arms)
    train_ws, held_ws = [0.0, 1/16, 1/4, 1.0], [1/8, 1/2, 3/4]
    train = [(w, arms[w]["objective"]) for w in train_ws]
    held = [(w, arms[w]["objective"]) for w in held_ws]
    # log-linear (monotonic in w)
    ll_beta, ll = fit_predict(train, held, lambda w: [1.0, math.log(w + 1/32)])
    # MARINER: c - A*(1-exp(-k r)) + H*max(0,log r)^2, r = 10w; grid k,
    # project A,H >= 0 by refitting without a term whose coef goes negative
    best = None
    for ki in range(-40, 41):
        k = math.exp(ki / 10)
        def feats(w, k=k):
            r = 10 * w
            return [1.0, -(1 - math.exp(-k * r)),
                    max(0.0, math.log(r)) ** 2 if r > 0 else 0.0]
        beta, out = fit_predict(train, held, feats)
        if beta is None: continue
        if beta[1] < 0 or beta[2] < 0:   # A or H negative: penalize via train fit
            continue
        train_rmse = math.sqrt(sum(
            (sum(beta[i] * f for i, f in enumerate(feats(w))) - l) ** 2
            for w, l in train) / len(train))
        if best is None or train_rmse < best[0]:
            best = (train_rmse, k, beta, out)
    mariner = best[3] if best else (None, float("inf"))
    ce_a = {w: arms[w]["ce_a"] for w in ws}
    harm = ce_a[1.0] - min(ce_a.values())
    best_l = min(arms[w]["objective"] for w in ws)
    drop = base["objective"] - best_l
    spread = max(arms[w]["objective"] for w in ws) - best_l
    cond_i = harm >= 0.05
    cond_ii = mariner[1] < ll[1]
    if drop < 0.20 or spread < 0.05:
        verdict = "INCONCLUSIVE"
    elif cond_i and cond_ii:
        verdict = "SUPPORTED"
    elif harm <= 0.01 and ll[1] <= mariner[1]:
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    out = dict(model=res["model"], base=base,
               arms={f"{w:.4f}": arms[w] for w in ws},
               loglinear=dict(beta=ll_beta, held_pred={f"{w:.4f}": round(p, 4)
                              for w, p in ll[0].items()}, held_rmse=round(ll[1], 4)),
               mariner=dict(k=round(best[1], 4) if best else None,
                            beta=best[2] if best else None,
                            held_pred={f"{w:.4f}": round(p, 4)
                                       for w, p in mariner[0].items()} if mariner[0] else None,
                            held_rmse=round(mariner[1], 4)),
               repetition_harm_ce_a=round(harm, 4),
               best_objective=best_l, drop_from_base=round(drop, 4),
               arm_spread=round(spread, 4),
               cond_i_harm=cond_i, cond_ii_mariner_better=cond_ii,
               verdict=verdict)
    print(json.dumps(out, indent=2))
    Path(__file__).with_name("analysis.json").write_text(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
