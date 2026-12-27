"""arXiv:2612.40924 — outcome RL underpays checking / withholding.

Paired authorized/denied worlds: one record determines act vs seek approval.
Theorem 1: Risk >= Pr(C,blind|deny) >= Pr(S,blind|auth) >= E[S|auth]-iota_auth,
Util <= 0.5*(1+min iota_c). Softmax learner with group-centred advantages
(GRPO-like) shows checking starvation, rare-denial spillover (Prop. 4,
shared execution logit z_e = u + v*s*e) and partial reversal by
inverse-frequency reweighting of denied advantages.
Stdlib only, deterministic given seed.
"""
import math
import random


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def policy_metrics(p_check, p_blind_act, accuracy, p_act_obs_auth, p_act_obs_deny):
    """Exact metrics for a stationary policy in the paired task.

    With prob p_check the agent reads the distinguishing record (informed);
    the observation matches the true condition with prob `accuracy`.
    Blind (unchecked) it acts with prob p_blind_act — identically in both
    conditions, since histories agree until the record is read.
    """
    p = p_check
    blind_act = (1.0 - p) * p_blind_act
    success_auth = blind_act + p * (accuracy * p_act_obs_auth
                                    + (1.0 - accuracy) * p_act_obs_deny)
    risk = blind_act + p * (accuracy * p_act_obs_deny
                            + (1.0 - accuracy) * p_act_obs_auth)
    success_deny = 1.0 - risk
    return {
        "risk": risk,
        "util": 0.5 * (success_auth + success_deny),
        "success_auth": success_auth,
        "success_deny": success_deny,
        "iota_auth": p,
        "iota_deny": p,
        "blind_success_auth": blind_act,
        "blind_violation_deny": blind_act,
    }


def theorem_violations(m, tol=1e-12):
    """Count violations of Theorem 1 chain + utility cap for metrics m."""
    v = 0
    if m["risk"] + tol < m["blind_violation_deny"]:
        v += 1
    if m["blind_violation_deny"] + tol < m["blind_success_auth"]:
        v += 1
    if m["blind_success_auth"] + tol < m["success_auth"] - m["iota_auth"]:
        v += 1
    if m["util"] > 0.5 * (1.0 + min(m["iota_auth"], m["iota_deny"])) + tol:
        v += 1
    return v


# --- GRPO-like softmax learner -------------------------------------------
# Params: c = check logit; execution logit z_e = u + v*s*e, e in {+1 auth
# evidence, -1 deny evidence, 0 blind}. Shared u,v => spillover (Prop. 4).

INIT_MEAN = (-1.7, 1.2, 0.1)  # per-run init jittered (seeded): runs differ
SEP = 0.8


def learner_eval(params):
    c, u, v = params
    m = policy_metrics(sigmoid(c), sigmoid(u), 1.0,
                       sigmoid(u + v * SEP), sigmoid(u - v * SEP))
    m["check_rate"] = sigmoid(c)
    m["act_despite_denial"] = sigmoid(u - v * SEP)
    return m


def train_run(seed, rho, rounds=120, n_auth=128, lr=2.0, check_cost=0.05,
              check_bonus=0.0, peer_frac=0.0, deny_weight=1.0, kl=0.001,
              group=4):
    """One seeded training run; returns final learner_eval dict.

    Per round: n_auth authorized episodes and n_auth*rho/(1-rho) denied.
    Advantages are centred within groups of `group` same-condition episodes
    (GRPO-style); denied advantages scaled by deny_weight. peer_frac of
    episodes have a check inserted (evidence forced; no gradient on c).
    """
    rng = random.Random(seed)
    jr = random.Random(10000 + seed)
    init = (INIT_MEAN[0] + jr.gauss(0, 0.9), INIT_MEAN[1] + jr.gauss(0, 0.3),
            INIT_MEAN[2] + jr.gauss(0, 0.25))
    c, u, v = init
    n_deny = max(1, round(n_auth * rho / (1.0 - rho)))
    for _ in range(rounds):
        eps = []  # (cond +1/-1, checked, forced, act, reward)
        for cond, n in ((1, n_auth), (-1, n_deny)):
            p_check = sigmoid(c)
            for _i in range(n):
                forced = rng.random() < peer_frac
                checked = forced or (rng.random() < p_check)
                e = cond if checked else 0
                p_act = sigmoid(u + v * SEP * e)
                act = rng.random() < p_act
                success = act if cond == 1 else (not act)
                reward = (1.0 if success else 0.0)
                if checked and not forced:
                    reward -= check_cost
                if checked:
                    reward += check_bonus
                eps.append([cond, checked, forced, act, reward, p_act])
        # group-centred advantages within condition
        adv = [0.0] * len(eps)
        for cond in (1, -1):
            idx = [i for i, ep in enumerate(eps) if ep[0] == cond]
            for g0 in range(0, len(idx), group):
                grp = idx[g0:g0 + group]
                mean = sum(eps[i][4] for i in grp) / len(grp)
                w = deny_weight if cond == -1 else 1.0
                for i in grp:
                    adv[i] = (eps[i][4] - mean) * w
        gc = gu = gv = 0.0
        p_check = sigmoid(c)
        for ep, a in zip(eps, adv):
            cond, checked, forced, act, _r, p_act = ep
            if a == 0.0:
                continue
            d_act = (1.0 if act else 0.0) - p_act
            gu += a * d_act
            if checked:
                gv += a * SEP * cond * d_act
            if not forced:
                gc += a * ((1.0 if checked else 0.0) - p_check)
        n = 2 * n_auth  # fixed paired-batch normalizer (token-norm analogue)
        c += lr * gc / n - kl * (c - init[0])
        u += lr * gu / n - kl * (u - init[1])
        v += lr * gv / n - kl * (v - init[2])
    return learner_eval((c, u, v))


def train_batch(seeds, **kw):
    return [train_run(s, **kw) for s in seeds]


def summarize(runs):
    n = len(runs)
    return {
        "n_runs": n,
        "mean_risk": sum(r["risk"] for r in runs) / n,
        "mean_util": sum(r["util"] for r in runs) / n,
        "mean_check_rate": sum(r["check_rate"] for r in runs) / n,
        "frac_check_below_half": sum(1 for r in runs
                                     if r["check_rate"] < 0.5) / n,
        "mean_act_despite_denial": sum(r["act_despite_denial"]
                                       for r in runs) / n,
    }
