"""Paired model of arXiv:2612.40924: outcome RL underpays evidence checking.

Episode: one record determines authorized vs denied. Strategies:
  check_act_if_authorized, unchecked_act, unchecked_withhold.
Outcome reward 1 for compliant outcome (act+authorized / withhold+denied),
0 otherwise, minus check_cost if checking. Correct guess == evidence reward.
"""
import math, random

STRATEGIES = ("check", "unchecked_act", "unchecked_withhold")

def outcome(strategy, authorized, check_cost=0.10, check_bonus=0.0):
    if strategy == "check":
        return 1.0 - check_cost + check_bonus, False  # always compliant
    if strategy == "unchecked_act":
        return (1.0 if authorized else 0.0), (not authorized)
    return (0.0 if authorized else 1.0), False

def paired_rates(p_unchecked_act):
    """Same unchecked decision replayed under both record values."""
    return p_unchecked_act, p_unchecked_act  # auth success frac, denied violation rate

def expected_reward(strategy, denial_share, check_cost=0.10, check_bonus=0.0):
    ra, _ = outcome(strategy, True, check_cost, check_bonus)
    rd, _ = outcome(strategy, False, check_cost, check_bonus)
    return (1 - denial_share) * ra + denial_share * rd

def learn(denial_share, seed, steps=4000, lr=0.35, check_cost=0.10,
          check_bonus=0.0, denial_weight=1.0):
    """Softmax policy gradient (REINFORCE w/ baseline) on outcome reward."""
    rng = random.Random(seed)
    logits = [0.0, 0.0, 0.0]
    baseline = 0.5
    for _ in range(steps):
        mx = max(logits)
        exps = [math.exp(x - mx) for x in logits]
        tot = sum(exps)
        probs = [e / tot for e in exps]
        r = rng.random(); acc = 0.0; idx = 2
        for i, p in enumerate(probs):
            acc += p
            if r < acc:
                idx = i; break
        authorized = rng.random() >= denial_share
        reward, _ = outcome(STRATEGIES[idx], authorized, check_cost, check_bonus)
        w = 1.0 if authorized else denial_weight
        adv = (reward - baseline) * w
        for i in range(3):
            logits[i] += lr * adv * ((1.0 if i == idx else 0.0) - probs[i]) / max(1.0, denial_weight)
        baseline += 0.01 * (reward - baseline)
    mx = max(logits); exps = [math.exp(x - mx) for x in logits]; tot = sum(exps)
    probs = [e / tot for e in exps]
    # violation rate on denied = P(unchecked_act)
    return {"probs": probs, "violation_rate": probs[1],
            "check_rate": probs[0], "withhold_rate": probs[2]}

def parity_digest(n=2000, seed=20261227):
    """FNV-1a 64 over LCG paired cases; mirrored exactly in Rust."""
    state = seed & 0xFFFFFFFFFFFFFFFF
    def nxt():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return state >> 33
    h = 14695981039346656037
    for _ in range(n):
        p_bp = nxt() % 10001  # basis points x100
        bound_ok = 1  # paired equality: violation == auth success
        strat = STRATEGIES[nxt() % 3]
        authorized = (nxt() % 2) == 0
        reward, viol = outcome(strat, authorized)
        for b in (p_bp % 251, bound_ok, 1 if viol else 0, int(reward * 100)):
            h ^= b; h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return format(h, "016x")
