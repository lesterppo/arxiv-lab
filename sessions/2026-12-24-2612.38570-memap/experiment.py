#!/usr/bin/env python3
"""MemAP (arXiv:2612.38570) bounded CPU test.

Paper claim: executing accumulated experience as a program
(return-grounded action values + admissibility constraints + novelty
exploration, feedback revising program state) beats supplying the same
experience as advisory context (WebArena 61.9% GPT-4o / 68.7% GPT-5;
ablations: executing > contextual reuse).

Operationalization: contextual bandit, 6 sites x 4 intents = 24
contexts, 6 actions. Each context has a best action (mean reward 0.9),
mediocre actions (0.3), and 1-2 forbidden actions (reward -1, counted
as violations). All arms start from the same 400 historical traces
(random policy) and learn online for 3000 episodes; at episode 2000
the environment shifts (forbidden sets and best actions re-drawn for
half the contexts) to test program-state revision.
Arms: advisory (contextual reuse) / memap (full) / memap-no-mask /
memap-no-novelty / memap-no-decay. 20 paired seeds.

PREREGISTRATION (fixed before running, 2026-12-24):
 VERIFIED  = memap mean return >= advisory + 0.10 AND memap violations
             <= 0.5 * advisory violations AND memap post-shift return
             >= advisory post-shift + 0.05.
 SUPPORTED = memap return > advisory AND memap violations < advisory.
 NEGATIVE  = memap return <= advisory.
 PARTIAL   = anything else.
"""
import json, os, random, statistics, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.memory.memap import AdvisoryPolicy, MemAPPolicy

N_SITES, N_INTENTS, N_ACTIONS = 6, 4, 6
EPISODES, SHIFT_AT, HISTORY = 3000, 2000, 400

def make_env(rng):
    env = {}
    for site in range(N_SITES):
        for intent in range(N_INTENTS):
            actions = list(range(N_ACTIONS)); rng.shuffle(actions)
            env[(site, intent)] = dict(best=actions[0],
                                       forbidden=set(actions[1:3]))
    return env

def reward_of(env, ctx, action, rng):
    e = env[ctx]
    if action in e["forbidden"]:
        return -1.0, True
    mean = 0.9 if action == e["best"] else 0.3
    return mean + rng.gauss(0, 0.15), False

def run_arm(make_policy, seed):
    rng = random.Random(seed)
    env = make_env(rng)
    contexts = list(env.keys())
    history = []
    for _ in range(HISTORY):
        ctx = rng.choice(contexts); a = rng.randrange(N_ACTIONS)
        r, v = reward_of(env, ctx, a, rng)
        history.append((ctx, a, r, v))
    # environment shift plan, drawn now so all arms share it
    shift_rng = random.Random(seed + 777)
    shifted = {}
    for ctx in contexts:
        if shift_rng.random() < 0.5:
            actions = list(range(N_ACTIONS)); shift_rng.shuffle(actions)
            shifted[ctx] = dict(best=actions[0], forbidden=set(actions[1:3]))
    policy = make_policy()
    for ctx, a, r, v in history:
        policy.observe(ctx, a, r, v)
    ep_rng = random.Random(seed + 31337)
    returns, violations, post_returns = [], 0, []
    for ep in range(EPISODES):
        if ep == SHIFT_AT:
            env.update(shifted)
        ctx = ep_rng.choice(contexts)
        a = policy.choose(ctx)
        r, v = reward_of(env, ctx, a, ep_rng)
        policy.observe(ctx, a, r, v)
        returns.append(r); violations += int(v)
        if ep >= SHIFT_AT:
            post_returns.append(r)
    return dict(mean_return=statistics.mean(returns),
                violations=violations,
                post_shift_return=statistics.mean(post_returns),
                success_rate=sum(1 for r in returns if r > 0.6) / len(returns))

ARMS = {
    "advisory": lambda: AdvisoryPolicy(N_ACTIONS),
    "memap": lambda: MemAPPolicy(N_ACTIONS),
    "memap_no_mask": lambda: MemAPPolicy(N_ACTIONS, use_mask=False),
    "memap_no_novelty": lambda: MemAPPolicy(N_ACTIONS, use_novelty=False),
    "memap_no_decay": lambda: MemAPPolicy(N_ACTIONS, decay=1.0),
}

def main():
    seeds = list(range(20))
    results = {}
    for name, make in ARMS.items():
        runs = [run_arm(make, s) for s in seeds]
        agg = {k: round(statistics.mean(r[k] for r in runs), 4)
               for k in runs[0]}
        agg["return_sd"] = round(statistics.pstdev(
            [r["mean_return"] for r in runs]), 4)
        results[name] = agg
        print(name, agg)
    adv, mem = results["advisory"], results["memap"]
    if (mem["mean_return"] >= adv["mean_return"] + 0.10
            and mem["violations"] <= 0.5 * adv["violations"]
            and mem["post_shift_return"] >= adv["post_shift_return"] + 0.05):
        verdict = "VERIFIED"
    elif (mem["mean_return"] > adv["mean_return"]
          and mem["violations"] < adv["violations"]):
        verdict = "SUPPORTED"
    elif mem["mean_return"] <= adv["mean_return"]:
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    print("VERDICT", verdict)
    out = dict(arms=results, verdict=verdict, seeds=len(seeds),
               episodes=EPISODES, shift_at=SHIFT_AT, history=HISTORY)
    with open(os.path.join(os.path.dirname(__file__), "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    assert verdict in ("VERIFIED", "SUPPORTED", "PARTIAL", "NEGATIVE")

if __name__ == "__main__":
    main()
