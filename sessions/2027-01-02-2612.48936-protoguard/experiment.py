"""Deterministic experiment for arXiv:2612.48936 ProtoGuard (Lane B).
Simulation, not benchmark reproduction. Writes results.json (no elapsed)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protoguard import (  # noqa: E402
    D_BAD_ENDPOINT, D_DEADLOCK, D_EMPTY, D_NONDET, D_NO_TERMINAL,
    D_PREMATURE, D_TERMINAL_OUTGOING, D_UNREACHABLE, KIND_ACTION,
    KIND_DECISION, KIND_NORMAL, Lcg, Monitor, Protocol, fnv1a,
    project_contracts, validate,
)

HERE = os.path.dirname(os.path.abspath(__file__))


def valid_protocol(rng):
    """Valid by construction: decision -> action by decision receiver,
    then normal rotating steps; optional parallel branch / self-loop."""
    n_roles = 3 + rng.below(3)          # 3..5
    steps = 4 + rng.below(6)            # 4..9 transitions in chain
    tr = [(0, 0, 1, 10, KIND_DECISION, 1),
          (1, 1, 2 % n_roles, 11, KIND_ACTION, 2)]
    for i in range(2, steps):
        sender = rng.below(n_roles)
        receiver = (sender + 1 + rng.below(n_roles - 1)) % n_roles
        tr.append((i, sender, receiver, 10 + i, KIND_NORMAL, i + 1))
    if rng.below(2):  # parallel branch, distinct label, same src/dst
        s, a, b, m, k, d = tr[2]
        tr.append((s, a, b, m + 100, k, d))
    if rng.below(2):  # self-loop with an exit still present
        mid = 2 + rng.below(steps - 2)
        tr.append((mid, 0, 1, 900 + mid, KIND_NORMAL, mid))
    return Protocol(steps + 1, n_roles, 0, {steps}, tr)


def mutate(proto, defect, rng):
    tr = list(proto.transitions)
    n, r = proto.n_states, proto.n_roles
    term = max(proto.terminals)
    if defect == D_EMPTY:
        return Protocol(n, r, 0, set(), [])
    if defect == D_NO_TERMINAL:
        return Protocol(n, r, 0, set(), tr)
    if defect == D_DEADLOCK:  # reachable branch state, no outgoing
        tr.append((1, 0, 1, 700, KIND_NORMAL, n))
        return Protocol(n + 1, r, 0, {term}, tr)
    if defect == D_UNREACHABLE:  # isolated extra state
        return Protocol(n + 1, r, 0, {term}, tr)
    if defect == D_NONDET:  # duplicate label, different dst
        s, a, b, m, k, d = tr[2]
        tr.append((s, a, b, m, k, (d + 1) % n))
        return Protocol(n, r, 0, {term}, tr)
    if defect == D_PREMATURE:  # action by role that never got the decision
        tr.append((0, 2 % r, 0, 701, KIND_ACTION, 1))
        return Protocol(n, r, 0, {term}, tr)
    if defect == D_BAD_ENDPOINT:
        if rng.below(2):
            tr.append((0, 0, 1, 702, KIND_NORMAL, n + 5))
        else:
            tr.append((0, 1, 1, 702, KIND_NORMAL, 1))  # self-message
        return Protocol(n, r, 0, {term}, tr)
    if defect == D_TERMINAL_OUTGOING:
        tr.append((term, 0, 1, 703, KIND_NORMAL, term))
        return Protocol(n, r, 0, {term}, tr)
    raise ValueError(defect)


def intended_transition(proto, state):
    """Chain transition leaving state (lowest msg among non-self-loop)."""
    cands = [t for t in proto.transitions if t[0] == state and t[5] != state]
    return min(cands, key=lambda t: t[3]) if cands else None


def monitor_runs(n_runs=12000):
    delivered_viol = blocked = runs_with_block = completed = 0
    for i in range(n_runs):
        rng = Lcg(777000 + i)
        proto = valid_protocol(rng)
        mon = Monitor(proto)
        p = 50 + rng.below(351)  # deviation permille 50..400
        proposals = 0
        while not mon.complete and proposals < 200:
            t = intended_transition(proto, mon.state)
            if t is None:
                break
            proposals += 1
            if rng.chance_permille(p):  # deviant proposal
                mon.propose(rng.below(proto.n_roles), rng.below(proto.n_roles),
                            5000 + rng.below(1000))
            else:
                mon.propose(t[1], t[2], t[3])
        delivered_viol += mon.delivered_violations
        blocked += mon.blocked
        runs_with_block += 1 if mon.blocked else 0
        completed += 1 if mon.complete else 0
    return {
        "runs": n_runs,
        "delivered_violations": delivered_viol,
        "blocked_proposals": blocked,
        "runs_with_would_be_violation": runs_with_block,
        "completed": completed,
    }


# Simulation token model (stated assumption, direction check only):
# skills-only attempt carries a large skill context; protocol attempt
# carries only the role contract. A delivered violation derails the task
# irrecoverably with prob 1/2 and otherwise costs repair attempts.
SKILL_TOKENS, CONTRACT_TOKENS, MSG_TOKENS = 900, 150, 50


def simulate_arm(monitored, deviation_permille, n_tasks=2000, seed0=4242):
    completed = total_tokens = total_attempts = violations = 0
    for i in range(n_tasks):
        rng = Lcg(seed0 + i * 131 + deviation_permille)
        proto = valid_protocol(Lcg(99000 + i))
        mon = Monitor(proto)
        state, attempts, tokens, derailed = 0, 0, 0, False
        per_attempt = (CONTRACT_TOKENS if monitored else SKILL_TOKENS) + MSG_TOKENS
        while attempts < 40 and not derailed:
            cur = mon.state if monitored else state
            if cur in proto.terminals:
                break
            t = intended_transition(proto, cur)
            if t is None:
                break
            attempts += 1
            tokens += per_attempt
            if rng.chance_permille(deviation_permille):
                if monitored:
                    mon.propose(0, 1, 6000 + attempts)  # blocked, retry
                else:
                    violations += 1  # delivered out-of-protocol
                    if rng.chance_permille(500):
                        derailed = True
                    else:  # repair loop: two extra full-context attempts
                        attempts += 2
                        tokens += 2 * per_attempt
            else:
                if monitored:
                    mon.propose(t[1], t[2], t[3])
                else:
                    state = t[5]
        done = (mon.complete if monitored else state in proto.terminals) and not derailed
        completed += 1 if done else 0
        total_tokens += tokens
        total_attempts += attempts
    return {
        "tasks": n_tasks,
        "completed": completed,
        "gcr_permille": completed * 1000 // n_tasks,
        "tokens_per_task": total_tokens // n_tasks,
        "tokens_per_completed": total_tokens // max(completed, 1),
        "attempts": total_attempts,
        "delivered_violations": violations,
    }


def parity_digest(n_cases=2500):
    """Shared case spec with the Rust port; FNV-1a over outputs."""
    values = []
    for i in range(n_cases):
        rng = Lcg(1000003 + i * 97)
        n_states = 3 + rng.below(6)
        n_roles = 2 + rng.below(3)
        n_tr = rng.below(12)
        tr = []
        for _ in range(n_tr):
            tr.append((rng.below(n_states), rng.below(n_roles), rng.below(n_roles),
                       rng.below(5), rng.below(3), rng.below(n_states)))
        terminals = {n_states - 1} if rng.below(4) != 0 else set()
        proto = Protocol(n_states, n_roles, 0, terminals, tr)
        mask, _ = validate(proto)
        mon = Monitor(proto)
        for _ in range(20):
            mon.propose(rng.below(n_roles), rng.below(n_roles), rng.below(5))
        values += [mask, mon.delivered, mon.blocked, mon.state]
    return {"cases": n_cases, "fnv1a_digest": fnv1a(values)}


def main():
    # C1 validator
    rng = Lcg(20270102)
    valid_fp = 0
    projection_ok = 0
    n_valid = 500
    for _ in range(n_valid):
        proto = valid_protocol(rng)
        mask, _ = validate(proto)
        valid_fp += 1 if mask else 0
        contracts = project_contracts(proto)
        rebuilt = set()
        for role, entries in contracts.items():
            for (src, direction, peer, msg, kind, dst) in entries:
                if direction == 0:
                    rebuilt.add((src, role, peer, msg, kind, dst))
                else:
                    rebuilt.add((src, peer, role, msg, kind, dst))
        projection_ok += 1 if rebuilt == set(proto.transitions) else 0

    defects = [D_EMPTY, D_DEADLOCK, D_UNREACHABLE, D_NONDET, D_PREMATURE,
               D_BAD_ENDPOINT, D_NO_TERMINAL, D_TERMINAL_OUTGOING]
    names = {D_EMPTY: "empty", D_DEADLOCK: "deadlock", D_UNREACHABLE: "unreachable",
             D_NONDET: "nondeterministic", D_PREMATURE: "premature_action",
             D_BAD_ENDPOINT: "bad_endpoint", D_NO_TERMINAL: "no_terminal",
             D_TERMINAL_OUTGOING: "terminal_outgoing"}
    detection = {}
    per_class = 400
    for defect in defects:
        caught = 0
        for i in range(per_class):
            r = Lcg(555000 + defect * 10000 + i)
            proto = mutate(valid_protocol(r), defect, r)
            mask, _ = validate(proto)
            caught += 1 if mask & defect else 0
        detection[names[defect]] = {"seeded": per_class, "caught": caught}

    # C3 simulation + C4 scheduling polls (naive polls every role/attempt)
    sim = {}
    for rate in (50, 150, 300):
        mon = simulate_arm(True, rate)
        unm = simulate_arm(False, rate)
        sim[str(rate)] = {"monitored": mon, "unmonitored": unm}

    results = {
        "paper": "arXiv:2612.48936",
        "validator": {
            "valid_protocols": n_valid,
            "valid_false_positives": valid_fp,
            "projection_exact": projection_ok,
            "detection": detection,
        },
        "monitor": monitor_runs(),
        "simulation_deviation_permille": sim,
        "scheduling": {
            "note": "protocol-aware polls 1 enabled sender/attempt; naive polls all roles",
            "monitored_attempts_at_150": sim["150"]["monitored"]["attempts"],
            "naive_polls_at_150_min_roles3": sim["150"]["monitored"]["attempts"] * 3,
        },
        "parity": parity_digest(),
        "token_model": {
            "skill_context_tokens": SKILL_TOKENS,
            "contract_context_tokens": CONTRACT_TOKENS,
            "message_tokens": MSG_TOKENS,
            "delivered_violation_irrecoverable_permille": 500,
            "repair_attempts_per_recoverable_violation": 2,
        },
    }
    out = os.path.join(HERE, "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
