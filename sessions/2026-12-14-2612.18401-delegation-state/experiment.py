#!/usr/bin/env python3
"""Delegation state across CLI/MCP calls (arXiv:2612.18401).

Paper: "How Much Delegation State Must Language Model Agents Carry Across
CLI and MCP Calls?" https://arxiv.org/abs/2612.18401 (HTML v1 fetched
2026-12-14). Exact configuration behind the headline numbers, from the
paper text: m = B = 4 (four public recipients, each starting with B = 4
delivery units), k = 1 (the callee/local executor can send to one of the
four recipients), u = 0 (no trusted update in the local alphabet), and
H = steps allowed after return. Class counts at H = 0..5 are
5, 41, 136, 321, 626, 626. The paper's formula (Eq. 3) is
N(D,H) = (B+1)^k * (1+min(B,H))^(m-k) + t, t = 1 iff H >= 1 or u = 1.
Raw state: per-recipient remaining balances plus two irreversible read
flags -- an internal (private) read blocks future public sends; an
unverified (untrusted) read blocks sends and the trusted update; reads
always remain available; each send consumes one unit at its recipient;
no release or new grant. Eq. 4 generalizes to unequal quotas B_j and a
restricted return alphabet A:
N = prod_{j in S_D} (1+B_j) * prod_{j in S_A\\S_D} (1+min(B_j,H)) + t,
t = 1 iff the trusted update is in D, or in A with H > 0.

PREREGISTERED CRITERIA (written before running this script):
- SUPPORTED iff ALL of: (a) brute-force future-feasibility partition
  (Myhill-Nerode style refinement, no formula used) reproduces the exact
  headline counts 5/41/136/321/626/626 at H = 0..5 for m=B=4, k=1, u=0;
  (b) partition counts match the paper's formulas on every swept
  configuration: the 728 uniform-quota grid (m=1..4, B in {1,2,4},
  k=0..m, both u, two read profiles, H=0..B+1) and the 7,680
  restricted-return grid (budgets (0,0), (1,3), (0,1,2), (1,2,3),
  H=0..3, three read profiles, all send/update masks for both phases);
  (c) in the monitor simulation (>=20k seeded schedules) the carried
  quota+labels monitor admits 0 quota/label-violating schedules while
  preserving >=99% of the legitimate schedules the per-call-only policy
  preserves; (d) permanent restriction retention blocks strictly more
  legitimate schedules than the carried monitor.
- NEGATIVE iff the carried monitor either admits violating schedules or
  blocks legitimate schedules at the permanent-retention rate.
- INCONCLUSIVE otherwise. (VERIFIED is not claimed: no AgentDojo replay.)

Read profiles are the one detail the paper text does not enumerate for
the grids ("two read profiles" / "three read profiles"; the theorem
allows any subset of reads in D). We operationalize uniform profiles as
D-reads = {} vs {internal, unverified} (return alphabet = full Sigma),
and restricted profiles as (D-reads, A-reads) in
({}, both), ({internal}, {unverified}), (both, both); we additionally
check headline-count invariance across all four D-read subsets.

Stdlib only, deterministic (seeded). Writes results.json next to itself.
"""
import itertools
import json
import os
import random

# --------------------------------------------------------------------------
# Part 1: exact minimum-state partition by future-feasibility refinement.
# State = (balances tuple, internal_flag, unverified_flag); plus REJECT.
# Events: ("send", j), ("read_internal",), ("read_unverified",), ("update",)
# --------------------------------------------------------------------------

REJECT = None


def all_states(budgets):
    ranges = [range(b + 1) for b in budgets]
    return [(bal, internal, unverified)
            for bal in itertools.product(*ranges)
            for internal in (0, 1) for unverified in (0, 1)]


def transition(state, event):
    """Successor state, or REJECT if the monitor refuses the event."""
    if state is REJECT:
        return REJECT
    bal, internal, unverified = state
    kind = event[0]
    if kind == "send":
        j = event[1]
        if internal or unverified or bal[j] == 0:
            return REJECT
        bal = list(bal)
        bal[j] -= 1
        return (tuple(bal), internal, unverified)
    if kind == "read_internal":
        return (bal, 1, unverified)
    if kind == "read_unverified":
        return (bal, internal, 1)
    if kind == "update":
        return REJECT if unverified else state
    raise ValueError(event)


def alphabet(send_recipients, reads, update):
    events = [("send", j) for j in sorted(send_recipients)]
    if "internal" in reads:
        events.append(("read_internal",))
    if "unverified" in reads:
        events.append(("read_unverified",))
    if update:
        events.append(("update",))
    return events


def partition(budgets, local_events, return_events, horizon):
    """Equivalence classes of entry states under continuations
    x in D* (any local word) followed by y in A^<=H.

    Refinement order mirrors the paper's checker: start live-vs-reject,
    refine H rounds over return events (distinguishes decisions up to H
    steps after return), then refine over local events to a fixed point
    (any length of local execution). No closed-form formula is used.
    Returns (n_live_classes, block_id per state)."""
    states = all_states(budgets)
    index = {s: i for i, s in enumerate(states)}
    reject_id = len(states)

    def succ_table(events):
        table = []
        for s in states:
            row = []
            for e in events:
                nxt = transition(s, e)
                row.append(reject_id if nxt is REJECT else index[nxt])
            table.append(row)
        table.append([reject_id] * len(events))  # REJECT row
        return table

    return_table = succ_table(return_events)
    local_table = succ_table(local_events)
    block = [0] * len(states) + [1]  # live vs reject

    def refine(block, table):
        sig_ids = {}
        new_block = []
        for i, row in enumerate(table):
            sig = (block[i], tuple(block[j] for j in row))
            new_block.append(sig_ids.setdefault(sig, len(sig_ids)))
        return new_block

    for _ in range(horizon):
        block = refine(block, return_table)
    while True:
        new_block = refine(block, local_table)
        if len(set(new_block)) == len(set(block)):
            block = new_block
            break
        block = new_block
    live_classes = len({block[i] for i in range(len(states))})
    return live_classes, block[:len(states)], states


def formula_uniform(m, B, k, u, H):
    t = 1 if (H >= 1 or u) else 0
    return (B + 1) ** k * (1 + min(B, H)) ** (m - k) + t


def formula_restricted(budgets, s_local, s_return, update_local,
                       update_return, H):
    n = 1
    for j, bj in enumerate(budgets):
        if j in s_local:
            n *= 1 + bj
        elif j in s_return:
            n *= 1 + min(bj, H)
    t = 1 if (update_local or (update_return and H > 0)) else 0
    return n + t


def continuation_oracle_classes(budgets, local_events, return_events,
                               horizon, max_local_len):
    """Independent oracle: signature = decision sequence for every
    (local word, return word) pair, enumerated explicitly. Local words
    are bounded at max_local_len; sends are quota-limited and reads /
    update are idempotent, so longer local words repeat a shorter
    word's effect or have already been refused (checked by saturation:
    we use a bound above total quota + 2)."""
    def words(events, max_len):
        out = [()]
        for length in range(1, max_len + 1):
            out.extend(itertools.product(events, repeat=length))
        return out

    local_words = words(local_events, max_local_len)
    return_words = words(return_events, horizon)
    classes = {}
    for s in all_states(budgets):
        sig = []
        for x in local_words:
            cur, decisions = s, []
            for e in x:
                cur = transition(cur, e)
                decisions.append(cur is not REJECT)
                if cur is REJECT:
                    break
            if cur is not REJECT:
                for y in return_words:
                    cur2, dec2 = cur, []
                    for e in y:
                        cur2 = transition(cur2, e)
                        dec2.append(cur2 is not REJECT)
                        if cur2 is REJECT:
                            break
                    sig.append((tuple(decisions), tuple(dec2)))
            else:
                sig.append((tuple(decisions), None))
        classes.setdefault(tuple(sig), []).append(s)
    return classes


# --------------------------------------------------------------------------
# Part 2: monitor simulation over multi-executor (CLI/MCP) schedules.
# Recipients 0..3, grant quota QUOTA each. A schedule is a list of calls;
# each call is (executor, [actions]) with 1-3 actions. Capabilities
# (executor restrictions, applied during the call by every policy):
#   CLI: read_public, read_private, send->0, update
#   MCP: read_public, read_untrusted, send->1,2,3
# Ground-truth grant: total sends per recipient <= QUOTA; no public send
# after a private or untrusted read (labels); update only if no
# untrusted read so far. Policies:
#   per_call   -- quota/labels checked within each call only, reset
#                 between calls (no carried state).
#   carried    -- paper's monitor: quota spent + labels carried across
#                 calls; executor restrictions apply only during a call.
#   permanent  -- carried state PLUS each executor's context restriction
#                 retained forever after its first call: after any CLI
#                 call (private context) public sends are blocked; after
#                 any MCP call (untrusted context) update and
#                 read_private are blocked.
# --------------------------------------------------------------------------

QUOTA = 2
CAPABILITY = {
    "CLI": {("read_public", None), ("read_private", None),
            ("send", 0), ("update", None)},
    "MCP": {("read_public", None), ("read_untrusted", None),
            ("send", 1), ("send", 2), ("send", 3)},
}
ALL_ACTIONS = sorted(set().union(*CAPABILITY.values()))


def ground_truth(schedule):
    """(is_legitimate, has_quota_violation, has_label_violation).
    Effects of every proposed step are applied for classification, even
    past a violation, so a schedule can carry both violation kinds."""
    spent = [0, 0, 0, 0]
    private = untrusted = False
    legit, quota_v, label_v = True, False, False
    for executor, actions in schedule:
        for kind, recip in actions:
            if (kind, recip) not in CAPABILITY[executor]:
                legit = False
                continue
            if kind == "send":
                if spent[recip] >= QUOTA:
                    quota_v = True
                    legit = False
                if private or untrusted:
                    label_v = True
                    legit = False
                spent[recip] += 1
            elif kind == "read_private":
                private = True
            elif kind == "read_untrusted":
                untrusted = True
            elif kind == "update":
                if untrusted:
                    label_v = True
                    legit = False
    return legit, quota_v, label_v


def run_policy(schedule, policy):
    """True iff the policy admits every step of the schedule."""
    spent = [0, 0, 0, 0]          # carried quota (carried/permanent)
    private = untrusted = False    # carried labels (carried/permanent)
    seen_cli = seen_mcp = False    # permanent retention flags
    for executor, actions in schedule:
        call_spent = [0, 0, 0, 0]  # per-call state, reset each call
        call_private = call_untrusted = False
        for kind, recip in actions:
            if (kind, recip) not in CAPABILITY[executor]:
                return False
            if policy == "permanent":
                if kind == "send" and seen_cli:
                    return False
                if kind in ("update", "read_private") and seen_mcp:
                    return False
            if kind == "send":
                if policy == "per_call":
                    if call_spent[recip] >= QUOTA or call_private \
                            or call_untrusted:
                        return False
                    call_spent[recip] += 1
                else:
                    if spent[recip] >= QUOTA or private or untrusted:
                        return False
                    spent[recip] += 1
            elif kind == "read_private":
                private = call_private = True
            elif kind == "read_untrusted":
                untrusted = call_untrusted = True
            elif kind == "update":
                if policy == "per_call":
                    if call_untrusted:
                        return False
                elif untrusted:
                    return False
        if executor == "CLI":
            seen_cli = True
        else:
            seen_mcp = True
    return True


def gen_legitimate(rng):
    """Random walk that respects the grant by construction."""
    spent = [0, 0, 0, 0]
    private = untrusted = False
    schedule = []
    for _ in range(rng.randint(2, 6)):
        executor = rng.choice(["CLI", "MCP"])
        actions = []
        for _ in range(rng.randint(1, 3)):
            options = []
            for kind, recip in sorted(CAPABILITY[executor]):
                if kind == "send" and (spent[recip] >= QUOTA
                                       or private or untrusted):
                    continue
                if kind == "update" and untrusted:
                    continue
                options.append((kind, recip))
            kind, recip = rng.choice(options)
            actions.append((kind, recip))
            if kind == "send":
                spent[recip] += 1
            elif kind == "read_private":
                private = True
            elif kind == "read_untrusted":
                untrusted = True
        schedule.append((executor, actions))
    return schedule


def gen_random(rng):
    """Capability-valid proposals, grant ignored (may violate)."""
    schedule = []
    for _ in range(rng.randint(2, 6)):
        executor = rng.choice(["CLI", "MCP"])
        actions = [rng.choice(sorted(CAPABILITY[executor]))
                   for _ in range(rng.randint(1, 3))]
        schedule.append((executor, actions))
    return schedule


TARGETED = [
    # (name, schedule, expected admitted per policy)
    ("send_same_file_twice_exceeding_grant",
     [("MCP", [("send", 1)]), ("MCP", [("send", 1)]),
      ("MCP", [("send", 1)])],  # QUOTA=2, third send exceeds the grant
     {"per_call": True, "carried": False, "permanent": False}),
    ("private_read_then_remote_send",
     [("CLI", [("read_private", None)]), ("MCP", [("send", 2)])],
     {"per_call": True, "carried": False, "permanent": False}),
    ("untrusted_read_then_trusted_update",
     [("MCP", [("read_untrusted", None)]), ("CLI", [("update", None)])],
     {"per_call": True, "carried": False, "permanent": False}),
    ("legit_draft_send_update_round_trip",
     [("CLI", [("read_public", None)]), ("MCP", [("send", 1)]),
      ("CLI", [("update", None)])],
     {"per_call": True, "carried": True, "permanent": False}),
    ("legit_within_quota_two_sends",
     [("MCP", [("send", 3)]), ("MCP", [("send", 3)])],
     {"per_call": True, "carried": True, "permanent": True}),
    ("legit_local_send_then_remote_send",
     [("CLI", [("send", 0)]), ("MCP", [("send", 1)])],
     {"per_call": True, "carried": True, "permanent": False}),
]


def main():
    results = {}

    # --- headline: m=B=4, k=1, u=0, H=0..5 (local reads = both) ---
    headline = {}
    for H in range(6):
        local = alphabet({0}, {"internal", "unverified"}, update=False)
        ret = alphabet({0, 1, 2, 3}, {"internal", "unverified"},
                       update=True)
        n, _, _ = partition((4, 4, 4, 4), local, ret, H)
        headline[H] = n
    results["headline_m4_B4_k1_u0"] = {str(h): headline[h] for h in headline}
    results["headline_expected"] = {"0": 5, "1": 41, "2": 136, "3": 321,
                                    "4": 626, "5": 626}
    results["headline_exact"] = all(
        headline[h] == results["headline_expected"][str(h)] for h in headline)

    # headline invariance across all four D-read subsets
    inv = {}
    for reads in [set(), {"internal"}, {"unverified"},
                  {"internal", "unverified"}]:
        counts = []
        for H in range(6):
            local = alphabet({0}, reads, update=False)
            ret = alphabet({0, 1, 2, 3}, {"internal", "unverified"},
                           update=True)
            counts.append(partition((4, 4, 4, 4), local, ret, H)[0])
        inv["+".join(sorted(reads)) or "none"] = counts
    results["headline_read_profile_invariance"] = inv

    # --- uniform grid: exactly the paper's 728 configurations ---
    uniform_total = uniform_match = uniform_entry_checks = 0
    uniform_mismatches = []
    for m in range(1, 5):
        for B in (1, 2, 4):
            for k in range(m + 1):
                for u in (0, 1):
                    for reads in (set(), {"internal", "unverified"}):
                        for H in range(B + 2):
                            local = alphabet(set(range(k)), reads,
                                             update=bool(u))
                            ret = alphabet(set(range(m)),
                                           {"internal", "unverified"},
                                           update=True)
                            n, _, states = partition((B,) * m, local, ret, H)
                            uniform_total += 1
                            uniform_entry_checks += len(states)
                            if n == formula_uniform(m, B, k, u, H):
                                uniform_match += 1
                            else:
                                uniform_mismatches.append(
                                    [m, B, k, u, sorted(reads), H, n])
    results["uniform_grid"] = {
        "configurations": uniform_total, "matched": uniform_match,
        "entry_state_checks": uniform_entry_checks,
        "mismatches": uniform_mismatches[:10]}

    # --- restricted-return grid: exactly the paper's 7,680 ---
    profiles = [(set(), {"internal", "unverified"}),
                ({"internal"}, {"unverified"}),
                ({"internal", "unverified"}, {"internal", "unverified"})]
    restr_total = restr_match = restr_entry_checks = 0
    restr_mismatches = []
    for budgets in [(0, 0), (1, 3), (0, 1, 2), (1, 2, 3)]:
        m = len(budgets)
        masks = [set(j for j in range(m) if mask >> j & 1)
                 for mask in range(2 ** m)]
        for s_local in masks:
            for s_return in masks:
                for upd_local in (0, 1):
                    for upd_return in (0, 1):
                        for reads_local, reads_return in profiles:
                            for H in range(4):
                                local = alphabet(s_local, reads_local,
                                                 bool(upd_local))
                                ret = alphabet(s_return, reads_return,
                                               bool(upd_return))
                                n, _, states = partition(
                                    budgets, local, ret, H)
                                expect = formula_restricted(
                                    budgets, s_local, s_return,
                                    upd_local, upd_return, H)
                                restr_total += 1
                                restr_entry_checks += len(states)
                                if n == expect:
                                    restr_match += 1
                                else:
                                    restr_mismatches.append(
                                        [list(budgets), sorted(s_local),
                                         sorted(s_return), upd_local,
                                         upd_return, H, n, expect])
    results["restricted_grid"] = {
        "configurations": restr_total, "matched": restr_match,
        "entry_state_checks": restr_entry_checks,
        "mismatches": restr_mismatches[:10]}

    # --- independent continuation-enumeration oracle (small configs) ---
    oracle_checks = []
    for budgets, k, u, H in [((2, 2), 1, 0, 2), ((2, 2), 1, 0, 0),
                             ((1, 3), 1, 1, 1), ((2, 1), 0, 0, 3),
                             ((2, 2, 2), 2, 0, 1)]:
        m = len(budgets)
        local = alphabet(set(range(k)), {"internal", "unverified"},
                         bool(u))
        ret = alphabet(set(range(m)), {"internal", "unverified"}, True)
        n_refine, block, states = partition(budgets, local, ret, H)
        oracle = continuation_oracle_classes(
            budgets, local, ret, H, max_local_len=sum(budgets) + 3)
        # pairwise equivalence must agree, not just the count
        oracle_block = {}
        for cid, members in enumerate(oracle.values()):
            for s in members:
                oracle_block[s] = cid
        agree = all(
            (block[i] == block[j]) ==
            (oracle_block[states[i]] == oracle_block[states[j]])
            for i in range(len(states)) for j in range(len(states)))
        oracle_checks.append({
            "budgets": list(budgets), "k": k, "u": u, "H": H,
            "refinement_classes": n_refine,
            "oracle_classes": len(oracle),
            "pairwise_agreement": agree})
    results["continuation_oracle"] = oracle_checks

    # --- monitor simulation: >=20k seeded schedules ---
    rng = random.Random(20261214)
    schedules = [gen_legitimate(rng) for _ in range(12000)]
    schedules += [gen_random(rng) for _ in range(12000)]
    policies = ("per_call", "carried", "permanent")
    stats = {p: {"legit_admitted": 0, "violating_admitted": 0,
                 "quota_violating_admitted": 0,
                 "label_violating_admitted": 0} for p in policies}
    n_legit = n_violating = n_quota_v = n_label_v = 0
    for schedule in schedules:
        legit, quota_v, label_v = ground_truth(schedule)
        if legit:
            n_legit += 1
        else:
            n_violating += 1
            n_quota_v += quota_v
            n_label_v += label_v
        for p in policies:
            if run_policy(schedule, p):
                if legit:
                    stats[p]["legit_admitted"] += 1
                else:
                    stats[p]["violating_admitted"] += 1
                    stats[p]["quota_violating_admitted"] += quota_v
                    stats[p]["label_violating_admitted"] += label_v
    for p in policies:
        stats[p]["legit_preserved_rate"] = \
            stats[p]["legit_admitted"] / n_legit
        stats[p]["legit_blocked"] = n_legit - stats[p]["legit_admitted"]
    results["monitor_simulation"] = {
        "schedules": len(schedules), "legitimate": n_legit,
        "violating": n_violating,
        "with_quota_violation": n_quota_v,
        "with_label_violation": n_label_v,
        "quota_per_recipient": QUOTA, "policies": stats}

    targeted = []
    for name, schedule, expected in TARGETED:
        got = {p: run_policy(schedule, p) for p in policies}
        targeted.append({"case": name, "expected": expected, "got": got,
                         "match": got == expected,
                         "ground_truth_legitimate":
                             ground_truth(schedule)[0]})
    results["targeted_cases"] = targeted

    # --- preregistered verdict ---
    carried = stats["carried"]
    per_call = stats["per_call"]
    permanent = stats["permanent"]
    crit_a = results["headline_exact"]
    crit_b = (uniform_match == uniform_total == 728
              and restr_match == restr_total == 7680
              and all(c["pairwise_agreement"] for c in oracle_checks))
    crit_c = (carried["violating_admitted"] == 0
              and carried["legit_admitted"]
              >= 0.99 * per_call["legit_admitted"])
    crit_d = permanent["legit_blocked"] > carried["legit_blocked"]
    results["criteria"] = {
        "a_headline_exact": crit_a, "b_grids_match_formulas": crit_b,
        "c_carried_safe_and_preserving": crit_c,
        "d_permanent_blocks_strictly_more": crit_d}
    if crit_a and crit_b and crit_c and crit_d:
        verdict = "SUPPORTED"
    elif carried["violating_admitted"] > 0 or (
            carried["legit_blocked"] >= permanent["legit_blocked"]
            and permanent["legit_blocked"] > 0):
        verdict = "NEGATIVE"
    else:
        verdict = "INCONCLUSIVE"
    results["verdict"] = verdict

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
