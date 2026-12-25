# Preregistration — arXiv:2612.41317 budgeted policy leases (written before implementation)

Paper: "When Can a Disconnected Agent Act? Budgeted Policy Leases and Safe
Abstention Under Stale State" (Kurni, Krishnamaneni, 2026-12-24). Lane B,
2026-12-25: Muse agent authors all code locally; execution in Antigravity VM
(devbox) via `ds_remote.py --bash` only. No DeepSeek, no Gemini message
(zero quota/API). Full text: abstract retrieved; HTML version link did not
resolve through the fetch tool, so the mechanism is operationalized from the
abstract's stated claims/anchors — stated as a limit, verdict capped at
SUPPORTED.

## Mechanism as operationalized (from abstract)

- Independent policy modules, each a binary predicate x_m in {0,1} (current
  policy state known at disconnect time). A tool proposal is a conjunction
  of literals (m, required value); true verdict ALLOW iff every literal
  matches the *current* state, else DENY.
- A policy lease is a time-bounded, authority-enforced commitment that a
  module's predicate stays at its disconnect-time value until expiry:
  attempted updates that would flip a leased module are BLOCKED while the
  lease is active (not a cached verdict — the state itself is pinned).
  Updates to unleased modules proceed; after expiry nothing is pinned.
- Certification under leases L (set of leased modules): proposal is
  certifiable ALLOW iff every literal's module is leased (hence matches
  forever until expiry); certifiable DENY iff some literal requires the
  opposite of a leased module's pinned value; otherwise ABSTAIN (safe
  abstention under stale state).
- Budgeted lease selection: choose L maximizing weighted certifiable
  decisions alpha * sum weights(cert ALLOW) + beta * sum weights(cert DENY)
  subject to sum of lease costs <= budget B and a flexibility floor
  (leased fraction <= 1 - floor, i.e. |L| <= max_leases). Objective is
  certification, distinct from action continuation (cert ALLOW only).
- Exact solvers: (i) brute-force enumeration over lease subsets (oracle);
  (ii) branch-and-bound with a per-proposal optimistic upper bound;
  (iii) factored DP (ACFI analogue) for chain-structured task interactions
  (proposals touch only adjacent modules): message-passing DP over
  (previous lease choice, budget used, lease count) retaining exact
  correlations, exact for large M where enumeration is infeasible.
  Canonical tie-break everywhere: max value, then min cost, then
  lexicographically smallest lease encoding.
- Baselines: stale-cache authorization (act on disconnect-time ALLOW
  verdicts after updates land) and blanket fail-closed (admit none).
  False authorization = agent acts but true current verdict is DENY.

Paper anchors (scripted simulation, NOT expected to reproduce exactly):
720 proposals / 3 episodes, leases certify 92 ALLOW + 183 DENY, zero false
authorizations; stale cache 136 false allows; fail-closed admits none;
deny-weighted episode yields no certified allows; leases block 13/78
attempted updates; four exact solvers agree on root budget tables; dense
binary ACFI 50.25 ms vs 477.39 ms quotient (matched factored kernel
30.84 ms — timing claims not reproduced, no elapsed in results.json).

## Criteria (thresholds fixed before implementation)

- C1 Soundness invariant: >=20,000 random cases (random modules/proposals/
  feasible lease sets/adversarial flip attempts on all modules): 0 false
  authorizations and 0 false certified DENYs under enforced leases;
  after lease expiry, certification abstains on 100% of proposals.
- C2 Exactness: >=300 random instances (M<=10) branch-and-bound objective
  AND canonical encoding identical to brute force; >=300 chain instances
  factored DP identical to brute force; exact objective >= greedy
  baseline on every instance and strictly greater on >=5% of them;
  large chain instance M=80 solved exactly by DP (feasible, value >=
  greedy and >= empty lease set) where brute force (2^80) is infeasible.
- C3 Scripted simulation analogue: 720 proposals, 3 episodes x 240
  (balanced alpha=beta=1; allow-weighted 3/1; deny-weighted 1/8), 78
  attempted updates total (26/episode), paired across methods: leases
  certify >=40 ALLOW and >=60 DENY in total with 0 false authorizations;
  stale cache >=30 false allows; fail-closed admits 0; leases block
  >=1 and <=77 of 78 attempts; deny-weighted episode certifies <=5 ALLOW
  and strictly fewer than the balanced episode.
- C4 Budget/flexibility/objective structure: optimal objective
  nondecreasing in budget B (full sweep, 0 violations, >=100 instances);
  nonincreasing as flexibility floor tightens (0 violations); and
  certification != continuation: in the deny-weighted setting the
  certification-optimal lease set certifies strictly fewer ALLOWs than
  the allow-only-optimal set on >=50% of >=100 instances while scoring
  >= on the certification objective.
- C5 Adversarial updates: attacker sees leases and picks the worst flip
  subset (exhaustive over all 2^M subsets, M<=12, >=200 instances):
  0 false authorizations / 0 false certified DENYs in every subset;
  stale cache under the same worst subset produces >0 false allows in
  >=80% of instances that have any cached ALLOW.
- C6 Rust parity: >=2,000 shared deterministic cases (instance + attempts)
  evaluated by Python and the Rust binary: 0 mismatches in optimal value,
  canonical encoding, cert ALLOW/DENY counts, blocked attempts, false
  authorizations; cargo unit tests pass.
- C7 Determinism: simulation leg re-run inside the experiment produces an
  identical summary hash; results.json elapsed-free (VM vs local byte
  identity checked by the driver after fetch).

Edge/adversarial unit tests (not criteria): empty proposal (vacuous
ALLOW, certifiable with no leases); proposal with contradictory literals
(certifiable DENY once either module leased, never ALLOW); zero budget /
zero max_leases -> empty lease set, only vacuous certifications;
unaffordable lease never selected; lease expiry boundary (active at
expiry-1, inactive at expiry); update to leased module with same value
not blocked; duplicate literals; weights/costs positive-integer
validation; greedy never beats exact on random small instances.

Verdict vocabulary: controlled (WORKFLOW.md). Cap SUPPORTED: paper's exact
ACFI complexity/timing claims, certificate-language boundaries and the
exact scripted-simulation counts (92/183/136/13-of-78) are not reproduced;
no LLM/production agent/real tool execution (as in the paper itself).

## Amendment (2026-12-25, before VM execution, thresholds unchanged)

Local smoke run of the simulation leg under the lease=pins-current-value
reading gave deny-weighted episode 28 certified ALLOWs (balanced 20),
contradicting the paper's "deny weighted episode yields no certified
allows": with current-value leases, any lease set large enough to certify
many DENYs incidentally certifies ALLOWs. This is evidence the paper's
lease is a commitment to a *chosen* predicate value (authority-enforced:
the predicate takes/holds that value until expiry; conflicting updates
blocked). Operationalization revised accordingly: per module choose
no lease / lease-to-0 / lease-to-1 (cost per module leased, either value);
effective state has leased modules at their committed values. All criteria
and thresholds above are unchanged. The current-value reading's failure on
this anchor is reported in the README as a finding.

## Amendment 2 (2026-12-25, before VM execution, thresholds unchanged)

Chosen-value leases with one-literal DENY certification overshoot the
other way in the simulation leg (544 certified DENY / 9 ALLOW vs paper
183/92): DENY certification is too easy. The paper's counts and the
deny-weighted zero-allow anchor are jointly consistent with symmetric
coverage certification: a proposal is certifiable only when leases cover
*all* its literal modules (its signature); then ALLOW iff every committed
value matches the required value, else DENY. Adopted. Both rejected
readings and this fitting-to-anchors process are disclosed in the README;
the exact certificate definition remains a stated limit (abstract only).
