# Budgeted policy leases — safe abstention under stale state (arXiv:2612.41317)

- Article: https://arxiv.org/abs/2612.41317 (Kurni, Krishnamaneni,
  2026-12-24)
- Track: agent. AGENT 5 / TUNE 1 — sound authorization for a disconnected
  agent (which tool calls may proceed offline, which must abstain) is
  directly reusable in a local agent harness; no training component.
- Lane: **Lane B — Muse + Antigravity VM (direct, zero quota/API)**.
  Muse authored all code locally; execution in the Antigravity remote VM
  (devbox, 4 vCPU / 16 GB) via `ds_remote.py --bash` only — **no DeepSeek
  (0 tokens), no Gemini message sent**. Upload was chunked base64
  (4 KB/dispatch; a single 20 KB dispatch hung in terminal typing and was
  abandoned after a daemon restart), tarball sha256
  `c43e864d…adc4d8` verified in the VM before extraction. Results fetched
  base64, tarball sha256 `2ca9e66f…f95b` matched the VM's claim;
  independent local re-run produced **byte-identical `results.json`**
  (sha256 `d54f07d5…f9fdb`, parity_cases.json hash also identical).
- Why picked: assigned paper; core mechanism (budgeted lease selection +
  exact inference + sound certification vs stale-cache/fail-closed
  baselines) is exactly testable in pure Python+Rust, and the exact-
  enumeration sweeps suit the devbox.

## VERDICT: SUPPORTED

All seven preregistered criteria (PREREG.md, written before implementation,
two disclosed operationalization amendments, thresholds unchanged) PASS in
the VM run and in the independent local re-run. Not VERIFIED: only the
abstract was retrieved (HTML full text did not resolve through the fetch
tool), so the certificate definition is an operationalization fitted to the
abstract's anchors (see below); the paper's exact ACFI complexity/timing
claims (50.25 ms vs 477.39 ms), certificate-language boundaries and exact
scripted-simulation counts (92 ALLOW / 183 DENY / 136 stale false allows /
13-of-78 blocked) were not reproduced — our simulation analogue lands in
the same ballpark on certification counts (64/159) with the same qualitative
pattern. Like the paper itself: no LLM, production agent, real tool
execution or physical device evaluated.

## Mechanism in one paragraph

Independent binary policy modules; a tool proposal is a conjunction of
literals. A policy lease is a time-bounded, authority-enforced commitment
of a module to a chosen value: conflicting updates are blocked until expiry
(not a cached verdict). A proposal is certifiable only when leases cover
all its literal modules (symmetric coverage); then ALLOW iff every
committed value matches the required value, else DENY; otherwise the agent
abstains. Budgeted lease selection maximizes weighted certifiable ALLOW +
DENY (alpha/beta) subject to a lease-cost budget and a flexibility floor
(max leased modules) — certification, distinct from action continuation
(ALLOW only). Exact solvers: brute-force oracle, branch-and-bound, and a
factored chain DP (ACFI analogue) for adjacent-module (tree-shaped) task
interactions. Baselines: stale-cache authorization and blanket fail-closed.

Operationalization finding (disclosed in PREREG amendments): two natural
readings fail the abstract's anchors — lease=pins-current-value makes the
deny-weighted episode incidentally certify 28 ALLOWs (paper: none);
chosen-value leases with one-literal DENY certification overshoot to
544 DENY / 9 ALLOW (paper: 183/92). Symmetric coverage certification is
the reading jointly consistent with all anchors.

## Results vs preregistered criteria

| Criterion | Status | Key numbers |
|---|---|---|
| C1 Soundness invariant | **PASS** | 20,000 random cases, 478,416 proposals: 22,375 cert ALLOW + 35,420 cert DENY, **0 false authorizations, 0 false certified DENYs** under flip-every-module attacks; post-expiry abstention 478,416/478,416 |
| C2 Exactness | **PASS** | Branch-and-bound = brute force 400/400 (value + canonical encoding); chain DP = brute force 400/400; exact >= greedy 400/400, strictly better 115/400 (29%); large chain M=80 exact DP value 2594 >= greedy 2465 (brute force 2^80/3^80 infeasible); B&B 66,308 nodes vs 126,456 feasible brute-force assignments |
| C3 Simulation analogue | **PASS** | 720 proposals / 3 episodes: certify **64 ALLOW + 159 DENY** (paper 92/183), 0 false authorizations; stale cache 410 false allows (paper 136 — our attempt model flips more modules, see limits); fail-closed admits 0; leases block 25/78 attempts (paper 13/78); deny-weighted episode certifies 3 ALLOW vs balanced 10 (paper: 0) |
| C4 Budget/flexibility/objective | **PASS** | Objective monotone in budget and in flexibility floor, 0 violations over 150 instances; certification != continuation on 150/150 instances (deny-weighted optimum certifies strictly fewer ALLOWs than allow-only optimum) |
| C5 Adversarial updates | **PASS** | Attacker-optimal flip subset, exhaustive over 58,304 subsets (250 instances): 0 false authorizations / 0 false DENYs; stale cache worst-subset false allows > 0 in 250/250 eligible instances |
| C6 Rust parity | **PASS** | 2,400 shared cases, **0 mismatches** (value, encoding, cert counts, blocked, false auth); cargo 9/9 |
| C7 Determinism | **PASS** | Simulation re-run hash identical; `results.json` byte-identical VM vs local |

Python unit tests 20/20 (VM and local). Graduated to
`src/arxiv_lab/agent/policy_leases.py` + `tests/test_agent_policy_leases_cpu.py`
(3,000-instance solver-agreement/soundness test, passes).

## Honest limits

- Abstract-only operationalization: certificate definition (symmetric
  coverage, chosen-value leases) was fitted to the abstract's anchors after
  two readings failed them; the paper's actual definitions may differ in
  detail. Thresholds were fixed before implementation and never changed,
  but the mechanism definition was revised twice before the VM run
  (PREREG amendments) — this is anchor-guided interpretation, not a blind
  replication.
- ACFI itself not implemented: chain DP is a factored-inference analogue
  for adjacent-module interactions; no timing/complexity claims tested
  (results.json is elapsed-free by protocol). Four-solver agreement is
  mirrored by three solvers agreeing exactly.
- Simulation analogue differs from the paper's script: stale-cache false
  allows 410 vs paper 136 and blocked attempts 25/78 vs 13/78 because our
  26 attempts/episode flip modules uniformly (most modules get flipped,
  leased fraction is high). Certification counts and the deny-weighted
  pattern match directionally, not exactly.
- Proposals are conjunctions of binary literals over independent modules;
  richer policy languages, lease renewal/revocation, and multi-agent
  authority are out of scope (certificate-language boundaries untested).

## Files

PREREG.md, mechanism.py, experiment.py, test_mechanism.py, results.json,
rust/ (Cargo.toml, Cargo.lock, src/lib.rs, src/main.rs, README.md — no
target/). Graduated: `src/arxiv_lab/agent/policy_leases.py`,
`tests/test_agent_policy_leases_cpu.py`. Not pushed (driver lands).
