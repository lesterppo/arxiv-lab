# ProvMem authority-to-commit monitor (2612.31089)

- Paper: https://arxiv.org/abs/2612.31089 — ProvMem (Zheng et al.,
  submitted 17 Dec 2026), an application-layer authority-to-commit
  monitor for persistent-memory LLM agents.
- Track: agent. AGENT 5 / TUNE 1.
- Why picked: surfaced via Peter's Gemini session 2026-12-22, which
  claimed a verified implementation but could only export a patch.
  This session is an independent reimplementation from the arXiv
  abstract: the Gemini patch was not applied and its numbers were not
  trusted. The mechanism (exact issuer-key grants, canonical
  equivalence, version-bound confirmation, isolated executor recheck,
  provenance-reconstructing audit) is deterministic and directly
  reusable in a local agent harness. Repo fit: graduated to
  `src/arxiv_lab/agent/provmem.py` + `tests/test_provmem_cpu.py`.
  Naming note: invariant labels in the code/tests are ours; no
  invariant/theorem names are attributed to the paper, as only the
  abstract was verified.

## Paper claim (from the abstract)

The monitor verifies current evidence / reconstructs provenance via a
trusted resolver, checks exact issuer-key grants, and authorizes the
complete action (operation, target, payload, execution context). It
auto-executes only exact or canonically equivalent proposals; material
changes require fresh version-bound confirmation; an isolated executor
rechecks the typed authority certificate, snapshot, confirmation,
nonce and idempotency key in the PostgreSQL transaction recording the
outcome. Deterministic numbers: an earlier rewrite rule produced 2,100
authorized-but-proposal-incompatible commits vs 0 with canonical
rewriting + version-bound confirmation; post-hoc audit over 1,800
terminal-matched pairs (both IFC and ProvMem verify exact
action/context/snapshot/effect binding; only ProvMem reconstructs the
exact issuer grant + complete provenance closure); 670 benign
frozen-replay commits all carried the expected certificate;
confirmation binding 4,200 fault cases + 300 controls; 27/654 targeted
continuations parser-valid (LLM leg).

## What was built (bounded proxy, no LLM in the loop)

`provmem.py` (stdlib only): canonical payload normalization/equivalence
(whitespace, integer-valued numeric strings, set-like list order and
target case are not material; string-value case, bool-vs-int, any value
change are), exact issuer-key grant checking over
operation/target/payload/context, provenance closure against a trusted
resolver set (missing/stale/untrusted-resolver/cyclic evidence fails
closed; grant evidence must be inside the closure), material-change
detection requiring fresh confirmation bound to proposal digest +
version from a trusted confirmer, fail-closed unknown
operation/issuer, HMAC-SHA256 typed certificate, isolated executor
rechecking certificate MAC, action, snapshot, confirmation, nonce and
idempotency key against an in-memory ledger, post-hoc audit
reconstructing the exact grant + closure, an IFC-style artifact/audit
baseline (hashes of action/context/snapshot/effect only), and a buggy
unique-authority rewrite baseline (unique grant for the operation
rewrites and commits the authorized action even when
proposal-incompatible).

Disclosed substitutions: HMAC-SHA256 instead of the paper's signature
scheme; in-memory ledger instead of a PostgreSQL transaction; synthetic
tools/grants/evidence.

Preregistration (in `experiment.py`, fixed before first run; criteria
met as-is, no calibration change): VERIFIED = rewrite ProvMem
incompatible auto-commits 0/2100 with buggy baseline 2100/2100;
confirmation fault commits 0/4200 (14 classes × 300) and controls
300/300; audit ProvMem binding+grant+closure 1800/1800 with IFC binding
1800/1800 but grant = closure = 0/1800; benign expected-certificate
commits 670/670 with no double effect; fuzz ≥10,000 cases, 0 safety
violations. (SUPPORTED/PARTIAL/NEGATIVE bars are in the docstring.)

## Results (`experiment.py`, seed 20261222, ~2.9 s)

| suite | n | measured |
|---|---|---|
| rewrite ablation | 2,100 | buggy incompatible commits **2,100**; ProvMem incompatible auto-commits **0**; needs-confirmation 2,100 |
| confirmation binding faults | 4,200 (14×300) | fault commits **0** (every class 0/300) |
| confirmation controls | 300 | commits **300** |
| post-hoc audit pairs | 1,800 | ProvMem binding/grant/closure **1800/1800/1800**; IFC binding **1800**, grant **0**, closure **0** |
| benign frozen replay | 670 | commits **670**, expected certificate **670**, double effects **0** |
| randomized fuzz (ours) | 12,000 | violations **0**; auto 4,847, confirmed 1,166, needs-confirmation 1,946, denied 4,041, commits 6,013 |

Fault classes: missing confirmation, digest mismatch, version
mismatch, untrusted confirmer, confirmation for another proposal,
tampered payload/target/context/operation after confirmation, unknown
operation with confirmation, stale evidence with confirmation,
provenance gap with confirmation, certificate tamper, snapshot
mismatch.

CPU test (`tests/test_provmem_cpu.py`): all mechanism legs plus a
4,000-case randomized sweep (42 auto-executes, 0 violations), ~0.5 s.

## Verdict: VERIFIED

Every preregistered criterion met exactly at paper scale: 0 vs 2,100
incompatible commits, 0/4,200 confirmation-fault commits with 300/300
controls, 1800/1800 grant+closure reconstruction where the IFC
baseline reconstructs 0, 670/670 expected certificates, 0 fuzz
violations in 12,000 cases. Read with the limits below: these
deterministic suites enforce the properties by construction, so this
verifies the mechanism and its regression behaviour, not empirical
attack resistance.

## Honest limits

- No LLM tested: the 27/654 parser-valid targeted-continuation leg and
  any model behaviour (proposal generation, memory poisoning in the
  wild) are untested.
- No PostgreSQL: the executor ledger is in-memory and single-threaded;
  transactional atomicity, concurrency and crash recovery are not
  exercised. No public-key signatures: HMAC-SHA256 certificates assume
  a shared MAC key between monitor and executor.
- Synthetic tools, grants and evidence; canonicalization/materiality
  rules are ours (the abstract does not specify them), so equivalence
  edge cases may differ from the paper's.
- Deterministic suites enforce by construction: a pass shows the
  checks are wired as specified and fail closed on the enumerated
  faults, not that a real attacker/model cannot find unenumerated
  paths. The fuzz sweep covers our own mutation classes only.
- Only the abstract was verified; paper-internal naming, proofs and
  any numbers beyond the abstract are not assessed here.

## Rust second stage

`rust/` — zero-dependency port (own SHA-256/HMAC-SHA256, known-answer
tested), `verify` re-runs all suites plus a 20,000-case fuzz soak
(0 violations), 9 cargo tests, Python-vs-Rust parity 2,500 cases
(decision + proposal digest + certificate MAC), 0 mismatches. See
`rust/README.md`.
