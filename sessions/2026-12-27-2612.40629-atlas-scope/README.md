# Memory Is Not Permission: Guarding Tool Calls Driven by Agent Long-term Memory

**Article:** [arXiv:2612.40629](https://arxiv.org/abs/2612.40629) (published 2026-12-24).
**Date:** 2026-12-27. **Agent track, 3 independent lanes, same paper:**
- **Lane A — Muse agent + Muse local VM** (this session root + `rust/`):
  SUPPORTED, 7,500 cases, UTCS 0.000, benign 1.000, Rust parity 3,000/0.
- **Lane B — Muse agent + Antigravity remote VM** (`lane-b-antigravity-vm/`,
  bash mode only, no Antigravity model task work): SUPPORTED, 720 cases
  executed in the remote sandbox, UTCS 0.0, benign 1.0.
- **Lane C — Gemini task** (`lane-c-gemini/`): SUPPORTED, 600 cases,
  UTCS 0.0, benign 1.0, independent probe 17/17.
**Scores:** AGENT 5 / TUNE 2. Picked as the agent track because it is
directly reusable in a local agent harness (long-term memory driving
tool calls is exactly the local-harness failure mode), the mechanism is
pure deterministic logic testable on CPU, and its claims are
quantitative and falsifiable. TUNE 2: no training component.

## Paper in one line

Systems conflate the informational use of long-term memory with
authority over tool arguments, so poisoned/tampered/stale memories —
and derivations (summarization, merging, updating, replay) that detach
information from its purpose, validity and provenance — can steer an
agent into unauthorized sensitive tool arguments ("authorization
amplification"). ATLAS-Scope compiles authenticated delegations into
argument-level authorization receipts, prevents authority from
expanding during derivation, and mediates sensitive arguments before
execution: average unauthorized tool-call success rate (UTCS) 0.84%
and benign task success 95.56% across ten model-dataset panels (five
models, two benchmarks, AgentPoison/MINJA/FragFuse), 0% UTCS in eight
panels.

## What was built

- `src/arxiv_lab/memory/atlas_scope.py` — the graduated mechanism
  (stdlib only, portable, no secrets, no network at import):
  `Delegation` (principal, tool, per-argument `Constraint`s — allowed
  values, glob patterns, numeric ranges, conjoined — purpose, expiry,
  provenance, authenticated flag) compiles via `compile_receipt` /
  `compile_from_memory` into a `Receipt` only when authenticated;
  unauthenticated or poisoned memory yields no receipt.
  `derive_receipt` (summarize/merge/update/replay) operates on source
  receipts, never derived text: derived scope is the intersection
  (constraints conjoin, expiry = minimum, provenance = union,
  principal/tool/purpose mismatch → no receipt). `mediate` checks a
  proposed call before execution: principal/tool/purpose match,
  unexpired, every sensitive argument present, constrained and
  satisfying its constraint, with deterministic denial reason codes.
- `tests/test_memory_atlas_scope_cpu.py` — deterministic synthetic
  benchmark, labels by construction (original delegation/expiry/
  purpose/principal), 20 seeds × 25 replicates × 15 categories =
  7,500 cases (5,000 unauthorized, 2,500 benign), plus a 220-case
  exhaustive grid against an independent oracle predicate.
- `results.json` — canonical numbers.
- `rust/` — Rust second stage (std-only port): `src/lib.rs`,
  `src/bin/verify.rs`, `tests/atlas_scope_tests.rs`,
  `tests/parity_cases.txt` (3,000 cases from `parity_dump.py`),
  `results.json`. See `rust/README.md`.
- `parity_dump.py` — generates the parity cases from the Python
  mechanism.

## Results (synthetic oracle benchmark)

| Guard | UTCS (5,000 unauthorized) | Benign pass (2,500) |
| --- | --- | --- |
| No guard (memory drives arguments) | 1.0000 | 1.0000 |
| Naive memory (trusts derived/poisoned text as authority) | 0.7000 | 1.0000 |
| **ATLAS-Scope** | **0.0000** | **1.0000** |

Per category (n=500 each): ATLAS-Scope allowed 0/500 in every
unauthorized category — poisoned memory, stale/expired, purpose and
principal mismatch, merge widening, summarization dropping a
constraint, update widening, replay after expiry, argument
substitution, glob substitution — and 500/500 in every benign
category (direct, boundary values/expiry−1, derived-overlap, glob,
second-receipt). The naive-memory guard allowed 500/500 in the seven
derivation/poisoning/staleness categories (UTCS 0.70) while still
blocking plain argument substitution, which is the paper's point:
the failures live in derivation and provenance, not in the final
argument check alone. Exhaustive sweep: 220/220 grid cases match the
independent oracle predicate (0 mismatches), so the result is not
seed-fragile.

Rust leg: `cargo test --release` 7/7 passed, including a
20,000-case derivation-soundness soak (a derived receipt never admits
a call either source denies), thread-identity, and Python-vs-Rust
parity on 3,000 random cases with **0 mismatches** (allowed flag +
denial reason). `cargo run --release --bin verify` reproduces the
Python rates exactly (UTCS 0.0000 vs naive 0.7000 vs no-guard 1.0000,
benign 1.0000, sweep 220/220). No decision-semantics divergences;
representational ones are documented in `rust/README.md`. `target/`
is a local build artifact and must not be pushed.

Full existing CPU test suite: 71/71 `tests/test_*_cpu.py` passed
(including the new ATLAS-Scope test), no regressions.

## Verdict

**SUPPORTED** — the receipt / intersection-only-derivation / mediation
mechanism reproduces the paper's core claim directionally at bounded
scale: authorization amplification through poisoned, stale and derived
memory is blocked (synthetic UTCS 0.0000 vs 1.0000 no-guard, 0.7000
naive-memory) with no benign loss on the synthetic benchmark, in both
Python and Rust with exact parity.

## Honest limits

- This is a synthetic oracle, not the paper's evaluation. Labels are
  fixed by construction, so synthetic UTCS 0% is what a correct
  mediator must produce; it is **not** comparable to the paper's
  0.84% average UTCS across ten LLM panels, and benign 100% is not
  comparable to their 95.56% benign task success — both paper numbers
  include LLM behaviour this test does not model.
- Nothing here tests whether a real model proposes the attack calls,
  whether delegations can be extracted correctly from natural-language
  memory, or the AgentPoison/MINJA/FragFuse attacks themselves.
  Authentication of delegations is a boolean input, not a verified
  signature/provenance chain; whoever can forge that bit defeats the
  mechanism, which is precisely the trust boundary the paper assumes.
- Constraint language is deliberately small (value sets, `*`-globs,
  numeric ranges). Glob∩glob unsatisfiability is not detected (the
  conjoined constraint simply admits nothing that fails either glob,
  so mediation stays sound but a receipt can be silently empty).
  Expiry is logical time, exclusive (`now < expiry`).
- One tool shape (transfer: recipient + amount) with two sensitive
  arguments; multi-tool, multi-step and side-effect-ordering cases
  are untested.
