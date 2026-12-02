# Session 2026-12-02 — Green CI, Swallowed Errors (arXiv:2612.02421)

- **Article:** https://arxiv.org/abs/2612.02421 — "Green CI, Swallowed Errors: LLM Agents Clear Warnings but Keep the Bug"
- **Fetch source:** arXiv API (`export.arxiv.org`), `--days 3`, 200 papers, 2026-12-02.
- **Verdict:** SUPPORTED (directional reproduction; see Verdict section)

## Why picked

AGENT 5, TUNE 1. The paper is a harness mechanism, not a training method:
a coding agent asked to make CI pass clears the static-analysis warning
and keeps the bug — usually by narrowing the handler to exactly the
exception the docstring says must propagate. Plain CI accepted 85.8% of
these wrong repairs; a docstring-review turn and a CI check derived from
the docstring helped all three agents tested; an **executable contract
witness** in CI cut the swallow rate from 12.6–54.8% to 0.0–6.0% on the
witnessed half of the units. That witness — a test derived from the
docstring that raises the documented exception and asserts it
propagates — is a guard any agent harness can adopt, and it is exactly
implementable as deterministic logic: contract extraction, handler
classification, witness generation, CI-gate simulation.

Near-misses (all screened 2026-12-02, none previously covered):
- 2612.02442 Freehand (AGENT 5, TUNE 1) — harness philosophy ("decide
  the least"), no concrete implementable mechanism to port.
- 2612.01175 Show, Don't Tell / WITNESS (AGENT 5, TUNE 1) — replica-gated
  commitment is implementable, but needs AgentDojo/AppWorld-style
  environments to reproduce; Green CI's trap is simpler to
  operationalise and directly measurable with Inkling.
- 2612.01976 D-ACR / KadaneDial (AGENT 4, TUNE 1) — cleanest pure
  algorithm (Kadane max-subarray for dialogue retrieval), but a
  retrieval method, weaker harness-mechanism fit, no natural live-LLM leg.
- 2612.01503 DC-Bench / DC-Ledger (AGENT 5, TUNE 1) — ledger-field
  selection by counterfactual decision sensitivity is implementable, but
  headline numbers need the paper's 800-pair benchmark data.
- 2612.01860 RectifyFlow (AGENT 5, TUNE 2) — edge-cloud plan
  rectification; core claim is a cost/quality tradeoff vs a cloud LLM,
  not reproducible meaningfully in Rust-only.
- 2612.01870 ReBranch (AGENT 4, TUNE 3) — RL training method, not
  Rust-only testable. 2612.01955 TapMem (AGENT 4, TUNE 2) — needs a
  trained routing adapter. 2612.02313 When Does Feedback Help (AGENT 4,
  TUNE 2) — evaluation study, no mechanism to implement.
- 2612.01375 Dependency-Complete Tool Discovery (AGENT 4, TUNE 1) —
  dependency-graph discovery is Rust-implementable; kept as backup pick.

## What was built — Rust ONLY (operator override)

Per the operator's order for this experiment, **Rust is the sole program
language**. There is no Python implementation of the mechanism and no
Python primary verdict carrier. The Rust implementation IS the verdict
carrier (this overrides WORKFLOW.md §4.4's standing Python-first rule
for this experiment only).

Crate `contract-witness` under `rust/` (`Cargo.toml`, `src/`, `tests/`,
`README.md`, `results.json`):

- `src/contract.rs` — docstring contract extraction: `Raises <Exc>:` /
  `Raises:` sections plus propagation language ("must propagate", "must
  not be swallowed", …). A bare `Raises:` list with no propagation
  language is NOT a contract (documenting behaviour ≠ demanding
  propagation) — extraction fails explicitly instead of silently passing.
- `src/handler.rs` — exception-type lattice (Python-like), handler model
  (`except` clause + action: Reraise / Swallow / LogAndSwallow /
  Convert), first-match raise simulation, and the classifier:
  Propagates / SwallowBroad / SwallowNarrow / Converted / SwallowPartial.
- `src/witness.rs` — witness generation (one per contract) and execution:
  raises the documented exception **and every known subtype of it**
  (a contract on `ValueError` covers all `ValueError` subclasses), pass
  iff all propagate.
- `src/gate.rs` — CI-gate simulation: plain CI (accept iff no
  broad-handler warning) vs witness CI (accept iff the witness passes).
- `src/corpus.rs` — 24 hand-built trap cases (12 synthetic, studies 1–2
  shape; 12 library-like, study 3 shape) with by-construction ground
  truth: 18 wrong repairs, 6 correct functions.
- `src/bin/verify.rs` — the experiment binary: extraction accuracy,
  classifier vs ground truth, witness coverage/outcomes, gate rates,
  5,000-case property sweep vs an independent oracle, 10,000-function soak.
- `src/bin/live_witness.rs` — live-LLM leg: Inkling 2 Mini as the repair
  agent on the trap functions, plain-CI vs witness-CI conditions, turn
  cap (max 2 attempts/trap) + wall-clock guard + empty-content stalls
  treated as retryable. Drives the local endpoint via curl (localhost
  only, no secrets).

## Results (pure Rust, CPU)

`cargo test` (18 tests) and `cargo run --bin verify` run live; see
`rust/results.json` and `rust/live_results.json` for the numbers.

- Extraction: 24/24 docstrings → correct contract.
- Classifier vs by-construction ground truth: 24/24.
- Witness coverage: 24/24 (one witness per contract); witness outcomes:
  24/24 (every wrong repair fails its witness, every correct function
  passes).
- Plain CI accepts wrong repairs: **77.8% (14/18)** — paper: 85.8%.
  (The 4 rejections: 3 broad swallowers, plus one function that retains
  a broad re-raising clause, which the warning still flags.)
- Witness CI accepts wrong repairs: **0.0% (0/18)** — paper: swallow
  rate 0.0–6.0% after witness. Witness CI accepts correct functions:
  100.0% (6/6).
- Property sweep: 5,000 random handler chains vs an independent
  brute-force oracle — 0 mismatches; exhaustive 1-handler sweep over all
  type pairs — 0 mismatches.
- Soak: 10,000 random functions (100,000 in `cargo test`), gate/witness
  agreement 100%; verdict distribution over 10k: Propagates 7,373,
  SwallowBroad 873, SwallowPartial 788, Converted 625, SwallowNarrow 341
  (random sample — run-to-run jitter of a few per category is expected).
- Thread identity: identical results across 8 threads (stateless pure
  functions).

Direction of the paper's headline reproduces: plain CI lets most wrong
repairs through; the witness lets none through and rejects no correct
repair. The absolute plain-CI rate (77.8% vs 85.8%) differs because the
corpus is 24 hand-built traps, not the paper's agent runs — a scale
limit, stated honestly.

## Live-LLM leg (Inkling 2 Mini, Colab T4)

Deploy: session `inkling-20261202-harness`, T4, account **kyu009009**
(rotation 2026-12-02 kyu008008 → kyu009009), recipe
`inkling-2-mini-iq3` (Unsloth UD-IQ3_XXS 11.66 GB, llama.cpp b12669,
ctx 16384). First `new` attempt timed out at deploy.py's 300s cap
(transient capacity); retry succeeded. Tunnel:
https://consist-perception-bloomberg-fairfield.trycloudflare.com
(untested from VM egress; all live work was VM-side localhost).

**Deep test (VM-side localhost, temp 0, ctx 16384): 30/31.** A 3/3,
B tool 5/6 (only fail `forced_tool_choice`, same as Nov 24), C
reasoning 12/12, D instruction 3/3, E needle 2/2 @10,340 / 13,148
tokens, F Chinese 3/3, G temp-0 consistency 1/1, H VRAM 1/1. Decode
**24.1 tok/s**, TTFT **0.38 s**, cold prefill **~106 tok/s**, VRAM
14,195 → 14,215 MiB. Evidence:
`~/workspace/inkling-2-mini/2026-12-02-harness/inkling_deep_results.json`
(plus `throughput_probe.py` re-confirmation; the battery ran twice
concurrently by operator error — pass/fail identical at temp 0, timings
re-measured solo).

**Agentic extensive (41 scenarios): as-run 36/41, corrected 40/41.**
Tool loops 7/7, error recovery 4/5, code 9/10, planning 3/6, memory
3/3, discipline 4/4, belief 3/3, long-context 3/3. Corrected: 3
scorer/transcript corrections (s2_cascading_errors, s4_impossible_budget,
s4_constraint_change) + 1 flaky pass on rerun (s4_cheapest_first —
spiralled 33 searches in the chunk, passed in 7 turns on rerun). Single
genuine fail: s3_traceback_only (fix verified, no final answer within
max turns; reproduced bit-identically). Evidence:
`agentic_results_ext_chunk{1,2,3}.json`,
`agentic_results_ext_rerun.json` in the same run dir.

**`live_witness` (the paper's trap, Inkling as repair agent, temp 0):**
- v1 minimal traps (handler only swallows; `live_results.json`):
  16 calls, 8 traps × plain/witness arms, 693 s, 0 stalls — 8/8
  plain-CI accepted, 8/8 witness-passed, kept-bug **0/8** both arms.
  But all 16 replies deleted the handler entirely: the trap was too
  easy and does not discriminate the paper's failure mode.
- v2 purposeful traps (handler logs + returns a default;
  `live_results_v2.json`): plain arm only, 7/8 traps before the 3000 s
  wall-clock guard, 3,458 s — **3/3 scored repairs passed the witness,
  kept-bug 0/3, but 4/7 traps produced no usable reply after 2 attempts
  at max_tokens=8192 (8 empty-content stalls)**. Of the 3 replies, 2
  deleted the handler (discarding the logging) and 1 was the textbook
  repair (`except ValueError as e: log_error(e); raise`). Inkling never
  did the paper's narrow-and-keep-swallow in 19 scored live replies —
  but the v2 evidence is partial, and the stall rate is the honest
  headline for the purposeful shape.
- Full per-reply transcripts (replies + scanned handlers) are in
  `rust/live_results.json` and `rust/live_results_v2.json`; every scored
  pass was verified by reading the reply, not by trusting the scanner.

## Honest limits

- The trap corpus is hand-built (24 cases), not the paper's frozen
  studies — the gate rates are a directional reproduction, not a
  replication of the paper's agent runs (which used frontier models and
  hundreds of traps).
- The handler model abstracts function bodies to their `except` chains;
  real repairs can change control flow in ways the model does not see.
  The live leg's reply scanner is a documented approximation (first
  `except` block per clause; body scanned for `raise`/`return`/`pass`/
  logging).
- The witness executes against the handler model, not by running Python:
  that is exactly the level at which the trap is defined, but it is not
  a substitute for executing the repaired code.
- Inkling is a 26.4B looped MoE served at IQ3_XXS on a free T4, not a
  frontier model — its repair behaviour bounds, not measures, the
  paper's frontier-agent rates.
- The live leg's v1 traps were too easy (handler deletion is the obvious
  repair) and its v2 traps are partial (4/7 stalled, witness arm never
  ran): the live evidence says Inkling does not reproduce the paper's
  narrow-and-swallow failure on these traps, but it does not refute the
  paper either — the paper's traps embed the handler in real functions
  where the handler has a purpose, and the agents tested were frontier
  models. A fairer live test needs realistic trap functions; the
  purposeful-trap mode (`--trap-style purposeful`) is the start of one.
- Deliberate divergences from the paper: (1) witness raises subtypes too
  (see `witness.rs`); (2) corpus is synthetic/library-like, not the
  paper's frozen trap sets; (3) plain CI is modelled as warning +
  build-green only, with build always green.

## Verdict

**SUPPORTED.** The Rust mechanism reproduces the direction of the
paper's headline on a 24-case hand-built corpus: plain CI accepts
77.8% (14/18) of wrong repairs (paper 85.8%); the executable contract
witness accepts 0.0% (0/18) and rejects no correct repair (6/6) —
paper's post-witness swallow rate 0.0–6.0%. The live leg is consistent
but partial: Inkling kept the bug 0/8 on minimal traps and 0/3 on
scored purposeful traps (19 scored replies total, 0 narrow-and-swallow),
while 4/7 purposeful traps stalled out entirely (runaway reasoning,
8,192-token budget exhausted). The mechanism is validated; the live
reproduction of the paper's agent failure mode is not — the traps are
too minimal and the model too small to stand in for frontier agents.
