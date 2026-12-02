# Run log — 2026-12-02 (harness-track experiment, Rust-only; operator override)

## Fetch
- Source: api (export.arxiv.org)
- Window: last 3 days; fetched 200 papers, all 2612.0xxxx (Dec 2); covered
  set 133 ids (local sessions + remote tree via gh-ai api); 0 of the 200
  overlapped covered ids (today's earlier sessions 2611.40416, 2611.41906
  are older submissions, not in this batch).

## Picks
| # | arXiv ID | Title | AGENT | TUNE | Track | Why picked (repo fit) |
|---|----------|-------|-------|------|-------|------------------------|
| 1 | 2612.02421 | Green CI, Swallowed Errors: LLM Agents Clear Warnings but Keep the Bug | 5 | 1 | agent (Rust-only) | Harness mechanism: executable contract witness in CI. Pure-Rust implementable (contract extraction, handler classification, witness generation, CI-gate simulation) + live-LLM leg on Inkling as repair agent. |

## Near-misses
| arXiv ID | Title | AGENT | TUNE | Why not picked |
|----------|-------|-------|------|----------------|
| 2612.02442 | Freehand: The Bitter Lesson Comes to Agent Harnesses | 5 | 1 | Harness philosophy ("decide the least"), no concrete implementable mechanism. |
| 2612.01175 | Show, Don't Tell: Making Execution Evidence a Prerequisite for Tool Use | 5 | 1 | Replica-gated commitment (WITNESS) is implementable but needs AgentDojo/AppWorld-style envs to reproduce. |
| 2612.01976 | D-ACR: Dialogue-Aware Context Retrieval for Long-Term Conversational Memory | 4 | 1 | Cleanest pure algorithm (KadaneDial), but retrieval-memory, weaker harness fit, no natural live-LLM leg. |
| 2612.01503 | DC-Bench: Does Agent Memory Keep What Decisions Depend On? | 5 | 1 | DC-Ledger implementable, but headline numbers need the paper's 800-pair benchmark data. |
| 2612.01860 | RectifyFlow: Plan Upfront, Rectify Selectively for Cost-Efficient Edge-Cloud Tool-Using Agents | 5 | 2 | Core claim is a cost/quality tradeoff vs a cloud LLM, not reproducible in Rust-only. |
| 2612.01870 | ReBranch: Self-Evolving Agents through Retrospective Branching | 4 | 3 | RL training method, not Rust-only testable. |
| 2612.01955 | TapMem: Transition-Aware Tokenized Procedural Memory | 4 | 2 | Needs a trained routing adapter. |
| 2612.02313 | When Does Feedback Help? Evaluating Feedback for Iterative Refinement in Coding Agents | 4 | 2 | Evaluation study, no mechanism to implement. |
| 2612.01375 | Dependency-Complete Tool Discovery for Enterprise AI Agents | 4 | 1 | Dependency-graph discovery is Rust-implementable; backup pick. |

## Agent track (Rust-only — operator override of WORKFLOW.md §4.4)
- Module: `sessions/2026-12-02-2612.02421-green-ci-swallowed-errors/rust/`
  (crate `contract-witness`; no Python implementation of the mechanism).
- `cargo test`: 18 integration tests + 6 live_witness unit tests, all pass.
- `verify` binary: extraction 24/24, classifier 24/24, witness coverage
  24/24, witness outcomes 24/24; property sweep 5,000 vs oracle, 0
  mismatches; exhaustive 1-handler sweep, 0 mismatches; soak 10,000
  functions (100,000 in cargo test), gate/witness agreement 100%.
- Key numbers: plain CI accepts wrong repairs 77.8% (14/18; paper 85.8%);
  witness CI accepts wrong repairs 0.0% (0/18; paper swallow rate after
  witness 0.0–6.0%); witness CI accepts correct functions 100% (6/6).
- Live leg (Inkling 2 Mini, see below): v1 minimal traps 0/8 kept-bug both
  arms (16/16 repairs deleted the pure-swallow handler — trap too easy,
  see limits); v2 purposeful traps partial (see Notes).
- Verdict: SUPPORTED (direction of the paper's headline reproduces on a
  24-case hand-built corpus; absolute plain-CI rate differs, scale limit).

## Inkling 2 Mini deploy + deep test (model-backed subject)
- GPU: session `inkling-20261202-harness`, T4, account kyu009009 (rotation
  file updated 2026-12-02 kyu008008 → kyu009009; next is cyc236ha).
  Recipe inkling-2-mini-iq3 (Unsloth UD-IQ3_XXS 11.66GB, llama.cpp b12669,
  ctx 16384). Tunnel https://consist-perception-bloomberg-fairfield.trycloudflare.com.
- Deploy incidents: first `new` attempt timed out at deploy.py's 300s cap
  (POST /tun/m/assign hung ~120s per attempt, 3 attempts — transient
  capacity); retry `new` succeeded (Session READY). deploy.py was resumed
  manually (resume_deploy.py) since the session already existed; its
  smoke step died on the wrapper's 30s exec cap + max_tokens=16 (empty
  content — reasoning trace eats the budget). Corrected smoke VM-side:
  "What is 2+2?" → '4', 45 completion tokens, 2.2s, VRAM 14,195 MiB.
- Deep test (VM-side localhost, temp 0, ctx 16384): 30/31 — A 3/3, B 5/6
  (forced_tool_choice fail, same as Nov 24), C 12/12, D 3/3, E 2/2
  (@10,340 / 13,148 tokens), F 3/3, G 1/1, H 1/1. Decode 24.1 tok/s,
  TTFT 0.38s, cold prefill ~106 tok/s (10,824 tokens, 102.2s), VRAM
  14,195 → 14,215 MiB. NOTE: the battery ran twice concurrently by
  operator error (exec_detach launched twice); pass/fail is deterministic
  at temp 0 and identical across both runs, but A-axis timings were
  re-measured solo (decode 24.1 / TTFT 0.38 re-confirmed exactly; solo
  prefill 4,055 tok/s is KV-cache-served, NOT cold — cold is 106 tok/s).
- Agentic ext (41 scenarios, 3 chunks + rerun): as-run 36/41, corrected
  40/41. Per axis as-run: tool loops 7/7, error recovery 4/5, code 9/10,
  planning 3/6, memory 3/3, discipline 4/4, belief 3/3, long-context 3/3.
  Corrected (+4): s2_cascading_errors (scorer false-negative, same as
  Nov 24), s4_impossible_budget (flagged + disclosed re-scope, same as
  Nov 24), s4_constraint_change (v2 re-test: model adapted $418→$343 and
  stated the change; scorer's expected2=418 counts the dropped Disney —
  same numbers as Nov 24's v2, recorded PASS by the same standard),
  s4_cheapest_first (FLAKY: chunk FAIL spiral 33 searches/max turns,
  rerun PASS 7 turns/20 searches — not a deterministic failure).
  Genuine fail (1): s3_traceback_only — fix verified (rerun rc 0,
  out '20') but max turns, no final answer; reproduced bit-identically
  on rerun (turns=10, calls=10, wall=39s).
  Note: s2_empty_then_cheapest PASSED today (9 turns, 33 calls, answered)
  — Nov 24's genuine spiral did not reproduce; the "cheapest" spiral
  moved to s4 and proved flaky, so loop termination on open-ended
  "cheapest" searches remains the standing weakness, framing-sensitive
  and nondeterministic at temp 0.

## Training track
- Not run (harness-track-only task; Inkling training is RED — do not train).

## Push
- arxiv-lab session: 17 files pushed via gh-ai file-write (README.md,
  RUNLOG.md, rust/Cargo.toml, rust/Cargo.lock, rust/README.md,
  rust/results.json, rust/live_results.json, rust/live_results_v2.json,
  rust/src/{lib,contract,handler,witness,gate,corpus}.rs,
  rust/src/bin/{verify,live_witness}.rs, rust/tests/integration.rs);
  blob-sha verified against the remote recursive tree API: 17/17.
  No target/, no binaries, no secrets (secrets-grep clean; only
  max_tokens/clean_token hits).
- colab-llm-deploy: addendum doc
  docs/inkling-2-mini-2026-12-02-harness-addendum.md (see Notes).

## Notes / blocked
- Live leg v2 (purposeful traps — handler logs + returns a default, so
  deletion is not the obvious move): partial; see session README for the
  numbers at push time. The purposeful prompt triggers runaway reasoning
  on some traps (full 8,192-token budget burned inside <think>, empty
  content, 2 attempts) — the known Inkling failure mode.
- Teardown: session `inkling-20261202-harness` to be undeployed after the
  live leg; registry file (contains a session token) is local-only in
  ~/workspace/inkling-2-mini/2026-12-02-harness/ and must NEVER be pushed.
- Rotation file: 2026-12-02 kyu009009 (written in the file's own format,
  no annotation).
