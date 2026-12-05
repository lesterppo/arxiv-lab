# LongMemOS: Zero-LLM-Write Deterministic Long-Term Memory for Enterprise AI Agents

- **Article:** [arXiv:2612.04831](https://arxiv.org/abs/2612.04831) —
  "LongMemOS: Zero-LLM-Write Deterministic Long-Term Memory for Enterprise
  AI Agents"
- **Date:** 2026-12-05 · **Track:** agent · **Verdict: SUPPORTED**
- **Fetch source:** arXiv API (`export.arxiv.org`, 3 paged calls, 422 papers
  in the 3-day window; newest `2612.06322` published 2026-12-03T18:59:57Z —
  Saturday, no new announcement batch since the 2026-12-04 run screened this
  batch; this pick is that run's recorded AGENT-5 near-miss, reconsidered
  per protocol. RSS cross-check: 419 items, same batch.)

## Why picked (AGENT 5, TUNE 1)

A deterministic memory OS for long-horizon agents: zero-LLM, zero-embedding
write path (append-only store, 32 KiB UTF-8 chunks, monotonic seq, SHA-256
verification), conflict tracking via explicit **supersedes chains**, and
multi-path retrieval decoupled from writes. Directly reusable in a local
agent harness — every multi-session agent here re-derives "what is true
now vs what was true before" from raw transcripts. Repo fit: `arxiv-lab`
memory library (`src/arxiv_lab/memory/`) + agent-loop state keeping.
Paper numbers (frozen Rust binary, 10,957 evals: 95.40% LongMemEval-S,
92.40% LongMemEval-M, 92.86% LoCoMo Cat 1-4, USD 0 write-time model fee)
need the full suites and are not reproduced; the structural claim under
them is what was tested.

## What was built

- `src/arxiv_lab/memory/longmemos.py` — the mechanism (stdlib only):
  `AppendOnlyStore` (seq + SHA-256 hash chain + verify), `split_utf8_chunks`
  (32 KiB boundaries), `extract_fact` (deterministic, zero model calls),
  `LongMemOS` (supersedes chains, current/previous/provenance, lexical +
  graph retrieval paths), baselines `LexicalRAG` (top-1 / top-5 majority),
  `RollingSummary` (simulated LLM-write: 1 call/turn, extraction-drop eps,
  capacity eviction), `TruncatedContext` (last-40-turns), and the seeded
  synthetic world + benchmark (SplitMix64).
- `tests/test_memory_longmemos_cpu.py` — deterministic CPU test, ~30 s.
- `experiment.py` + `results.json` — base benchmark + sweeps.
- `rust/` — Rust second stage (`longmemos-rs`, std-only, own SHA-256):
  `verify`/`parity`/`soak` binary, 6 unit + 6 deep tests.

## Results (synthetic world, seed 20261205, 200 users × 240 turns)

12 entities × 8 attributes, fact turns with updates (45% of repeat-key
fact turns change the value), chatter distractors; 14,352 current-fact
queries (4,424 on updated keys), 4,424 previous-value queries, 4,848
abstention queries.

| system | current | updated keys | previous | stale (updated) | write model calls |
|---|---|---|---|---|---|
| **LongMemOS** | **1.000** | **1.000** | **1.000** | **0.000** | **0** |
| RAG top-1 lexical | 0.765 | 0.238 | 0.000 | 0.762 | 0 |
| RAG top-5 majority | 0.796 | 0.338 | 0.000 | 0.662 | 0 |
| rolling summary (cap 24, eps 0.10) | 0.332 | 0.416 | 0.000 | 0.008 | 48,000 |
| truncated last-40 | 0.274 | 0.393 | 0.049 | 0.000 | 0 |

- The failure mode the paper targets is real and large in this world:
  similarity retrieval without supersedes tracking answers **76% of
  updated-key queries with a superseded value** (top-1; 66% for top-5
  majority) — old and new facts are equally similar to the query, so
  ranking cannot tell current from stale. Supersedes chains remove the
  ambiguity by construction.
- History (previous-value) queries are answerable **only** with chains:
  1.000 vs 0.000 for RAG/summary (overwrite destroys history), 0.049 for
  truncation. Provenance (seq + SHA-256 of the winning turn) comes free;
  tampering with any stored turn fails `verify()` (tested at every
  position in Rust).
- Honest nuance: a *generous* LLM-write summary (capacity 96 = all keys,
  perfect extraction eps=0) matches LongMemOS on current accuracy
  (1.000, 100 users) — but still scores 0.000 on previous-value queries
  and pays 1 model call per turn (48,000 calls in the base run vs 0).
  At eps=0.10 extraction drop it falls to 0.922 current.
- Extraction-coverage sensitivity (the real-world weak point): when 10%
  of fact turns use a phrasing the deterministic extractor does not know,
  LongMemOS current drops to 0.926 (previous 0.839), still +20pp over
  RAG top-1 (0.725); at 30% unseen, 0.768 vs 0.632. Graceful, not
  catastrophic — missed writes behave like stale facts, they do not
  corrupt the chain.
- **Rust:** `cargo test --release --offline` 6 unit + 6 deep all green
  (property sweep 200 histories, exhaustive 64 small histories, thread
  identity, soak 2000 users × 240 turns); `longmemos verify` reproduces
  every Python count; parity sweep **0 mismatches** (integer counts,
  hash-chain sample, SHA-256 vectors).

## Verdict: SUPPORTED

The structural claims reproduce directionally at bounded scale:
deterministic supersedes tracking eliminates stale-fact answers and
enables history/provenance queries that similarity-RAG and overwrite
summaries structurally cannot answer, at zero write-time model cost.
Limits: synthetic templated world — extraction is perfect on known
phrasings by construction (the unseen-phrasing sweep bounds that
dependence, but real enterprise text extraction is the hard part the
paper's benchmarks measure and this test does not); the LLM-write
baseline is a parameterized simulation, not a real LLM; encryption at
rest is out of scope (integrity implemented, confidentiality not);
paper's benchmark percentages not reproduced.
