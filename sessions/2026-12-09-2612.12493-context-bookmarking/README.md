# Recoverable Context Compression for Long-Horizon LLM Agents (Context Bookmarking)

- **Article:** [arXiv:2612.12493](https://arxiv.org/abs/2612.12493) —
  "Recoverable Context Compression for Long-Horizon LLM Agents"
- **Date:** 2026-12-09 · **Track:** agent · **Verdict: SUPPORTED**

## Why picked (AGENT 5, TUNE 1)

Long-horizon agents outgrow their context window; ordinary compression
(summary/truncation) destroys the originals permanently, and
memory-augmented retrieval is approximate — it can hand back a
near-duplicate observation instead of the one that was removed. Context
Bookmarking (CB) is training-free: a progressive cascade removes
content in order of increasing semantic cost, and each removed
observation stays accessible via a deterministic pointer resolved by a
single load call. The paper reports beating the strongest
irrecoverable baseline on 4 benchmarks, especially on ephemeral
observations (shown once, impossible to re-obtain). Directly reusable
in the arxiv-lab agent harness / any local agent stack with a bounded
context (`src/arxiv_lab/context/`, next to `reversible_forgetting.py`
and `curated_context.py`). Repo fit: `arxiv-lab` agent mechanism
library. No training component (TUNE 1).

## What was built

- `src/arxiv_lab/context/context_bookmarking.py` — the mechanism
  (stdlib only, deterministic): semantic-cost tiers (exact duplicate
  0.1 < summarizable long-repetitive 1+unique-ratio < unique ordinary
  5+ratio < unique carrying an exact code/value 10+ratio < pinned
  1000, never evicted), streaming `BoundedContext` with cascade
  eviction (each compression batch evicts in nondecreasing cost,
  ties by age), deterministic pointer
  `cb<index:03d>-<sha256(content)[:6]>` whose 18-char bookmark stub
  `[<pointer>:<tag>]` stays in the active context and counts toward
  the budget, external store, single `load(pointer)` returning the
  exact original. Exported from `arxiv_lab.context`.
- Baselines sharing the identical cascade, budget, stream and
  **equal-length stubs** (so all arms evict the identical set; only
  recoverability differs): (a) irrecoverable — evicted item replaced
  by an extractive summary truncated to bookmark length, original
  discarded; (b) approximate retrieval — evicted items kept in a
  store but no pointer retained (generic marker stub), queries
  answered by TF-IDF top-1 semantic search.
- `sessions/2026-12-09-2612.12493-context-bookmarking/experiment.py` —
  seeded synthetic long-horizon suite: 101 items / 11,586 chars
  (seed 0) = 1 pinned instruction, 40 ephemeral one-shot code facts
  over a 4-topic × 2-attribute grid (many facts share a template, so
  semantic search is genuinely ambiguous), 20 redundant repeats,
  15 long summarizable logs, 25 unique distractors, shuffled.
  After the stream every ephemeral fact is queried; CB selects its
  bookmark by retained tag/order, retrieval searches by
  topic+attribute words only. Budget sweep 2,400–10,000 chars ×
  20 seeds, plus 2×/4× scale at proportionally scaled tight budget.
  Verdict criteria pre-registered in the experiment docstring
  (SUPPORTED ceiling: synthetic suite, stipulated baselines, no real
  LLM/benchmark). One disclosed amendment: the first run's
  first-6-words summaries (~38 chars) accumulated past tight budgets
  (irrecoverable arm non-compliant, active 4,374 chars at budget
  2,400, accuracy 0.000) — a weaker-than-strongest baseline; stubs
  were equalized to bookmark length, no threshold changed.
- `tests/test_context_bookmarking_cpu.py` — cost tiers, pointer
  determinism + single-load exactness, pinned/compliance, baselines
  lose ephemeral facts, 200-case property sweep.
- `rust/` — Rust second stage (see `rust/README.md`): std-only port
  with hand-rolled SHA-256, unit + deep tests (property sweep, soak,
  thread identity), verify binary, Python-vs-Rust parity sweep.

## Results (means over 20 seeds unless stated; `results.json`)

| budget (chars) | CB | irrecoverable | approx TF-IDF | facts evicted | CB active |
|---|---|---|---|---|---|
| 2,400 (tight, ~21% of stream) | **1.0000** | 0.2250 | 0.4237 | 77.5% | 2,381 |
| 3,200 | **1.0000** | 0.5150 | 0.7000 | 48.5% | 3,171 |
| 4,200 | **1.0000** | 0.8750 | 0.9637 | 12.5% | 4,150 |
| 6,000 | 1.0000 | 1.0000 | 1.0000 | 0.0% | 5,978 |
| 10,000 | 1.0000 | 1.0000 | 1.0000 | 0.0% | 9,908 |

- Scale (5 seeds, tight budget scaled proportionally): 2× stream —
  CB 1.0000 / irrecoverable 0.2375 / approx 0.3375; 4× — CB 1.0000 /
  irrecoverable 0.2487 / approx 0.2987. Approximate retrieval degrades
  toward the irrecoverable floor as scale grows (more same-template
  facts per cell → top-1 ambiguity), exactly the paper's motivation.
- Pointer resolution exactness **1.000** (byte equality) for every
  evicted observation at every budget/seed; exactly **1 load call**
  per evicted-fact query, 0 per retained-fact query.
- Active-context compliance 100% for all three arms at all budgets;
  every compression batch evicted in nondecreasing semantic-cost
  order (cascade correctness 100%).
- Irrecoverable accuracy equals the retained-fact fraction exactly
  (0.2250 = 1 − 0.775 at tight budget): once an ephemeral fact is
  evicted irrecoverably it is simply gone. The cascade protects
  ephemeral facts until pressure is severe (none evicted at budget
  ≥ 6,000), so the CB advantage is a tight-budget phenomenon — the
  predicted boundary, observed.
- All 10 pre-registered criteria (C1–C5 legs) passed.
- Rust: `cargo test --release` unit 5/5 + deep 4/4; verify binary
  **parity 300 cases, 0 mismatches** (eviction order, pointer ids,
  active chars, recovered SHA-256) and suite numbers matching the
  Python pattern (tight: CB 1.0000 / irrecoverable 0.2250 / approx
  0.4200). Divergences documented in `rust/README.md`.

## Honest limits

- **Synthetic suite, no LLM.** The "agent" is a deterministic oracle
  that extracts codes by regex; whether a real model reliably selects
  the right bookmark and issues the load is untested here. The
  paper's 4-benchmark claim is not reproduced — only the mechanism's
  core claim (exact recovery where irrecoverable compression cannot,
  deterministic vs approximate retrieval, at the same bounded active
  context) under a stipulated suite. Hence SUPPORTED, not VERIFIED.
- **Stipulated baselines.** The summarizer is extractive truncation
  to bookmark length (exact values late in an observation are lost);
  a smarter summarizer that deliberately preserves codes would do
  better on code facts but spend its stub budget differently. The
  retriever is TF-IDF top-1 over topic+attribute words; embedding
  retrieval with a richer query (e.g. including ordinal context)
  would err less. Equal-length stubs isolate recoverability but are
  not how every real system budgets summaries/markers.
- **Semantic cost is hand-scored**, not learned/LLM-judged: duplicate
  detection is exact-match, "ephemeral" is detected by a code-like
  token, summarizable by length + low unique-token ratio. A stream
  whose ephemeral facts carry no code-like token would score them as
  ordinary unique (still above duplicates/summarizable, below true
  code facts) — recoverability itself is unaffected, only eviction
  order.
- **Bookmark-stub floor:** active context is at least
  18 chars × n_evicted (plus pinned), so the budget must grow with
  stream length unless bookmarks are themselves cascaded/grouped
  (e.g. an index bookmark). The Rust soak hit this floor directly
  (20k items cannot fit a 50k budget); the 4× Python scale test used
  a proportionally scaled budget for the same reason. Pointer index
  field is 3 digits (index < 1000) in this implementation; longer
  streams need a wider/base-36 index, lengthening stubs.
- External store size is unbounded by design (that is the trade CB
  makes); store latency/cost of the single load is counted as one
  call, not measured in time or tokens beyond the stub.
