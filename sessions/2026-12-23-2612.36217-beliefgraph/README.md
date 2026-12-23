# BeliefGraph: write-time conflict detection + contract resolution (2612.36217)

- Paper: https://arxiv.org/abs/2612.36217 — "BeliefGraph:
  Query-Independent Conflict Detection and Resolution for Long-Term
  Agent Memory"
- Track: agent. AGENT 5 / TUNE 2.
- Why picked: shared-memory conflict handling is directly reusable in
  a local agent harness (multi-author memory over months); the
  contract layer is deterministic and CPU-testable end to end. Repo
  fit: `arxiv-lab` memory area.

## Paper claim

Detect memory conflicts when a fact is written (independent of any
query), including cross-topic conflicts where a new fact invalidates
an older judgment on a linked topic, and settle under a team
contract: same author newest wins; cross-author both stay until a
person decides, unless a named topic owner wins. Deterministic code
retires the loser and records the decision. Detection, resolution,
serving, answering scored separately. Paper (single-person planted
conflicts): detection 30/30, durable repair 27/30, serving
corrected-only 26/30, contested QA 28/30, ordinary recall 89/90.

## What was built (bounded proxy)

`src/arxiv_lab/memory/beliefgraph.py` + `experiment.py`: structured
facts (entity = linked page, topic, attribute, value, author) with
value normalization (money `$1.2M` = 1200000, `Q3` = `2026-Q3`, case)
standing in for the paper's LLM text-comparison step (disclosed
bound). Benchmark: 30 single-author updates, 30 cross-author
disagreements (15 topic-owner, 15 no-owner), 30 cross-topic
budget-cap cuts invalidating vendor-cost judgments, 30 non-conflicts
(same value other format / different entity / compatible), 90
ordinary facts. Baselines: append-only, global last-write-wins.
Preregistration in `experiment.py`, fixed before the run.

## Results (`results.json`)

| metric | BeliefGraph | append-only | last-write-wins |
|---|---|---|---|
| single-author detection | 30/30 | — | — |
| single-author repair+serving | 30/30 | 0/30 | 30/30 |
| cross-topic detection / repair | 30/30 / 30/30 | — | — |
| cross-author contested preserved | 15/15 | 15/15 (unflagged) | 0/15 |
| topic-owner wins | 15/15 | 0/15 | 0/15 |
| false positives (non-conflicts) | 0/30 | — | — |
| ordinary recall | 90/90 | — | — |

120 decisions recorded. Rust second stage (`rust/`): verify mirrors
all counts, 200k-write soak, unit tests 2/2, Python parity 300
random sequences 0 mismatches.

## VERDICT: VERIFIED

All preregistered legs met. Honest limits: structured facts +
normalization replace the paper's LLM comparator over free text, so
detection here is at ceiling by construction — what is verified is
the contract/serving layer (write-time detection incl. cross-topic,
owner/contested semantics, retired facts never served, separate
scoring), not text-level conflict recognition. Contested facts
accumulate (no expiry/decider workflow); implication rules are
hand-declared per attribute pair.
