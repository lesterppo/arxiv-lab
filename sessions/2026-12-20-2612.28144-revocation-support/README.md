# Losing Track of Sources: Revocation Errors in Agent Memory Systems

- Article: https://arxiv.org/abs/2612.28144
- Track: agent. AGENT 5 / TUNE 1.
- Why picked: any persistent agent memory that consolidates many
  sources (this workspace's own memory included) faces source
  revocation; the paper's fix — claim-level support sets pruned at
  revocation — is a pure data-structure mechanism, fully testable on
  CPU. Repo fit: arxiv-lab memory mechanisms.
- Verdict: **SUPPORTED** (bounded model; see honest limits).

## Claim tested

Memory systems that retain only which source wrote each item, not
which sources support each claim, err both ways on revocation:
revoked claims leak through shared summaries (over-retention) and
claims other sources still support are lost (over-redaction).
Supplying support sets at write time and pruning them at revocation
removes the loss; a record fusing claims needing different decisions
still keeps the revoked claim.

## What was built

- `src/arxiv_lab/memory/revocation.py` (graduated) — three stores
  over identical consolidated state: writer-only delete, claim-level
  support sets, support sets with per-fused-record decisions.
- `experiment.py` — preregistered criteria in its docstring; 4,000
  seeded scenarios (1,000 paper-shaped 2-source + 3,000 scaled:
  3-6 sources, 10-60 claims, records fusing 1-6 claims, writer drawn
  from the record's supporting sources), every supporting source
  revoked in turn: 15,429 trials. `results.json` holds the summary.
- `tests/test_memory_revocation_cpu.py` — hand-built both-errors
  case, granularity caveat, unknown-source no-op.
- `parity.py` + `rust/` — Rust second stage (see `rust/README.md`).

## Results

| store | over-retention | over-redaction |
|---|---|---|
| writer-only | 13,440 / 29,105 (46.2%) | 97,890 / 458,757 (21.3%) |
| support-set | 0 / 29,105 | 0 / 458,757 |
| fused-record | 20,228 / 29,105 (69.5%) | 0 / 458,757 |

All preregistered SUPPORTED conditions met: support sets eliminate
both error kinds everywhere; writer-only deletion errs in both
directions at high rates; keeping the decision at fused-record
granularity reintroduces over-retention (worse than writer-only,
since any surviving claim keeps the whole record) while never
over-redacting — the paper's granularity caveat, reproduced.

## Honest limits

- Support sets are exact by construction once claim-level support is
  known and records can be filtered per claim; the empirical content
  is the size/direction of the baseline errors and the fused-record
  caveat, not a surprise about the fix. The hard part in real
  systems — extracting claim-level support from free-text
  consolidation (the paper's Graphiti/Mem0/Cognee measurements) — is
  not tested here; no real memory system was run.
- Claims are atomic and support is binary; partial/derived support
  (a summary paraphrasing two sources) would need provenance below
  claim granularity.

## Rust second stage

`rust/` port, live extensive test: 5 unit tests incl. thread
identity; Python-vs-Rust parity on 2,000 shared-LCG scenarios
(8,002 trials) exact, 0 mismatches; 50,000-scenario soak
(200,012 trials) support-set errors 0. Parity VERIFIED; no
divergences.
