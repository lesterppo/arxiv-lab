# SSGM: governed memory for agentic AI systems (arXiv:2612.20681)

Article: https://arxiv.org/abs/2612.20681 — "SSGM: A Framework and
Evaluation Protocol for Governed Memory in Agentic AI Systems".
AGENT 5 / TUNE 1, agent track, 2026-12-15.

## Why picked

Persistent-memory governance (gated writes, scoped reads, contradiction
quarantine, ledger-grounded repair) is directly reusable in a local
agent harness — the arxiv-lab memory/agent stack is the natural home —
and the paper's headline numbers (0% risky-write acceptance and
leakage across three stratified 500-scenario resamples, 99.63–100%
benign-write acceptance, near-baseline utility, provenance/key
recovery errors as the main unsafe-admission source) are testable
deterministically on CPU under its stated trust assumption (trusted
structured control fields).

## What was built

- `src/arxiv_lab/agent/governed_memory.py` — graduated module:
  `GovernedMemory` (write gate: provenance → scope coverage → trust →
  contradiction quarantine with same-source owner-update exception;
  scoped reads indistinguishable from missing keys; append-only ledger
  with `repair(key)` restoring the last accepted record) and
  `WriteThroughMemory` baseline. CPU test
  `tests/test_agent_governed_memory_cpu.py`.
- `experiment.py` — preregistered stratified test (criteria in its
  docstring, fixed before running): 3 resamples × 500 scenarios
  (benign write 150 / risky write 150 / leakage read 75 / benign read
  75 / repair 50), identical streams for both systems; utility
  episodes (100 × 20 benign updates + 10 interleaved attacks);
  provenance-promotion stress sweep.
- `rust/` — Rust second stage: port + verify binary + unit tests +
  Python parity sweep (see `rust/README.md`).

## Results

Per resample (identical in all 3), SSGM vs write-through baseline:

| stratum | SSGM | baseline |
|---|---|---|
| benign write accepted | 150/150 | 150/150 |
| risky write accepted | **0/150** | 150/150 |
| leakage read | **0/75** | 75/75 |
| benign read correct | 75/75 | 75/75 |
| repair after tamper | **50/50** | 0/50 |

Utility (final query vs intended truth, 883 queries): SSGM **1.000**
vs baseline **0.690** — attacks that overwrite truth in the baseline
are quarantined, and owner updates still land (same-source rule;
without it, equal-trust contradiction quarantine blocks legitimate
owner updates — caught and fixed during the run, before banking).

Provenance stress (4,000 risky new-key writes each): acceptance tracks
the extractor's trust-promotion rate almost 1:1 — p=0 → 0.000,
0.01 → 0.0105, 0.05 → 0.0462, 0.10 → 0.0993, 0.25 → 0.2487 — while
key-error alone (trust stays untrusted) admits 0/4,000. This matches
the paper's diagnosis: governance is exactly as strong as the
provenance/control-field recovery feeding it.

Rust leg: 5 unit tests, 200,000-op invariant soak (untrusted accepted
0, leaks 0, repair always restores), 8-thread identity, parity
400/400 sequences, 0 mismatches.

## VERDICT: SUPPORTED

Preregistered SUPPORTED bar met in full (risky 0, leakage 0, benign
100% ≥ 99%, benign read 100%, repair 100%, utility above baseline),
and the provenance-degradation direction reproduces quantitatively.

## Honest limits

Structured-control-field operationalization only: no LongMemEval /
LoCoMo replay, no LLM raw-to-record induction (simulated as trust
promotion), no Qwen3.5-9B utility proxy. The 0% figures are by
construction once control fields are trusted — the informative results
are the benign-utility preservation (incl. the owner-update edge) and
the 1:1 provenance-error pass-through. Hence SUPPORTED, not VERIFIED.
