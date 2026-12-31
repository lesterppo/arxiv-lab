# What Must an Agent Remember to Undo Its Work? (arXiv:2612.48887)

Lane A (Muse agent + Muse VM), 2026-12-31. AGENT 5.
Article: https://arxiv.org/abs/2612.48887 — full HTML text fetched
and read (not abstract-only).

Why picked: directly reusable agent-harness mechanism — selective
undo of one edit without reconstructing intent behind later edits —
with a crisp controlled comparison (final-workbook unanimity vs
unique-operation) that is exactly testable on CPU. Repo fit:
`arxiv-lab` agent mechanisms; journal/alternative-set recording is a
general harness pattern beyond spreadsheets.

Paper anchors (quoted): "it replays the later requests using those
alternatives and returns a repair only if every replay yields the
same workbook"; "this rule produced 19 exact repairs, compared with
5 when each later edit required a unique operation" (32 held-out
LLM-generated histories, both deferred the rest); Table 1 test:
unique-operation 5, intermediate-workbook 18, final-workbook 19;
"Removing copy operations turned two deferrals into wrong
commitments. Removing floors … did the same for a third."

## What was built

`undo_repair.py` (stdlib only): 4-cell workbook (int/None), operation
grammar assign/add/floor/ceil/copy/scaled_copy/add_src (formula vs
constant), undefined propagation; journal = all grammar operations
fitting the observed write, filtered by a sign-off worked example
chosen by the paper's Eq. 4 separation score (70% ask rate, 20% of
replies unspecified); undo policies final-unanimity,
intermediate-unanimity, unique-operation baseline; deferral whenever
replays diverge, hit undefined, or the candidate set is empty.
`experiment.py`: 20,000 randomized histories (fixed seed 20261231,
LCG mirrored by the Rust port), 4–6 edits, withdrawal with ≥2 later
edits, paired arms (with/without examples, omit-copy+floor ablation),
plus 7 deterministic adversarial constructions ×50.
Criteria were preregistered in `PREREG.md` before implementation.

## Results (criteria vs measured)

| Criterion | Threshold | Measured | Pass |
|---|---|---|---|
| C1 soundness/coverage | coverage ≥99%, wrong=0 | 59,915/59,915 (100%), wrong 0/20,000 | yes |
| C2 gain over unique | ≥2.0× and ≥+15pp | final 5,150 exact (25.75%) vs unique 966 (4.83%): 5.33×, +20.9pp | yes |
| C3 ordering/erasure | final ≥ intermediate ≥ unique, ≥1 erasure gain | 5,150 ≥ 4,350 ≥ 966; 800 erasure gains | yes |
| C4 sign-off value | ≥+5pp paired, smaller \|C\| | 25.75% vs 6.17% no-example (+19.6pp); mean \|C\| 3.96 vs 6.02 | yes |
| C5 deferral discipline | 4 adversarial families defer 50/50 | divergent, undefined-branch, conflicting-example (empty set 50/50), ambiguous chain: all 50/50 deferred | yes |
| C6 false agreement | omit copy+floor → wrong >0, full =0 | ablation wrong 41, exact drops to 2,989; full wrong 0; invisible-ceil cases defer 50/50 | yes |

6/6 criteria. Truth was undefined in 449/20,000 histories; every
policy deferred or (ablation only) wrongly committed there — final
unanimity never committed wrongly. Adversarial extras: erasure by
example-pinned overwrite final-exact 50/50 while intermediate
deferred 50/50; later edit depending on the undone cell, pinned by
example, exact 50/50. Python unit tests 38/38
(`test_undo_repair.py`); graduated CPU test 8/8. Determinism:
`experiment.py` rerun twice, `results.json` byte-identical
(sha256 12858831…7311). Rust leg: cargo 5/5 tests, 20,000-history
soak counts identical to Python, 2,000-case parity digest
FNV-1a64 `8a5e63717b25b8b8` matching Python (0 mismatches); see
`rust/README.md`. Mechanism graduated to
`src/arxiv_lab/agent/undo_repair.py` + `tests/test_undo_repair_cpu.py`.

Exact-rate note: 25.75% here vs the paper's 19/32 (59%) — our
candidate grammar is deliberately richer (add_src formulas for every
source cell, scaled copies) and the sign-off budget is capped, so
more histories honestly defer; the controlled ratio vs the
unique-operation baseline (5.33× here, 3.8× in the paper) is the
comparable quantity, and it reproduces directionally with margin.

## Verdict

SUPPORTED

## Honest limits

- No live-LLM leg: histories are synthetic from our grammar, not
  LLM-generated like the paper's 32 held-out histories, and no model
  proposes operations from natural-language requests. Verdict capped
  at SUPPORTED for this reason.
- Coverage is 100% by construction in the main sweep (true floor/ceil
  are binding, parameters visible). The invisible-parameter case
  (unchanged edit, e.g. ceil(25) on 23) is a real coverage miss —
  constructed cases deferred rather than committing, and the
  omit-copy+floor ablation shows the false-agreement failure mode
  (41 wrong) the paper warns about, but a grammar that misses a
  plausible operation in a convergent-looking case would still
  commit wrongly; unanimity is only as sound as the journal.
- The request's target cell is taken as known; request-language
  constraints (paper: 19→21 with them) are not modelled.
- Single withdrawal, fixed order, deterministic operations, no
  concurrent edits or irreversible external effects — same scope as
  the paper's stated limitations.
