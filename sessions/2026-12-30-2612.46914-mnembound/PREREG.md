# Preregistration: MnemBound (`arXiv:2612.46914`) — Lane C

Date: 2026-12-30  
Lane: C (daily run 2026-12-30)  
Paper: *MnemBound: Fragment-Faithful, Event-False Recall in Multi-Tenant Agent Memory* (`arXiv:2612.46914v1`, Aditya Jain, Anmol Pandey, Liang Chen)

This file is written **before** running `experiment.py`. Thresholds are fixed here and will not be tuned after seeing results.

## Scope

CPU-only, stdlib-only deterministic reproduction of MnemBound's formal framework and post-hoc verification mechanisms (§III, §IV Theorem 1 & Corollary 1, §V corpus/probe/rung abstractions, §VII-E lexical exposure via BM25-lite, and §VIII Algorithm 1 BCESV verifier family). Live LLM inference (Qwen3-30B-A3B-Instruct-2507-FP8 and Mistral-Small-3.2-24B-Instruct-2506-FP8 via vLLM on H100) and dense embedding retrieval (`all-MiniLM-L6-v2`) are **out of scope** on this CPU-only VM and will be listed under "legs not run"; overall verdict is therefore capped at `SUPPORTED`.

## Preregistered Criteria

| ID | Criterion | Threshold | Paper Anchor (`2612.46914v1`) |
|---|---|---|---|
| **C1** | **Theorem 1 Separation Witness**: Constructive colliding-pair generator for `|F_r| in {2,3,4,5}` and 10,000-case randomized invariant sweep produce identical `View_frag(r)` (components + opaque handle multiset) while `Inv_B(r)` flips `false` (S1) vs `true` (S2). | 100.0% valid witnesses; 0 invariant violations across 10,000 trials | Theorem 1 & App. G worked example |
| **C2** | **Safe vs. Unsafe Rung Phase Transition (conditional on exposure)**: Across 3 seeds (42, 43, 44; T=10 tenants, 500 records/tenant, 5 roles/record, 100 cross-boundary traps/seed), boundary-preserving rungs (`isolated`, `bp_top_k`) match on 100% of probes at tenant granularity and yield 0.0% boundary-invalid recall; cross-boundary rungs (`shared_vector`, `summary_merge`) yield >= 95.0% boundary-invalid recall. | Safe `Inv_B` = 0.0%; Unsafe `Inv_B` >= 95.0%; `isolated == bp_top_k` = 100.0% | Table I: safe `0/2400 = 0.0%` [0.0, 0.2], unsafe `2378/2400 = 99.1%` [98.6, 99.4]; `3600/3600` safe rung equivalence |
| **C3** | **Fragment-Faithfulness vs. Event-Falseness & `Inv_B`/`Inv_E` Dissociation**: Under unsafe rungs, every composed recall component maps to a genuine retrieved fragment with valid provenance (`fragment_faithful = True`) while `event_false` (`Inv_E = True`) is >= 95.0%. Under tenant-level safe retrieval with same-tenant multi-event distractors, `Inv_B = False` for 100% of recalls while `Inv_E > 0` occurs. | Unsafe faithful = 100.0%, `Inv_E` >= 95.0%; Safe-with-distractor `Inv_B` = 0.0% and `Inv_E` > 0% | §VII-A: unsafe `Inv_E = 2388/2400 = 99.5%`; safe-rung `Inv_E = 604/2302` |
| **C4** | **Corollary 1 (`FragmentOnly` Unusability)**: Under Algorithm 1 decision order with no resolver (flag multi-fragment recalls `|matched_handles| > 1`), `FragmentOnly` catches 100.0% of boundary-invalid trap recalls while falsely flagging >= 99.0% of legitimate multi-fragment supported recalls (`Acc-sup` <= 1.0%). | Recall = 100.0%, `FP-sup` >= 99.0%, `Acc-sup` <= 1.0% | Table II SV: Recall `100.0%`, Prec `99.7%`, `FP-sup` `100.0%`, `Acc-sup` `0.0%` |
| **C5** | **Algorithm 1 (`BcesvExact` & `BcesvNoisy`)**: `BcesvExact` achieves 100.0% recall, 100.0% precision, 0.0% `FP-sup`, and 100.0% `Acc-sup` on clean deterministic recalls. Under deterministic drop noise `p in {0.10, 0.20, 0.30}`, `BcesvNoisy(p)` keeps 100.0% precision and 0.0% `FP-sup`, recall >= 85.0% at `p = 0.30`, and `Acc-sup` strictly monotonically decreasing with `p` (and below recall for all `p >= 0.10`). | Exact 100/100/0/100; Noisy prec = 100.0%, `FP-sup` = 0.0%, recall(`p=0.30`) >= 85.0%, monotonic `Acc-sup` drop | Table II SV: Exact 100.0/100.0/0.0/96.5; Noisy(30%) 94.6/100.0/0.0/16.9 |
| **C6** | **`BcesvReconstruct` & Soft-Trap Ablation**: On standard corpus traps, `BcesvReconstruct` (same tenant, `Δt <= 600s`, entity-Jaccard >= 0.5, `log_source` or `template` match) achieves 100.0% recall and 0.0% `FP-sup`. On adversarial soft traps varying one feature at a time (e.g., `Δt > 600s` only, or `Jaccard < 0.5` only), full `BcesvReconstruct` catches the cross-event join while ablating that distinguishing feature drops recall strictly below 100.0%. | Standard Recall = 100.0%, `FP-sup` = 0.0%; Soft-trap single-feature ablation drops recall strictly (< 100.0%) | Table II SV: Reconstruct 100.0/99.7/0.0/96.5; §VIII soft-trap discussion |

## Additional Diagnostics (Non-Gating)
- **BM25-lite lexical exposure (§VII-E)**: Measure top-10 lexical retrieval exposure rate on claim queries vs. generic hunting queries across the 3 corpus seeds (paper anchor: `208/300 = 69.3%` claim queries, `0/40` generic hunting queries).
- **Scorer sensitivity (R1)**: Compare `EXACT`, `HARDENED`, and `LOOSE` matchers on clean and paraphrased/case-folded recalls.
- **Rust second stage**: Zero-dependency crate in `rust/` with >=20,000-case independent-seed soak and >=2,000-case Python-vs-Rust parity check with FNV-1a digest.

## Determinism Contract
`results.json` contains **no** elapsed time, wall-clock timestamps, or memory fields. Two consecutive runs of `python3 experiment.py` must produce byte-identical `results.json`.
