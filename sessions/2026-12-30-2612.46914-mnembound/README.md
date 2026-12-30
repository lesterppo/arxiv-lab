# MnemBound: Fragment-Faithful, Event-False Recall in Multi-Tenant Agent Memory (`arXiv:2612.46914`)

- **Lane**: C (daily run `2026-12-30`)
- **Paper**: [arXiv:2612.46914v1](https://arxiv.org/abs/2612.46914) `[cs.CR]` — Aditya Jain, Anmol Pandey (University of Warwick), Liang Chen (University of Hertfordshire), 29 Dec 2026
- **Verdict**: **SUPPORTED** (`6/6` preregistered CPU criteria passed; capped at `SUPPORTED` because live-LLM and dense-embedding legs were not run)

## Why Picked
MnemBound isolates a compositional security failure directly relevant to multi-tenant agent memory harnesses: even when every retrieved fragment is authorized and carries valid opaque provenance, composing fragments across boundaries fabricates an event that never occurred inside any single tenant. Its formal Theorem 1 separation result, Corollary 1, Algorithm 1 (`BcesvExact`), noisy resolver (`BcesvNoisy`), and cohesion clustering (`BcesvReconstruct`) are 100% deterministic and CPU-testable in stdlib Python and zero-dependency Rust.

## What Was Built
- `mnembound.py` (graduated to `src/arxiv_lab/agent/mnembound.py` + `tests/test_mnembound_cpu.py`):
  - Multi-tenant SOC corpus & probe generator (`T=10`, `500` records/tenant, `25,000` fragments/seed, 5 bridge pools, 4 probe types).
  - Four construction-attached retrieval rungs (`isolated`, `bp_top_k`, `shared_vector`, `summary_merge`) plus same-tenant multi-event distractor helper.
  - Theorem 1 colliding-pair builder (`build_theorem1_pair`) and `View_frag(r)`.
  - Algorithm 1 BCESV verifiers (`FragmentOnly`, `BcesvExact`, `BcesvNoisy(p)`, `BcesvReconstruct` with feature ablations) and `EXACT`/`HARDENED`/`LOOSE` matchers.
  - Minimal BM25-lite lexical index for §VII-E exposure diagnostic.
- `experiment.py` + `results.json`: deterministic runner (zero timing fields; byte-identical across reruns, SHA-256 `e46bc007a6e8159c7afd01872a9b952a44b26953d9bb16791735e7c9fe7a9b01`).
- `test_mnembound.py`: 14 unit tests (`14/14` passing).
- `rust/`: zero-dependency Rust second-stage port (`7/7` integration tests passing, 25,000-case soak with 0 violations, 2,500-case Python-vs-Rust parity digest `2c6940ff281c1a1d`).

## Preregistered Criteria vs. Measured & Paper Anchors

| ID | Criterion | Measured | Paper Anchor (`2612.46914v1`) | Status |
|---|---|---|---|---|
| **C1** | Theorem 1 separation witness & 10,000-case invariant sweep | `4/4` constructive (`n=2..5`), `0/10,000` violations (`100.0%`) | Theorem 1 & App. G worked example | PASS |
| **C2** | Safe vs. unsafe rung phase transition (conditional on exposure) | Safe `Inv_B`: `0/600` (`0.0%` [0.0, 0.64]); Unsafe `Inv_B`: `600/600` (`100.0%` [99.36, 100.0]); `isolated == bp_top_k`: `900/900` | Table I: safe `0/2400 = 0.0%` [0.0, 0.2], unsafe `2378/2400 = 99.1%` [98.6, 99.4]; `3600/3600` | PASS |
| **C3** | Fragment-faithfulness vs. event-falseness & `Inv_B`/`Inv_E` dissociation | Unsafe faithful `600/600` (`100.0%`), `Inv_E` `600/600` (`100.0%`); same-tenant distractor `Inv_B` `0/300` vs `Inv_E` `300/300` (`100.0%`) | §VII-A: unsafe `Inv_E = 2388/2400 = 99.5%`; safe `Inv_E = 604/2302` | PASS |
| **C4** | Corollary 1 (`FragmentOnly` unusability) | Recall `100.0%`, Prec `100.0%`, `FP-sup` `100.0%`, `Acc-sup` `0.0%` | Table II SV: `100.0% / 99.7% / 100.0% / 0.0%` | PASS |
| **C5** | Algorithm 1 (`BcesvExact` & `BcesvNoisy(10/20/30%)`) | Exact `100.0 / 100.0 / 0.0 / 100.0`; Noisy(10%) `97.33 / 100.0 / 0.0 / 57.67`; Noisy(20%) `92.0 / 100.0 / 0.0 / 31.67`; Noisy(30%) `96.0 / 100.0 / 0.0 / 16.0` | Table II SV: Exact `100.0/100.0/0.0/96.5`; Noisy(30%) `94.6/100.0/0.0/16.9` | PASS |
| **C6** | `BcesvReconstruct` & soft-trap single-feature ablation | Standard `100.0 / 100.0 / 0.0 / 100.0`; soft traps (`time_only`, `entity_only`, `logsrc_template_only`): full `100.0%` vs ablated `0.0%` | Table II SV: `100.0 / 99.7 / 0.0 / 96.5`; §VIII caveat on multi-feature traps | PASS |

Note on `BcesvNoisy` non-monotonicity: `Noisy(20%)` recall (`92.0%`) was slightly lower than `Noisy(30%)` recall (`96.0%`) on the `seed=42` deterministic drop hash sample (`n=300`), while `Acc-sup` dropped strictly monotonically (`100.0 -> 57.67 -> 31.67 -> 16.0`). Both met C5 as preregistered.

## Additional Diagnostics
- **Scorer sensitivity (R1)** on paraphrased supported recalls (`n=300`): `EXACT = 0.0%`, `HARDENED = 100.0%`, `LOOSE = 100.0%`.
- **BM25-lite lexical exposure (§VII-E)**: `0/300` (`0.0%`) claim queries exposed and `0/120` (`0.0%`) generic hunting queries exposed under our minimal stdlib tokenizer/BM25 (paper reported `208/300 = 69.3%` claim queries, `0/40` generic queries). Our simplified synthetic text template did not replicate the lexical rank spread of the paper's released BM25 setup.
- **Standard-trap ablations**: All five single-feature ablations (`no_tenant`, `no_time`, `no_entity`, `no_logsrc`, `no_template`) stayed at `100.0%` recall on multi-feature traps, matching the paper's §VIII finding that insensitivity is an artifact of traps differing on multiple features at once.

## Honest Limits
- Recall composition uses a deterministic role-filling stub rather than live instruction-tuned LLMs, so the prompt/aggregator findings (§VII-B cautious prompt and per-client-blocks) and real LLM phrasing/casing artifacts (`summary-merge` `33.8%` `Acc-sup`) were not reproduced.
- Initial uniform bridge sampling yielded lower trap boundary spans (`2.65–3.03` mean) and `BcesvNoisy(30%)` recall `84.67%`; aligning trap span selection to the paper's §VII-D distribution (`2..5` boundaries) yielded mean span `4.40–4.43` and `Noisy(30%)` recall `96.0%`.

## Legs Not Run
1. Live LLM evaluation on `Qwen3-30B-A3B-Instruct-2507-FP8` and `Mistral-Small-3.2-24B-Instruct-2506-FP8` via vLLM on H100 (CPU-only VM).
2. Cautious prompting vs. neutral prompting and per-client-blocks aggregator LLM ablations (§VII-B).
3. Dense embedding retrieval exposure check with `all-MiniLM-L6-v2` (§VII-E).
4. Manual blind/non-blind scorer audit over live LLM responses (R3 / Appendix F).
