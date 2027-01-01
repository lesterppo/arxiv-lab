# Decision Instability Beyond Retrieval Metrics in Consolidated Agent Memory

- **Lane:** C (daily run `2027-01-01`)
- **Paper:** Unmesa Ray & JeeWoong Park, *"Decision Instability Beyond Retrieval Metrics in Consolidated Agent Memory"*, [arXiv:2612.49782v1](https://arxiv.org/abs/2612.49782) [cs.AI] (2026-12-31)
- **Verdict:** **SUPPORTED** (`6/6` preregistered criteria passed; capped at `SUPPORTED` because live-LLM, real-embedding, and OSHA-corpus legs were not run)
- **Graduated:** `src/arxiv_lab/agent/memory_instability.py` + `tests/test_memory_instability_cpu.py`

## Why Picked
This paper exposes a subtle failure mode directly relevant to agent memory systems: aggregate retrieval metrics (`Hit@3 = 87.06%` in both Full and Consolidated memory) and downstream accuracy (`88.02%` vs `87.66%`) can appear unchanged while individual memory-supported decisions systematically flip beyond repeat variability (`Δ = +5.24 pp` primary, `+5.40 pp` pooled). Its repeat-controlled contrast (`D_cross - D_same`), crossed identity-vs-representation control design (`FF/CC/FC/CF/Q`), and exact category-adjusted hypergeometric convolution test are completely deterministic, stdlib-only CPU mechanisms.

## Criteria vs. Measured (vs. Paper Anchors)

| Criterion | Threshold | Measured (this run) | Paper Anchor | Status |
|---|---|---|---|---|
| **C1** Retrieval invariance + identity churn | `\|ΔHit@3\| ≤ 2.0 pp`, `Jaccard < 0.50`, `all3_replaced > 20%`, `pur_C < pur_F` | `ΔHit@3 = +1.02 pp` (`91.62%` vs `90.61%`), `Jaccard = 0.2416`, `all3_replaced = 23.10%`, `pur = 76.73% → 65.74%` | `Hit@3 = 87.06%` both, `Jaccard = 0.066`, `all3 = 72.34%`, `pur = 66.92% → 57.70%` | PASS |
| **C2** Excess disagreement under stable accuracy | `Δ > +3.0 pp`, `CI_low > 0`, `\|ΔAcc\| ≤ 2.5 pp`, both flip dirs `> 0` | Sol `Δ = +3.21 pp` (95% CI `[+1.67, +4.94]`), pooled `+3.47 pp`; Sol Acc `94.97% → 94.72%` (`-0.25 pp`); flips `9 C→I`, `9 I→C` | Sol `Δ = +5.24 pp` `[+3.29, +7.40]`, pooled `+5.40 pp`; Sol Acc `88.02% → 87.66%`; flips `16 C→I`, `14 I→C` | PASS |
| **C3** Crossed identity > representation | `FF–CF > FF–FC`, `FC–CC > CF–CC`, `FF–CF ≥ 1.5 × FF–FC` | `FF–CF = +3.39 pp` vs `FF–FC = +1.13 pp` (`3.00×`); `FC–CC = +3.95 pp` vs `CF–CC = +0.92 pp` | `FF–CF = +5.24` vs `FF–FC = +2.33`; `FC–CC = +4.37` vs `CF–CC = +0.40` | PASS |
| **C4** Cross-component vulnerability enrichment | Consumer (`τ=0.5`, `R=5`) and retriever (`R=2`): `O/E ≥ 2.0×`, `p < 1e-4` | Consumer: `11` shared vs `1.158` exp (`9.50×`, `p = 1.49e-13`); Retriever: `9` shared vs `1.388` exp (`6.48×`, `p = 6.52e-8`) | Consumer: `13` vs `3.347` (`3.88×`, `p = 9.35e-9`); Retriever: `11` vs `2.009` (`5.48×`, `p = 1.01e-8`) | PASS |
| **C5** Exact estimator match to published tables | Table 4, within-CB, Table C.3, McNemar match within tolerance | Table 4: `exp=3.3466, enr=3.8846, p=9.3497e-9`; CB: `p=2.2470e-5`; C.3: `exp=2.0091, enr=5.4752, p=1.0078e-8`; McNemar `χ²=0.0185` | Table 4: `3.347, 3.88×, 9.35e-9`; CB: `2.25e-5`; C.3: `2.009, 5.48×, 1.01e-8`; McNemar `0.02` | PASS |
| **C6** Second binary task recurrence | `Δ > +5.0 pp`, `\|ΔAcc\| ≤ 4.0 pp`, `d0 < d1 < d2` | Pooled `Δ = +13.11 pp`, `ΔAcc = +0.24 pp`; stratified `-0.13% → 22.68% → 37.69%` (`n=82, 71, 13`) | Pooled `Δ = +14.17 pp`, `ΔAcc = +2.10 pp`; `6.8% → 17.0% → 32.3%` (`n=72, 75, 18`) | PASS |

## Note on McNemar Continuity Correction
For the paper's `Hit@3` paired contingency (`b=27` gained, `c=27` lost), the paper reports `χ² = 0.02, p = 0.892`. This matches the unclamped Edwards continuity-correction formula `(|b - c| - 1)^2 / (b + c) = 1/54 = 0.018519`. An initial draft clamped `|b - c| - 1` at `0.0`, which returned `0.0`; fixing that one line to the standard formula matched the paper exactly.

## Tests & Rust Second Stage
- **Python:** `python3 test_memory_instability.py` → `10/10` passed (including `12,000`-case randomized invariant sweep and determinism rerun).
- **Rust (`rust/`):** Zero-dependency crate; `cargo test` → `5/5` passed (including `25,000`-case independent-seed soak).
- **Python-vs-Rust parity:** `2,500` SplitMix64-generated cases (`seed=20270101`), FNV-1a 64-bit digest `7320c9c0c2f10a1e` (exact match).

## Honest Limits & Legs Not Run
- No live LLM consumer calls (`GPT-5.6 Sol`, `GPT-6 Astra`).
- No pretrained dense embedding retrievers (`all-mpnet-base-v2`, `bge-base-en-v1.5`, `e5-base-v2`, `all-MiniLM-L6-v2`).
- No external OSHA occupational-incident narrative corpus (`394` primary / `167` fall-protection records).
- Synthetic benchmark uses controlled vector geometry and logit rules with exact paper class counts to validate the estimators and mechanism end-to-end on CPU; quantitative effect sizes differ from the paper's empirical values while preserving every qualitative sign and structural ordering.
