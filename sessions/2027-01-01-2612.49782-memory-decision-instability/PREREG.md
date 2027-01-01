# Preregistration: Decision Instability Beyond Retrieval Metrics (arXiv:2612.49782)

**Lane:** C (daily run `2027-01-01`)
**Paper:** Unmesa Ray & JeeWoong Park, *"Decision Instability Beyond Retrieval Metrics in Consolidated Agent Memory"*, arXiv:2612.49782v1 [cs.AI], 2026-12-31.
**Scope:** Deterministic CPU-only stdlib Python reproduction of the paper's exact mathematical estimators (Equations 1–7), category-adjusted hypergeometric convolution tests, crossed-condition controlled intervention (`FF`, `CC`, `FC`, `CF`, `Q`), secondary binary labeling task, and a Rust zero-dependency second stage with parity verification. No live LLM calls, no pretrained embedding downloads, no external OSHA corpus. Because live-LLM and real-data legs are not run, the verdict is capped at `SUPPORTED`.

## Paper Anchors (from full HTML)
- Primary dataset: `N = 394` paired records across 9 categories (Caught-between 60, Struck-by 93, Medical 29, Excavation 16, Electrocution 23, Miscellaneous 8, Unknown 6, Fall from height 149, Heat related 10).
- Retrieval (MPNet, `k=3`): Hit@3 `87.06%` Full / `87.06%` Consolidated (27 gained, 27 lost; McNemar χ² `0.02`), shared neighbors `0.312/3`, Jaccard `0.066`, `72.34%` all-3 replaced, purity `66.92%` → `57.70%` (`-9.22 pp`), diversity `1.57` → `1.86`.
- Primary instability (`R=5`): Sol FF–CC cross `6.89%` vs same `1.65%` → `Δ = +5.24 pp` (95% CI `[+3.29, +7.40]`); Astra `+5.56 pp`; pooled `+5.40 pp`; accuracy Sol `88.02%` (FF) vs `87.66%` (CC), Q `86.95%`.
- Crossed controls (pooled `Δ` pp): identity `FF–CF +5.24`, `FC–CC +4.37`; representation `FF–FC +2.33`, `CF–CC +0.40`; memory `FF–Q +4.52`, `CC–Q +2.76`.
- Localization (`τ=0.5`, category-adjusted null):
  - Consumer substitution (Sol vs Astra, `R=5`): Sol 20, Astra 23, Shared 13, Expected `3.347`, Enrichment `3.88×`, exact `p = 9.35e-9`.
  - Threshold sensitivity: `τ=0.3` → `4.00×` (`p = 3.43e-13`); `τ=0.7` → `3.28×` (`p = 1.72e-4`).
  - Retriever substitution (MPNet vs E5, matched 2-repeat): MPNet 25, E5 16, Shared 11, Expected `2.009`, Enrichment `5.48×`, exact `p = 1.01e-8`.
- Second task (`N=167`, 103 Yes / 64 No, `R=5`): pooled `Δ = +14.17 pp`, accuracy diff `+2.10 pp` (`[-2.93, +7.25]`), `Δ` rises monotonically with `|Yes_FF - Yes_CC|` (`6.8%` → `17.0%` → `32.3%` for 0/1/2).

## Preregistered Criteria (fixed BEFORE running `experiment.py`)

| ID | Criterion | Threshold |
|---|---|---|
| **C1** | **Retrieval-success invariance with identity churn:** On the primary synthetic benchmark (`N=394`, `k=3`), Hit@3 differs between Full and Consolidated by `≤ 2.0 pp`, while mean Jaccard similarity is `< 0.50` and full top-3 replacement rate is `> 20%`, with purity lower under Consolidated than Full. | `|ΔHit@3| ≤ 2.0 pp`, `Jaccard < 0.50`, `all3_replaced > 20%`, `purity_C < purity_F` |
| **C2** | **Repeat-controlled excess disagreement under stable accuracy:** Primary FF–CC excess disagreement satisfies `Δ > +3.0 pp` (with 95% bootstrap CI strictly above 0), while absolute accuracy change `|Acc_F - Acc_C| ≤ 2.5 pp` and offsetting flips occur in both directions (`C→I > 0` and `I→C > 0`). | `Δ > 3.0 pp`, `CI_low > 0`, `|ΔAcc| ≤ 2.5 pp`, both flip directions `> 0` |
| **C3** | **Crossed control: identity exceeds representation:** Across consumers, retrieval-identity contrasts exceed representation-only contrasts: `Δ(FF,CF) > Δ(FF,FC)` and `Δ(FC,CC) > Δ(CF,CC)`, and `Δ(FF,CF) ≥ 1.5 × Δ(FF,FC)`. | Both pairwise inequalities hold and ratio `≥ 1.5` |
| **C4** | **Cross-component vulnerability recurrence beyond category-adjusted null:** Consumer substitution (`R=5`, `τ=0.5`) achieves enrichment `O/E ≥ 2.0×` with exact convolution `p < 1e-4`, AND retriever substitution (matched 2-repeat rule) achieves `O/E ≥ 2.0×` with exact convolution `p < 1e-4`. | Both `O/E ≥ 2.0` and `p < 1e-4` |
| **C5** | **Exact estimator verification against published contingency tables:** Recomputing `E_{A,B}`, enrichment `O/E`, and exact one-sided convolution `p`-value from the paper's Tables 4, C.1, and C.3 matches reported `E_{A,B}` within `±0.002`, enrichment within `±0.02×`, and exact `p`-value within `5%` relative error. | All 5 published rows match within tolerance |
| **C6** | **Second binary task pattern recurrence:** On the synthetic fall-protection task (`N=167`, 103 Yes / 64 No, `R=5`), pooled FF–CC `Δ > +5.0 pp` while `|ΔAcc| ≤ 4.0 pp`, and mean `Δ` increases strictly across `|Yes_FF - Yes_CC| = 0 < 1 < 2`. | `Δ > 5.0 pp`, `|ΔAcc| ≤ 4.0 pp`, strict monotonicity `d0 < d1 < d2` |

## Determinism & Invariants
- Fixed seeds only; `results.json` contains zero wall-clock or timing fields.
- Unit tests + `>= 10,000`-case randomized invariant sweep verifying:
  - `0 <= D_cross <= 1`, `0 <= D_same <= 1`, `-1 <= d_i <= 1`
  - `d_i == 0` when `Y_F == Y_C` identically across repeats
  - `d_i == 1` when `Y_F` is constant `a`, `Y_C` is constant `b != a`
  - Symmetry of `D_cross(A, B) == D_cross(B, A)` and `D_same(A, B) == D_same(B, A)`
  - Category-adjusted convolution PMF sums to `1.0` (within `1e-12`) and `p`-value is in `[0, 1]` and non-increasing in `obs`.
