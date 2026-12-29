# CORVA: Contract-Orchestrated Visual Agents for Machine Learning Engineering

- **Paper:** [arXiv:2612.42961](https://arxiv.org/abs/2612.42961)
- **Date:** 2026-12-29
- **Lane:** C (Gemini Task VM, autonomous agent-track run)
- **Verdict:** **SUPPORTED** (6/6 preregistered criteria passed; capped at `SUPPORTED` because no live `gpt-4o-2024-11-20` API or H20-96GB dataset runs were executed).

## Why Picked

Assigned first choice for Lane C on 2026-12-29 (zero overlap with prior sessions or Lane A `2612.42782`, Lane B `2612.42603`, training `2612.42611`). CORVA's core orchestration layer — execution/reuse contract validation, artifact-acceptance vs. procedure-promotion separation (Eq. 12), empirical cost/utility estimation with ceiling rounding (Eq. 10), exact once-only debiting with `c_bud = 0` (Eq. 11), checker-reserve enforcement before dispatch (Table S1), and lexicographic `Stop`/`Keep`/`Reroll` selection (Eq. 5, Alg. S1) — is 100% deterministic CPU logic.

## What Was Built

- **Graduated module:** `src/arxiv_lab/agent/corva.py` (pure Python stdlib only)
- **CPU unit tests:** `tests/test_corva_cpu.py` (`15/15` passing)
- **Session experiment:** `sessions/2026-12-29-2612.42961-corva/experiment.py` → deterministic `results.json` (no timing/elapsed fields; SHA-256 `214aabfc5bcc1b7a4bd31ad5b73cfe6826a3687083e9e3a282cbf2778b4b422d`)
- **Zero-dependency Rust second stage:** `sessions/2026-12-29-2612.42961-corva/rust/` (`6/6` `cargo test` passing; `25,000`-case independent-seed soak with `0` violations; bit-exact `SplitMix64` + `FNV-1a` 2,000-case parity digest `6c0990ad72cce684`)

## Criteria vs. Measured & Paper Anchors

| ID | Criterion | Measured | Paper Anchor | Pass |
|---|---|---|---|---|
| **C1** | 10,000-case invariant sweep (accept-vs-reuse, stale-round) | `0` invalid accepts, `0` stale accepts, `0` premature promotions | Eq. (12), §3.3 | Yes |
| **C2** | 10,000-case reserve & accounting sweep | `0` reserve violations, `0` double-debits, `0` balance mismatches, `0` nonzero `c_bud` | Eq. (11), Table S1 | Yes |
| **C3** | Coordinate-frame half-scale resize (§3.1, Fig. 2) | `e_inf` keep=`207.515`, relabel=`207.515`, inverse=`0.0`; IoU inverse=`1.0` (`0.112603` keep/relabel) | `207.515` px (§3.1) | Yes |
| **C4** | Closed-loop Qualified delivery (`128k`, 4×25=100 launches) | CORVA `99.0%` vs Score-Only `21.0%` (`+78.0 pp`) vs Unreserved Two-Pass `75.0%` (`+24.0 pp`); `0` CORVA invalid accepts (`433` Score-Only) | `70.0%` vs `50.0%` core; `87.5%` vs `35.0%` variants | Yes |
| **C5** | Budget sensitivity (`64k` / `128k` / `256k`) & waste ratio | `CORVA - ScoreOnly` = `+30.0 / +78.0 / +78.0 pp`; waste ratio `0.0077×` at `128k` (`78,750` vs `10,177,984`) | `+20.00 / +20.00 / +15.00 pp` (§4.5) | Yes |
| **C6** | Determinism & all-or-nothing array admission | Byte-identical `results.json` on rerun; `0/5` partial-array leaks | §3.3, Appendix D | Yes |

## Honest Limits

- At the `256k` cap in our synthetic benchmark, `two_pass_unreserved` reached `100.0%` Qualified vs CORVA's `99.0%` because in 1 launch CORVA exhausted its single cold probe plus single shared recovery ticket on a failed repair and cleanly stopped rather than retrying indefinitely—mirroring the paper's real trade-off where Three-pass reaches `75.0%` vs CORVA's `70.0%` at higher token/time cost.
- `score_only` invalid accept counts (`433` at `128k`) accumulate per round across `100` launches (~`4.33` invalid round acceptances per launch).
- Synthetic pipeline dynamics validate control invariants, budgeting, and contract separation rather than real visual model convergence.

## Legs Not Run

- Live `gpt-4o-2024-11-20` API calls for Evidence/Action roles and ReAct worker.
- H20-96GB GPU training/evaluation on real CIFAR-100, COCO, ADE20K, VQAv2, and MLE-bench Lite datasets.
- Embedding-based semantic/hybrid retrieval (`text-embedding-3-large`, top-8, `cos >= 0.75`) replay and online perturbed runs.
