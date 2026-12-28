# PREREG — arXiv:2612.40487 Counterfactual Tool Audit (Lane C, 2026-12-28)

**Paper:** Ziliang Zhang (2026), *"Same Trace, Opposite Outcomes: Auditing Successful Agent Trajectories with Counterfactual Tools"*, arXiv:2612.40487v1 [cs.AI], 24 Dec 2026.

**Scope:** Deterministic CPU-only mechanism verification of Sections 3.1, 3.2, 5.1, 5.2, 5.3, and Appendix B (Proposition). Live LLM fine-tuning and rollout legs (Qwen3.5-9B QLoRA on 47 trajectories, 2.07–2.43 GPU hours) are **not run** on this VM; final verdict is therefore capped at `SUPPORTED`.

## Preregistered Criteria

| ID | Criterion | Metric & Threshold | Paper Anchor |
|----|-----------|--------------------|--------------|
| C1 | World-space & paired-intervention invariants | On the 24-world suite and >=10,000 randomized worlds: 100% of feasible worlds have exactly 1/16 matching paths, 100% of L3 impossible worlds have 0/16 matching paths, 100% of L3 edits preserve all target-path outputs, and the 24-world edit pool has exactly 60 candidates (48 disruptions + 12 repairs). | Sec. 3.1–3.2, 5.1 |
| C2 | Witness soundness & distinguishing-query validity | Across >=10,000 randomized audit cases, 100% of emitted witnesses satisfy: (i) identical visible examples & target, (ii) identical returns on all `(tool, input)` in `dom(H)`, (iii) opposite verdict for submission `a`; 100% of distinguishing queries are outside `dom(H)` and yield differing outputs between `W` and `W'`. | Sec. 5.1 |
| C3 | Exact twin recovery & hidden-gap discovery | On the canonical 24-world benchmark mirroring RFT's 15-success trace patterns (Table 2 & 3), witness audit recovers 4/4 observed identical-trace twins (93002, 93009, 93010, 93011), flags 2/2 jointly-solved hidden-gap traces (93001 feasible disruption, 93004 `NEAR` repair), giving exactly 6/15 flagged (5 refusals + 1 solution) with 0 false positives on fully queried traces. | Sec. 4.2, 5.2, Table 3 |
| C4 | Appendix B path-consistency iff exactness | Across >=10,000 randomized `(partial_log, path, examples)` cases, exclusion (direct mismatch OR shared-intermediate conflict) matches constructive finite-extension existence with 100% accuracy (0 false exclusions, 0 false compatibilities). | Sec. 5.3, App. B |
| C5 | Curator stopping-decision separation | Comparing naive success-counting vs. witness-audit flagging on mixed successful traces (planted single-entry gaps vs. fully verified traces), audit flagging reduces admitted unverified stopping decisions by >=80% while retaining 100% of fully verified traces. | Sec. 1, 6 |
| C6 | Determinism & byte-identical rerun | Two independent runs of `experiment.py` produce byte-identical `results.json` (identical SHA-256; zero timing/elapsed fields). | Repo invariant |

## Fixed Parameters

- Primary randomized sweep seed: `20261228` (`>= 10,000` cases).
- Parity seed (Python vs. Rust): `2026122801` (`2,500` cases, FNV-1a 64-bit digest).
- Rust independent soak seed: `2026122802` (`25,000` cases).
- No external dependencies; Python stdlib only, Rust zero-dependency crate.

## Verdict Rule

- `SUPPORTED`: All 6 criteria pass on deterministic CPU verification; live LLM rollout leg explicitly reported under "legs not run".
- `PARTIAL` / `NEGATIVE` / `INCONCLUSIVE`: Document exact measured numbers without tuning thresholds.
