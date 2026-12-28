# 2612.40487 — Same Trace, Opposite Outcomes (Lane C, 2026-12-28)

**Paper:** Ziliang Zhang (2026), *"Same Trace, Opposite Outcomes: Auditing Successful Agent Trajectories with Counterfactual Tools"*, [arXiv:2612.40487v1](https://arxiv.org/abs/2612.40487) [cs.AI], 24 Dec 2026.

**Lane:** C (agent-track daily run, 2026-12-28)

**Why picked:** Primary assignment for Lane C. Zero collision with excluded IDs (including Lane A `2612.40743`, Lane B `2612.41297`, training `2612.40621`) or existing `sessions/`/`src/`. Implements a crisp, fully deterministic CPU-only auditing mechanism (finite 4-tool space, 16-path enumeration, paired single-response intervention, offline counterfactual witness search, distinguishing-query extraction, and Appendix B's exact path-consistency iff test).

**Verdict:** `SUPPORTED` (capped at `SUPPORTED` because the live Qwen3.5-9B QLoRA fine-tuning and rollout legs were not run on this CPU-only VM).

## Criteria vs Measured (vs Paper Anchor)

| ID | Criterion | Measured | Paper Anchor | Pass |
|----|-----------|----------|--------------|------|
| C1 | World-space & paired-intervention invariants | 24 worlds (16 feasible, 8 impossible), 8/8 pairs target-preserved, 60 edits (48 disruptions + 12 repairs); sweep 12,000/12,000 feasible=1, impossible=0, target-preserved | 24 worlds, 8 unsolvable, 60 edits (48+12) (Sec. 3.1–3.2, 5.1) | PASS |
| C2 | Witness soundness & distinguishing-query validity | 21,431/21,431 emitted witnesses valid across 12,000 randomized cases (all 3 Sec. 5.1 conditions + query outside `dom(H)` + differing outputs) | Sec. 5.1 conditions 1–3 | PASS |
| C3 | Exact twin recovery & hidden-gap discovery | 4/4 observed twins recovered (93002, 93009, 93010, 93011), 2/2 hidden gaps found (93001 feasible disruption, 93004 `NEAR` repair), total 6/15 flagged (5 refusals + 1 solution), 0 false positives | 15 successes, 4 observed twins, 6/15 flagged = 5 refusals + 1 solution (Table 3) | PASS |
| C4 | Appendix B path-consistency iff exactness | 12,000/12,000 exact matches (2,515 excluded + 9,485 compatible with verified finite deterministic extensions) | Sec. 5.3, App. B Proposition | PASS |
| C5 | Curator stopping-decision separation | 200 mixed traces (100 unverified, 100 verified): naive admitted 100/100 unverified; witness audit admitted 0/100 (100.0% reduction) while retaining 100/100 verified (100.0%) | Sec. 1, Sec. 6 | PASS |
| C6 | Determinism & byte-identical rerun | Two independent runs produced identical `results.json` SHA-256 `d96c70eb769de7cebda6a15bc421429a5820e5596b7cb09ce1850e27cda5f72a` | Repo determinism invariant | PASS |

## Paper Empirical Anchors (Reference Only — Live Rollouts Not Re-run)

- 24 synthetic worlds (8 unsolvable L3), 47 training trajectories (288 turn examples).
- Correct first submissions (Qwen3.5-9B): 2/24 (8.3%) Baseline -> 15/24 (62.5%) RFT (+54.2 pp).
- Correct refusals on L3: 7/8 (RFT); false abstentions on feasible: 4/16; paired accuracy: 3/8.
- Identical-trace failed counterparts: 4 of 7 correct refusals (93002, 93009, 93010, 93011).
- Post-hoc path consistency audit on the 7 correct RFT refusals: median 4/16 paths excluded (range 2–10).

## Python, Rust & Parity Verification

- Python session unit tests (`test_counterfactual_audit.py`): `12/12` passed.
- Graduated CPU tests (`tests/test_counterfactual_audit_cpu.py`): `3/3` passed.
- Rust integration tests (`rust/tests/integration.rs`): `5/5` passed.
- Rust independent soak (seed `2026122802`, `25,000` cases): `feasible_ok=25000/25000`, `impossible_ok=25000/25000`, `target_ok=25000/25000`, `witnesses=45432/45432`, `app_b=25000/25000`.
- Python-vs-Rust parity (seed `2026122801`, `2,500` cases): exact FNV-1a64 match `147703116e0a88d1`.

## Honest Limits

- Our synthetic 24-world call logs model the trace-coverage patterns reported in Tables 2–3 (e.g., partial example check on 93001, unqueried `NEAR` on 93004, pipe-arg bug `g("-")` on 93009–93011) rather than re-executing Qwen3.5-9B bash rollouts.
- Our witness search implements the paper's exact single-entry final-stage edit family (48 disruptions + 12 repairs). As the paper notes, a negative search rules out only the edits tested.
- We do not replicate the paper's QLoRA retraining loop or measure downstream retraining gains from reviewing flagged traces.

## Legs Not Run

- **Live LLM fine-tuning & rollouts:** Qwen3.5-9B QLoRA training on 47 trajectories (288 turn examples; 19.84 GB peak VRAM) and 24-world terminal evaluation rollouts (2.07–2.43 GPU hours) were not run on this CPU-only VM.
- **Direct push via `gh-ai`:** `~/.local/bin/gh-ai auth-status` exited with code `3` (unauthenticated/unauthorized); landing falls back to the verified `git format-patch` file delivered alongside this report.

## Graduated Files

- `src/arxiv_lab/agent/counterfactual_audit.py`
- `tests/test_counterfactual_audit_cpu.py`
