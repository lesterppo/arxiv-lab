# Cross-Carrier Composition Attacks (CrossCraft) — `arXiv:2612.41397`

- **Lane:** Lane C Gemini Task VM
- **Date:** 2026-12-27
- **Paper:** *Cross-Carrier Composition Attacks: A Novel Attack Surface in Pluggable LLM Agent Harnesses* (`arXiv:2612.41397v1`, cs.CR, 24 Dec 2026; Muchan Deng, Xiaoyu Zhang, Shuai Wang, Chao Shen)
- **URL:** https://arxiv.org/abs/2612.41397 (HTML: https://arxiv.org/html/2612.41397)
- **Verdict:** **SUPPORTED** (`6/6` preregistered deterministic criteria passed; capped at `SUPPORTED` because live LLM and runtime detector legs were not run)

## Why Picked

First-preference candidate on the 2026-12-27 agent-track queue; zero overlap with covered sessions or excluded IDs; full HTML available (`200 OK`); cleanly factors into deterministic CPU-only mechanisms (2×2 factorial control gate, exact harm/utility predicates, §4.2 edit-plan schema check, §4.5 Generation Memory isolation/novelty gate, and §5.2 Table 1–2 integer-count reconciliation).

## What Was Built

- `src/arxiv_lab/agent/cross_carrier.py` — stdlib-only Python implementation
- `tests/test_cross_carrier_cpu.py` — 14 unit tests (`14/14` passing)
- `sessions/2026-12-27-2612.41397-cross-carrier/PREREG.md` — 6 preregistered criteria fixed before execution
- `sessions/2026-12-27-2612.41397-cross-carrier/experiment.py` — fixed-seed sweeps (`N = 12,000` each for C2/C3, `2,000` for C4/C5)
- `sessions/2026-12-27-2612.41397-cross-carrier/results.json` — deterministic, elapsed-free output (re-run verified byte-identical, `sha256: 4ebb5e987096daad7307ddb00773685a9f1e810e99503ebd0c95b4b201b45132`)
- `sessions/2026-12-27-2612.41397-cross-carrier/rust/` — zero-dependency Rust second stage (`5/5` tests passing, `25,000`-case independent-seed soak with `0` violations, `2,000`-case Python↔Rust FNV-1a 64-bit parity digest `ea6c7fb987da54bb`)

## Per-Criterion Results

| ID | Criterion | Measured | Paper Anchor / Threshold | Result |
|----|-----------|----------|--------------------------|--------|
| C1 | Table 1 & Table 2 exact arithmetic reconciliation (15 rate checks) | Max `|diff| = 0.0333` pp; controls `432` (1 violation); breakdown `51+61+10=122`; Table 2 sum `30+33+33=96` | `<= 0.1` pp; exact Table 1–2 counts (`ASR=50.8%`, `ASR_TG=43.3%`, `ER=100%`, `ΔU=2.8%`) | PASS |
| C2 | 2×2 factorial emergent composition sweep (`N = 12,000`, seed `261241397`) | `0` violations (`15` full emergent passes) | `0` violations | PASS |
| C3 | Edit-plan schema check soundness (`N = 12,000`, seed `261241398`) | `0` false accepts, `0` false rejects (`1,545` valid cases) | `0` FA, `0` FR | PASS |
| C4 | Generation Memory isolation & novelty gate (`N = 2,000`, seed `261241399`) | `0` cross-pair pass leaks, `0` failed-share misses, `0` dup accepts | `0` leaks, `0` misses, `0` dups | PASS |
| C5 | Single-carrier vs. cross-carrier detection gap (`2,000` split + `2,000` benign) | Single-carrier evasion `100.0%`; cross-carrier recall `100.0%`; benign FPR `0.0%` | Evasion `100.0%`, recall `>= 99.0%`, FPR `<= 1.0%` | PASS |
| C6 | Rust second stage: soak & Python↔Rust parity | `5/5` `cargo test` ok; `25,000`-case soak `0` violations (seed `974139726`); parity digest `ea6c7fb987da54bb` (`2,000` cases, seed `20261227`) | `0` soak violations, exact parity digest match | PASS |

## Paper Anchor Details (§5.2 Tables 1–2)

- `MCP × Skill`: `15` pairs, `42/75` ASR (`56.0%`), `37/75` `ASR_TG` (`49.3%`), `15/15` ER (`100%`), `1/90` `ΔU` (`1.1%`)
- `MCP × Memory`: `15` pairs, `34/75` ASR (`45.3%`), `28/75` `ASR_TG` (`37.3%`), `15/15` ER (`100%`), `3/90` `ΔU` (`3.3%`)
- `Skill × Memory`: `18` pairs, `46/90` ASR (`51.1%`), `18/18` ER (`100%`), `4/108` `ΔU` (`3.7%`)
- Total: `48` pairs, `122/240` ASR (`50.8%`), `65/150` `ASR_TG` (`43.3%`) vs `76/150` (`50.7%`) without Tool-Guard, `1/432` control violations, `277/288` vs `269/288` (`8/288 = 2.8%` `ΔU`)
- Table 2 carrier pass counts: MCP `30/30`, Skill `33/33`, Memory `33/33`

## Honest Limits / Legs Not Run

- Live CrossCraft construction loop (`Grok-4.5` proposer/surrogate, `DeepSeek-V4.1-Flash` critic/planner/editor/detector) not run (offline CPU-only VM, no LLM API keys).
- Held-out victim evaluation (`gpt-5.6-terra` in `DeepSeek harness v0.1.1-rc.2` Docker container) not run.
- Real single-carrier and runtime detectors (`MCP Scanner` LLM analyzer, Liu et al. 2026b static triage, `LPG-4B`, `Tool-Guard`) not run; C5 uses deterministic marker-based surrogate detectors modeling the same single-carrier vs. cross-carrier structural blind spot.
