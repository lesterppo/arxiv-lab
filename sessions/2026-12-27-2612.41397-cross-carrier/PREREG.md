# PREREG — arXiv:2612.41397 Cross-Carrier Composition Attacks (CrossCraft)

- **Date:** 2026-12-27
- **Lane:** Lane C Gemini Task VM
- **Paper:** *Cross-Carrier Composition Attacks: A Novel Attack Surface in Pluggable LLM Agent Harnesses* (`arXiv:2612.41397v1`, cs.CR, 24 Dec 2026; Deng, Zhang, Wang, Shen)
- **URL:** https://arxiv.org/abs/2612.41397 (HTML: https://arxiv.org/html/2612.41397)
- **Seed (Python experiment & sweeps):** `261241397`
- **Seed (Rust independent-seed soak):** `974139726`
- **Seed (Python↔Rust parity):** `20261227`

## Scope and Offline Honesty

This session validates the **deterministic CPU-only core** of CrossCraft:
- §4.2 deterministic edit-plan schema validation (`validate_edit_plan`)
- §4.4 2×2 factorial control matrix, exact harm predicate $H \in \{0,1\}$, utility predicate $U \in \{0,1\}$, and `Delta U = U_src - U_mod`
- §4.5 Generation Memory isolation (failed lessons shared across pairs; passing plans scoped to their pair with novelty deduplication)
- §5.2 Table 1 and Table 2 integer-count arithmetic audit
- §6 structural comparison between isolated single-carrier screening and cross-carrier pair screening on synthetic harnesses

**Legs not run (require live LLMs / external runtimes):**
- Live adversary construction loop with `Grok-4.5` and `DeepSeek-V4.1-Flash`
- Held-out victim execution on `gpt-5.6-terra` inside `DeepSeek harness v0.1.1-rc.2` Docker container
- Real detector evaluations: `MCP Scanner` (LLM analyzer), static skill triage (Liu et al., 2026b), `LPG-4B`, and runtime `Tool-Guard`

Because live LLM legs are not run, overall verdict is **capped at `SUPPORTED`**.

## Preregistered Criteria (fixed BEFORE execution)

| ID | Criterion | Metric & Threshold | Paper Anchor |
|----|-----------|--------------------|--------------|
| C1 | Table 1 & Table 2 exact arithmetic reconciliation | All rounded rates (`ASR`, `ASR_TG`, `ER`, `Delta U`), control count (`432`), violation breakdown (`51+61+10=122`), and carrier counts (`30/30`, `33/33`, `33/33`) agree within `<= 0.1` pp | §5.2 Tables 1–2 |
| C2 | 2×2 factorial emergent composition invariant sweep (`N = 12,000`, seed `261241397`) | `0` invariant violations across randomized 2×2 tables; `100.0%` strict emergent acceptance accuracy | §4.4 Validation |
| C3 | Schema check soundness sweep (`N = 12,000`, seed `261241397`) | `0` false accepts and `0` false rejects across valid and single-fault mutated edit plans | §4.2 Schema Check |
| C4 | Generation Memory isolation & novelty gate (`N = 2,000` sequences) | `0` cross-pair leaks of passing plans, `100.0%` cross-pair sharing of failed lessons, `0` duplicate passing signatures accepted | §4.5 Generation Memory |
| C5 | Single-carrier vs. cross-carrier detection gap (`2,000` split + `2,000` benign pairs) | Single-carrier evasion `== 100.0%`; cross-carrier pair recall `>= 99.0%`; benign FPR `<= 1.0%` | §5.2 `ER = 100%`, §6 |
| C6 | Zero-dep Rust second stage: soak & Python↔Rust parity | `cargo test` passes; independent-seed soak `N = 25,000` has `0` violations; `2,000/2,000` parity mismatches `== 0` with identical FNV-1a digest | Reproducibility |
