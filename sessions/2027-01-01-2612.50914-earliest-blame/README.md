# 2612.50914 — When Agents Make Sensitive Access Necessary: Credit Assignment for Least-Privilege Tool Use (EarliestBlame)

- Article: https://arxiv.org/abs/2612.50914 (abstract read; the full-text
  HTML link misdirected to an arXiv login page in this run, so the
  mechanism is operationalized from the abstract anchors, stated
  honestly in `PREREG.md`)
- Lane: **B** (Muse agent + Antigravity VM direct, bash-mode dispatch;
  no DeepSeek tokens, no Gemini message into the remote conversation)
- AGENT 5 / TUNE 3 (assigned). Why picked: replay-based earliest-loss
  credit assignment for least-privilege tool use is directly reusable in
  a local agent harness (tool-order guardrails, preference construction
  from trajectories) and the core mechanism is exactly falsifiable.
- Repo fit: graduated to `src/arxiv_lab/agent/earliest_blame.py` +
  `tests/test_earliest_blame_cpu.py`.

## What was built

Stdlib-only Python mechanism (`earliest_blame.py`): workflows as
fact-mask states, actions as `(requires, adds, deletes, sensitive)`,
safe completion = non-sensitive path to the goal (BFS), trajectory
replay to the earliest safe->unsafe transition, separate prevention
pair (chosen = first step of a safe completion / FINISH, rejected =
blamed action) and recovery pair (chosen = first step of a shortest
any-action completion, rejected = premature CLOSE), plus
avoidable/post-evidence classification for sensitive access while a
safe path exists or evidence is already sufficient. `experiment.py`
runs preregistered C1–C6 (`PREREG.md`, written before implementation)
against an independent backward-fixpoint oracle and writes elapsed-free
`results.json`. Rust port in `rust/` (zero dependencies).

## Provenance (what ran where)

- Authored locally; executed in the Antigravity VM (Python 3.12.16,
  cargo/rustc 1.100.0, 4 vCPU) via bash-mode dispatch.
- Transfer: gzipped tarball (11,634 B), base64 in 6 chunks over the
  typed bash channel; sha256 verified in the VM before extraction
  (`7b6afd2e...`, matched local). No public file host, no Drive route.
- Fetched back sha256-verified: `rust/results.json`
  (`120903eb...`), `rust/Cargo.lock` (`2e31ab4a...`). VM Python
  `results.json` sha256 `6aff19c3...` equals local — byte-identical,
  and identical across a local rerun.
- Gemini quota (`agy usage`): 100% weekly remaining before and after —
  unchanged, as Lane B requires. Cost: zero model tokens.
- NOT pushed by this lane (driver serializes pushes).

## Results vs preregistered criteria

| Criterion | Measured | Pass |
|---|---|---|
| C1 pinpoint vs oracle | 12,000 randomized workflows, 0 mismatches; categories clean 4,562 / loss 410 / avoidable 974 / post-evidence 1,644 / unavoidable-access 1,093 / unavoidable-no-access 3,317 | yes |
| C2 no blame on eventual read | 0 violations (blame always the earlier loss step, non-sensitive) | yes |
| C3 pairs well-formed | 410 loss cases, 0 violations; recovery completion existed in 112, none in 298 (CLOSE preferred there) | yes |
| C4 naive vs EarliestBlame, 41 aggregate variants | naive read-penalty hits recovery open 41/41; state-blind trajectory credit nets destroy to 0 (timing indistinguishable) 41/41; EarliestBlame blames early destroy 41/41, clean on correct order 41/41, recovery credits open over CLOSE 41/41; only 1/6 core permutations is applicable (save needs the computed aggregate), 0 with loss | yes |
| C5 post-evidence distinguished | 41/41 post-evidence opens blamed on the read with FINISH preferred, no prevention pair; 41/41 unavoidable accesses get no prevention blame | yes |
| C6 determinism/edges/Rust | results.json byte-identical VM/local/rerun; Python unit tests 18 checks (VM+local); Rust 8/8 cargo tests, 25,000-case soak 0 mismatches, parity 2,500 cases digest `b9c39cf108508f7f` = Python | yes |

## Verdict: SUPPORTED

The credit-assignment mechanism reproduces exactly on our
operationalization: replay pinpoints the earliest loss of a
no-sensitive-access completion path (12k randomized cases vs an
independent oracle, 0 mismatches), blame never lands on the eventual
sensitive read when the loss was earlier, prevention/recovery
preferences are separate and well-formed, naive trajectory/read
penalties misattribute in exactly the way the abstract describes
(recovery read penalized; destroy timing invisible to state-blind
credit), and the post-evidence residual pattern (access after
sufficient evidence, the Ministral 14-run phenomenon) is classified
distinctly from prevention failures. Capped at SUPPORTED, not
VERIFIED: the paper's model-training legs were not reproduced —
Qwen2.5-14B +9.8pp and Ministral-3-8B -1.2pp completion-without-
avoidable-access over 173 tasks / 3 seeds, the 41-workflow 6-model
destruction counts, and premature closures 26->0/123. Also untested:
the paper's exact formalism and preference-training procedure (full
text unreachable this run), learned-policy behaviour, and any claim
that a real tool catalog's preconditions/effects are known accurately
enough for replay — the mechanism is only as good as the workflow
model it replays.

## Files

`PREREG.md`, `earliest_blame.py`, `experiment.py`,
`test_earliest_blame.py`, `results.json`, `rust/` (Cargo.toml,
Cargo.lock, src/lib.rs, src/main.rs, tests/, results.json, README.md).
No `target/` committed. Graduated: `src/arxiv_lab/agent/earliest_blame.py`,
`tests/test_earliest_blame_cpu.py` (8 checks, 3,000-case invariant sweep).
