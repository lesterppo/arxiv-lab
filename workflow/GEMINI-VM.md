# Gemini Task VM agent-track rounds — protocol

Proven 2026-12-23 over 6 landed rounds (2612.35337 VERIFIED, 2612.34839
VERIFIED, 2612.36344 SUPPORTED 4/5, 2612.36512 SUPPORTED, 2612.36015
SUPPORTED, 2612.36802 PARTIAL 4/5). The Gemini VM does ~90% of the work
when provisioned online; the driver orchestrates, independently re-runs,
and lands. This doc is the reusable loop for any future agent.

## Account provisioning decides everything

- **Online VM** (e.g. cyc236ha): 2 vCPU, 7.8 GiB RAM, 19G disk, Debian 12,
  Python 3.11.2, git 2.39.5, cargo/rustc pre-installed at
  `/usr/local/cargo/bin`, outbound network live. Full loop in-VM: clone,
  read paper HTML, implement Python + Rust, run all legs, format-patch on
  cloned HEAD. Task wall-clock ~350s.
- **Offline VM** (e.g. ppoppo205): shell DNS disabled, no cargo, no settings
  toggle. Python leg only (~60-70%); Rust/parity/verify must be completed
  by the driver locally, patch rooted on empty git baseline. Gemini's own
  browsing/search tools still work offline — only the shell is cut.
- Probe first (bootstrap step 0 below); never assume. The same prompt works
  on both if it branches on probe results.

## Driver loop (hermes-gem-cli)

1. Identity-gate the cookie jar before any write leg:
   `gemini.py --cookies-file <jar> --account-status` must show the intended
   account + AVAILABLE. Jars are credentials: mode 600, sole copy, values
   never printed, erase only on the owner's order. A usable jar is one
   single full-header export (pair + rotating suite, incl.
   `__Secure-1PSIDTS`); pair-only init hangs, missing-TS is UNAUTHENTICATED,
   merged jars from different moments fail. Extract and upload immediately,
   no Test/Send tap in between (rotation kills the exported TS).
2. Send one fresh Task session per paper (never reuse a conversation for a
   second paper; fetch follow-ups stay in the same conversation/VM):
   `gemini.py --cookies-file <jar> -m helium --agent-task-file PROMPT.md`
   (Task mode = featureMode 40; `-m auto` = account default). Timeout 1800s.
3. Fetch the session hash-exact, preferring git over public file hosts:
   Lane C gh-ai is authenticated in the Task VM (vault enrolled 2026-12-25,
   auth-status lesterppo). Prompt instructs Gemini to push its commits to
   branch `lane-c/<YYYY-MM-DD>-<arxiv-id>` ONLY — never main. Driver fetches
   that branch, records HEAD sha + patch sha256/size from the reply, and
   verifies they match before touching it. Fallback if gh-ai auth fails in
   the VM: previous tmpfiles.org route (`--agent-fetch-via auto`, sha256+
   size verified; `parts` for offline/private). After landing (step 5),
   driver deletes the lane branch; a leftover lane-c/* branch means the
   session was never landed — treat as unlanded, not as a result.
4. Independently re-run: Python unit tests, experiment (results.json must
   match except elapsed — better: prompt forbids elapsed fields), Rust
   `cargo test`, independent-seed verify soak, Python-vs-Rust parity digest.
   Secrets-scan the patch. Never trust the VM's claimed numbers alone.
5. Land: apply to staging, push each file individually via
   `gh-ai file-write` (never wholesale sync — it pushes `rust/target/` and
   stale diffs), verify every file's blob SHA against the remote recursive
   tree. Do not overwrite `src/arxiv_lab/__init__.py` /
   `src/arxiv_lab/agent/__init__.py`; never push `target/` or `__pycache__/`.

## Prompt template (v2, round 7+)

Improvements over v1 (rounds 4-6): mandatory `[file-tag:]` line (round 6
omitted it, pointer `files: []`), machine-readable final JSON block,
elapsed-free `results.json` for byte-identical re-runs, explicit
"discrepancy is a finding, not a failure to hide" rule (round 6 C1),
candidate-screening criteria stated up front.

```text
You are running one arxiv-lab agent-track session on this VM. Work
autonomously to completion; do not ask questions.

STEP 0 — BOOTSTRAP (before any paper work). Run and report:
  pwd; uname -a; nproc; free -h; df -h .; head -3 /etc/os-release;
  python3 --version; git --version; cargo --version; rustc --version
  git ls-remote https://github.com/lesterppo/arxiv-lab HEAD
  curl -sI https://arxiv.org/abs/<candidate> | head -1
If cargo is missing AND network works, install rustup minimal profile and
report versions. If network/DNS is disabled, say so plainly, work stdlib-
only on an empty local git root, and do NOT create __init__.py files.
Never fake a leg you could not run; name it under "legs not run".

STEP 1 — PAPER. Clone arxiv-lab (if network), read AGENTS.md/WORKFLOW.md,
check sessions/ + src/ for coverage. Pick ONE new agent-track paper:
prefer <candidates in order>; skip any that needs live LLM/API/GPU runs
with no deterministic CPU-only mechanism, and screen newest cs.AI instead.
Excluded (already covered): <list>. Read the full text
(arxiv.org/html/<id> when reachable); quote exact anchor numbers.

STEP 2 — IMPLEMENT. Stdlib-only Python in src/arxiv_lab/agent/<name>.py,
unit tests in tests/test_<name>_cpu.py, session dir
sessions/<YYYY-MM-DD>-<id>-<slug>/ with experiment.py, results.json,
README.md. Preregister 4-6 criteria with thresholds BEFORE running;
fixed seed; >=10,000-case randomized invariant sweep. results.json must
be deterministic: NO elapsed/timing fields (driver re-run must be
byte-identical). A criterion that fails because the PAPER is internally
inconsistent is a finding: document the discrepancy with exact numbers,
do not tune thresholds to force a pass.

STEP 3 — RUST SECOND STAGE. Zero-dependency crate in the session's rust/
(Cargo.toml, Cargo.lock, src/lib.rs, src/main.rs, tests/, README.md).
cargo test must actually run; independent-seed verify soak >=20,000
cases; Python-vs-Rust parity >=2,000 seed-generated cases with a compact
FNV-1a digest (no exported parity JSON). If cargo is unavailable offline,
still ship the Rust source and name the leg not run.

STEP 4 — PATCH + REPORT. git format-patch on cloned HEAD (or empty root
offline), patch file OUTSIDE the clone, <600KB, no target/, no
__pycache__, existing __init__.py untouched. Final reply must contain:
  [file-tag: <patch-filename>]
  bootstrap report, paper pick + why, verdict
  (VERIFIED/SUPPORTED/PARTIAL/NEGATIVE/INCONCLUSIVE/BLOCKED — cap at
  SUPPORTED if any real-world leg was not run), per-criterion table with
  measured vs paper anchor, legs not run, patch filename/size/sha256,
  commit list, full file list, and a final JSON block:
  {"verdict": "...", "paper": "2612.xxxxx", "patch": "<name>",
   "patch_bytes": N, "patch_sha256": "...", "files": [...],
   "python_tests": "a/b", "rust_tests": "c/d",
   "parity_digest": "...", "criteria_passed": "x/y",
   "branch": "lane-c/...", "head_sha": "...", "ghai_auth_exit": 0}
Push your commits to branch lane-c/<YYYY-MM-DD>-<arxiv-id> using gh-ai
(~/.local/bin/gh-ai; run `gh-ai auth-status` first and report its exit code,
never print any token). Do NOT push to main and do not open a PR: the driver
fetches the branch, independently re-runs everything, and lands to main
itself. If gh-ai auth-status fails, say so plainly and fall back to the
patch-file + [file-tag:] route above.
```

## Progress / chain-of-thought extraction

Task turns stream short progress labels in candidate[37] (`thoughts`),
e.g. "Preparing your command execution on the system", "Executing your
terminal commands for the repository steps", "Running exact bash
commands to check output verification" (live 2026-12-23). Limits:

- Labels are coarse phase markers, NOT a full chain-of-thought, and the
  actual shell commands/outputs inside the VM are not exposed by any
  RPC — script-level progress only exists if the prompt makes the agent
  report it (bootstrap report, per-criterion table) or write a log file
  the driver fetches.
- Only the FINAL label survives post-hoc (`--fetch-latest` thoughts;
  `--read-chat` serves only the latest turn for Agent conversations,
  limit/cursor do not page further — probed 2026-12-23).
- Capture live: hermes-gem-cli `--agent-task` streams the turn and
  writes `<reply>.progress.json` ([{t: elapsed_s, label}...], deduped);
  pointer carries `progress` + `progress_steps`.

## Known pitfalls

- Usage limit error 1173 after many long turns; resets ~01:15 HKT. Fetch
  follow-ups count against it — fetch promptly, don't chat.
- Retrieval is the bottleneck (~350s for 117KB). Keep patches lean:
  seed-generated parity, no large JSON vectors (round 3 draft was 1.37MB).
- Model registry is account-localised (ppoppo205: only `gemini-自動`;
  `-m helium` fails clearly there, `-m auto` is safe everywhere).
- VM state persists per account across tasks; one session per paper avoids
  cross-contamination. Files persist across turns in one conversation.
