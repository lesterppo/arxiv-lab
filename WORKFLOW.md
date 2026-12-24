# arxiv-lab daily read-and-test — replicable workflow (v3, 2026-10-15;
training-track protocol updated 2026-10-25 to hermes-colab-cli `train`)

This document lets **any AI agent, on any machine**, replicate the daily arXiv
screen-and-test job from this repo alone and continue the task. It is the
portable form of the operator's cron protocol; keep it in sync when the
protocol changes.

## 0. Purpose

Every day: screen the newest arXiv cs.AI papers, pick the 1–2 most
prospective **testable** articles on AI agents and model training/fine-tuning,
run **live tests**, and bank one session per tested article in this repo —
a growing library of **verified mechanisms with honest verdicts** (including
clean negatives). Fit every step to that purpose: no theater runs, no silent
skips, no unverified pushes.

## 1. Prerequisites

- Python ≥ 3.10. Workflow scripts (`workflow/`) are **stdlib only**.
  Library tests need `numpy` only for some modules (they skip gracefully).
- GitHub write access to this repo: `gh` CLI authenticated, or
  `GITHUB_TOKEN` env var for `workflow/verify_push.py`.
- Network access to arXiv (`export.arxiv.org`, `arxiv.org`,
  `rss.arxiv.org`, `oaipmh.arxiv.org`).
- Optional, training track: a ~16 GB GPU (reference: free Colab T4) and
  the `hermes-colab-cli` wrapper (`colab.py train` — reference path, see
  §4.5). Never call the raw `google-colab-cli` package directly: its
  google-auth transport ignores proxy env and falls into interactive
  OAuth on token expiry, and its `sessions` output brackets names
  (`[name]`), which a naive parser keeps verbatim.
- Optional, model-backed validation: any OpenAI-compatible chat endpoint;
  the key enters via **env var only**, never files, never logs.

## 2. Schedule and idempotency

- Run **once daily** (reference schedule: 12:20 Asia/Hong_Kong).
- **First step, every run:** list `sessions/` for entries starting with
  today's date (`YYYY-MM-DD` in the operator's local timezone). If any exist,
  a same-day run already happened — do NOT re-run; summarize the day from
  the session READMEs and stop.
- An explicit operator instruction to run overrides the check, but **never
  re-test an article that already has a session** — pick different papers.

## 2.5 Agent-track lanes

Daily agent track runs 3 lanes (operator order 2026-12-24): A Muse+Muse VM,
B Muse+Antigravity VM (direct, no quota/API), C Gemini Task. Full protocol:
`workflow/AGENT-TRACK-LANES.md` (+ `GEMINI-VM.md`, `ANTIGRAVITY-VM.md`).

## 3. Verdict vocabulary (controlled — exactly one per tested article)

- **VERIFIED** — core claim reproduced end-to-end with measured numbers.
- **SUPPORTED** — reproduced directionally / at bounded scale; stated limits.
- **PARTIAL** — some claims tested, remainder blocked; resume state recorded.
- **NEGATIVE** — honest negative: claim did not reproduce under a fair test.
- **INCONCLUSIVE** — the test design could not discriminate (ceiling effect,
  broken operationalization, …); say exactly why.
- **BLOCKED** — no fair test was possible (infra/auth/reclamation); scripts
  staged, resume state recorded.

A PARTIAL/BLOCKED training track is a valid day outcome, never a run failure.

## 4. Steps

### 4.1 Fetch — `workflow/fetch_arxiv.py`

```bash
python3 workflow/fetch_arxiv.py --days 3 --max 200 --out papers.json
```

Three-tier ladder, first source that yields in-window papers wins:

1. `api` — arXiv API `search_query=cat:cs.AI`, `sortBy=submittedDate`
   descending, `max_results=200`, hosts `export.arxiv.org` → `arxiv.org`;
   filter locally by Atom `published` to the last `--days` days.
   **Never** use a `submittedDate:[...TO...]` range query (HTTP 500).
2. `rss` — `https://rss.arxiv.org/rss/cs.AI`. Announcement-fresh, but
   legitimately **empty on Sat/Sun**.
3. `oai` — OAI-PMH `ListRecords`, `metadataPrefix=arXiv`, `set=cs:cs`,
   `from`/`until` = window; follow `resumptionToken`; drop records whose
   `created` date is > 30 days old (metadata churn).

Retry ladder on 429/5xx with exponential backoff, honour `Retry-After`.
Etiquette: ≥ 3 s between calls, `User-Agent:
arxiv-gem-digest/1.0 (+https://github.com/lesterppo/arxiv-gem-digest)`.
The script prints the serving source — **tag the day's report with it**
(e.g. `(OAI fallback)`). If every tier errors, exit 2: record the outage as
BLOCKED, never a green "nothing new".

### 4.2 Dedup — `workflow/covered_ids.py`

```bash
python3 workflow/covered_ids.py --remote --out covered_ids.txt
```

Builds the covered arXiv-id set from `sessions/` directory names **and**
the repo's remote tree (ids normalized, version suffix stripped), one id per
line. **Skip covered ids before reading abstracts.**

### 4.3 Screen + score

Read titles/abstracts yourself; score each candidate **AGENT** and **TUNE**
1–5:

- **AGENT** — applicability to building/improving a *local AI-agent
  harness* (tool calling, memory, agent loops, multi-agent orchestration,
  evals, web/software agents, code gen). 5 = directly reusable on a local
  harness.
- **TUNE** — applicability to *small open-weights model fine-tune/training*
  that fits a single free Colab T4 (16 GB VRAM) or small local GPU.
  5 = practical on a free T4. A method needing a GPU cluster is TUNE-low —
  never force it into a T4 recipe.

Pick the **1 or 2 most prospective TESTABLE** articles — prefer one agent +
one training article when both clear the bar (**AGENT/TUNE ≥ 4**).
Tie-breakers, in order: **(a)** testable within the run budget (CPU or one
GPU session), **(b)** repo fit (a fine-tune method adaptable to a daily
QLoRA harness is strongly TUNE-relevant; agent mechanisms that generalize
beyond one benchmark are strongly AGENT-relevant), **(c)** novelty vs
near-misses. Record **near-misses** (id, title, AGENT/TUNE, one line why not
picked) in the run log so a later day can reconsider without re-screening.

### 4.4 Live test — agent track

Implement the paper's core mechanism as a module under
`src/arxiv_lab/<area>/` following `AGENTS.md` (stdlib + numpy only,
portable, no secrets, no network at import; docstring cites the arXiv ID +
one-line claim). Write a **deterministic CPU test** under `tests/`
reproducing the core claim with measured numbers and assertions.
Model-backed validation via an OpenAI-compatible endpoint is allowed;
keep any credential shim out of the repo.

**Standing rule (2026-11-01, Peter's order: Rust second stage for the
agent track): after the Python version is verified (CPU test passes),
build a Rust version of the same mechanism, run a live extensive test
on the Rust version, and upload it under the session's `rust/`
subsession (see §4.6). The Python version stays the primary verdict
carrier — the Rust version never replaces it, and a failed Rust leg
never overturns a Python verdict.**

- **Gate:** only after the Python CPU test passes. If the Python test
  fails or the verdict is NEGATIVE/INCONCLUSIVE, there is no Rust leg
  that day; record why and move on.
- **Scope:** port the mechanism module itself (pure logic, deterministic
  CPU behaviour). Model-backed, network, GPU, or heavy numpy/scipy parts
  are out of scope for the Rust leg: if the mechanism cannot be ported
  fairly, record the Rust leg as BLOCKED with the exact reason and the
  staged scripts, instead of forcing a bad port.
- **Live extensive test (minimum, all run live, not just asserted):**
  (1) a `verify` command/binary that mirrors the Python test's
  experiments and assertions; (2) unit tests for each mechanism;
  (3) deeper tests adapted to the mechanism — property sweeps over
  random inputs/budgets, exhaustive + random sequences checked against
  an oracle where the mechanism has one, a soak at a scale the Python
  test does not reach, and thread-identity where the code is stateless;
  (4) a Python-vs-Rust parity sweep on random cases (byte counts,
  signatures, key outputs — 0 mismatches required for a parity
  VERIFIED claim; any mismatch is a failure to investigate, not a
  rounding difference to wave through).
- **Known-divergence rule:** document every deliberate divergence
  from Python (e.g. truncation edge cases) in the subsession README;
  undocumented divergences fail the Rust leg.
- **Upload:** only the Rust source, tests, Cargo files, README and
  results — never `target/`, never a binary, never secrets. Secrets-grep
  first (§4.7), push, then blob-sha verify (§4.8).

First example: Mingbird harness trio (arXiv:2610.02001),
`sessions/2026-11-01-2610.02001-mingbird/rust/` — 17/17 cargo tests,
500 loop + 200 prefill parity cases with 0 mismatches.

**Optional model-backed subject — Inkling 2 Mini (added 2026-11-25,
Peter's order; current workflow and defaults otherwise unchanged).**
`thinkingmachines/Inkling-2-Mini` (26.4B total / 3.4B active looped MoE)
may serve as the model-backed validation subject for an agent-track
article **only when it fits that article**: the paper needs live-LLM
tool use / multi-step agent behaviour on Colab, the test fits one T4
session, and the context need is ≤ 16k tokens. Serve it from the
`inkling-2-mini-iq3` recipe in `lesterppo/colab-llm-deploy`
(`proven_t4` 2026-11-24; Unsloth UD-IQ3_XXS via llama.cpp b12669).
It is **not** a default and never replaces the standing picks.
Measured behaviour (not vendor claims): tool calling 5/6 single-turn;
agentic batteries 13/14 then 39/41 corrected — strong on multi-step
tool loops, error recovery, planning, memory, belief update; weak on
loop termination for open-ended "cheapest/best" searches, so the
harness must add a turn cap plus a "report what you have" instruction,
and debug tasks need a "state the fix first" instruction. Harness
limits to respect: ctx 16384 max (32768 OOMs on T4); decode 23.6 tok/s
with slow prefill on long prompts; reasoning traces count against
`max_tokens` (use generous budgets); tests ran at temp 0 vs the
vendor default 1.0; forced `tool_choice` in dict form fails; vision
needs the mmproj flag passed manually (driver has no mmproj support);
tunnel 403s from VM egress, so test traffic runs VM-side over
localhost. Evidence:
`lesterppo/colab-llm-deploy/docs/inkling-2-mini-deep-test.md`,
`docs/inkling-2-mini-agentic-test.md`,
`docs/inkling-2-mini-agentic-test-ext.md`. **Training track:
do NOT use it** — the 2026-11-24 QLoRA feasibility probe came back
RED (transformers dequantizes the native NVFP4/MXFP8 checkpoint to
~48 GB bf16 on load, before any training step; also needs
transformers git main, conflicting with the track's <5.0 pin).

### 4.5 Live test — training/fine-tuning track

Run on a ~16 GB GPU (reference: Colab T4) via the `hermes-colab-cli`
wrapper's `train` command — **this is the primary path** (proven end to
end 2026-10-25, ToolSelect verify5: DONE, full run ~2h50m):

**Standing rule (2026-11-01, Peter's order: "use colab for training
track"): the training track MUST run on Colab (T4 GPU). A CPU-only
test does not satisfy the training track — CPU estimator checks may
supplement a Colab run but never replace it. If the Colab run cannot
complete, the carry-over rule below applies (PARTIAL/BLOCKED with
resume state) — never silently bank a CPU-only session as the
training-track result.**

```bash
python3 colab.py train --driver <script> --rotate \
  --results /content/<metrics.csv> --out-dir <session-dir> \
  --env KEY=VALUE ... --done-marker "DONE. metrics" \
  --poll 120 --monitor-timeout 14400 --json
```

`train` houses the whole run: account rotation, proxy-aware token
refresh, session create with a kernel health check and cross-account
retry on gpu-unavailable/provision failure, driver upload, detached
launch, supervised monitoring, result download, and an honest outcome in
`<out-dir>/train-run.json`: DONE / RECLAIMED / DIED / TIMEOUT /
PROVISION_FAILED. The driver must print the done-marker on completion
(or pass `--done-marker`) and write metrics CSVs to /content.
**Print the done-marker as the driver's very last line** — the monitor
greps the whole log for it, but a long block printed after the marker
once hid it from a tail window and misclassified a completed run as
DIED. Use `--registry-file` for an isolated session registry when
another agent shares the VM/CLI state.

**Account rotation (standing rule, set 2026-10-24): change the Colab
account every day for training-track testing — never run two days in a
row on the same account.** Pool, in order: ppoppo205 → cyc236es →
kyu008008 → kyu009009 → cyc236ha → back to ppoppo205. NEVER touch
cyc236de / cyc236hk (another agent's accounts). `train --rotate` reads
the last-used account from the rotation state file, picks the next one,
and writes the state back; if creation falls back to another account,
`train` rewrites the state to the account that actually ran — verify the
state file after the run, because the next day's pick depends on it.

**Monitor deaths do not kill the run.** The driver runs detached on the
VM, independent of the monitor. If the monitor process dies (runtime
restart, shell kill), re-attach with `train --watch-only --pid <pid>`
using the same session, registry file, results, out-dir, and
done-marker; the watch run classifies DONE/DIED/RECLAIMED, downloads
results, and tears the session down. The driver PID lives in
`<out-dir>/train-run.json`.

**Token refresh is the wrapper's job.** Every wrapper call refreshes
the token pre-flight when expiry is near (Google access tokens live
3600s, not extendable; refresh tokens are long-lived). If refresh ever
fails with `invalid-grant`, the refresh token is dead — the run needs a
fresh browser OAuth code flow, never a faked session.

Colab driver quirks: `pip uninstall -y torchao` right after pip
installs (Colab ships torchao 0.10; peft needs > 0.16, else ImportError
at `get_peft_model`); bf16 not fp16; size adapters from
`out_features`/`in_features`; rollouts in `model.eval()`. **Model rule
(standing rule, set 2026-10-27, refined the same day): the agent picks
the model by its own judgment for each article's test — not by any
previous fixed order.** Preference: the latest model that feasibly
fits — latest generation, size-fit to T4, right for the test type.
Hard floors (still binding): current-generation families only
(October 2026: Qwen3/Qwen3.5, Gemma 4, Ministral 3, Granite 4.x class);
Qwen2.5, Llama 3.1, Gemma 3, Phi-4 retired; weight-update tests use
the 8–9B class under NF4 QLoRA (r=16/alpha=32, bf16, transformers<5.0),
1.5B and 0.5B classes retired; budget pressure is absorbed by
shrinking the EXPERIMENT, never the model. Feasible means: fits the
T4 budget, matches the test type (trainable safetensors/transformers
base for weight updates, never GGUF-only; scorer properties measured
that day for a frozen scorer/judge; `qwen3-vl-8b-q4` for vision), and
— for a model not yet proven on T4 — a GREEN T4 live test before it
carries a verdict run. **Standing picks as of 2026-11-25 (probe rounds 2026-11-24/25, all GREEN
on the NF4 QLoRA training gate, one real step, T4): default stays
Qwen3.5-9B.** First alternate **Alpie Seed 9B** (`169Pi/Alpie_seed`,
9.41B, Apache 2.0) — prefer for reasoning/code papers: NF4 load 7.12 GB,
step 3.0 s, loss 0.2303, peak 7.57 GB; reasoning 8/8, tool-JSON 2/3.
Keep Qwen3.5-9B as default until a head-to-head training run exists.
**TwIL-8B** (`webAI-Official/TwIL-8B`, 8.79B) — reasoning-paper
specialist only: lightest footprint (load 5.36 GB, peak 5.85 GB, step
6.7 s, loss 0.1178), reasoning 7/8, Chinese 3/3; license is webAI
Non-Commercial 1.0 (research/education only), never the general default.
**SenseNova Loop-9B** — out of rotation, research-only for
looped-architecture papers: gate GREEN (load 7.35 GB, peak 8.42 GB,
step 15.2 s) but reasoning 4/8 and 1.7 tok/s; budget 2–6× a Qwen3.5-class
run. Smaller arms, both GREEN: **Qwen3.5-4B** is the 4B general ablation
arm (load 2.91 GB, peak 3.33–3.58 GB, capability 18/21, tool-JSON 3/3,
reasoning 5/8, needle 8k PASS; DeltaNet LoRA proven — all 248 LoRA B
params nonzero grads with torchao uninstalled and conv1d dropped);
**LFM3-1.7B** is the size/agent arm (load 1.20 GB, peak 1.44 GB, step
0.9 s, reasoning 7/8, needle 8k PASS, 18.0 tok/s; needs
`trust_remote_code`, torchao uninstalled, and score tools in its native
`<tool_call>` format — the 13 depthwise conv kernels stay frozen).
**Dory 4B** and **MiniCPM5-2B** are GREEN on the gate but have no rotation
place (Dory: reasoning 4/8, 5.1 tok/s, needs transformers git main;
MiniCPM5: capability 15/21, dominated on every axis); MiniCPM5 is
fallback only if both Qwen3.5-4B and LFM3 are unavailable.
Cross-cutting: needle 8k via transformers generate OOMs on a T4 for
every 8–9B model (SDPA math path on sm_75) — long-context eval for 8–9B
needs llama.cpp/vLLM or chunked attention, while all four smaller models
passed 8k; shipped torchao 0.10.0 breaks any LoRA target list containing
a Conv1d — uninstall it or drop the conv target. Evidence:
`~/workspace/small-model-probes/*/VERDICT.md` and `STATUS.md`.
**Sigma (NVIDIA Nemotron-Labs-Sigma, continuous diffusion LM, probed
2026-11-25 — not autoregressive): 3B-instruct is research-only for the
agent track and RED for training** — capability 17/21, but only on
transformers 4.55.4 + a `schedule_parameterization` override (the shipped
config omits it, so the model denoises over the wrong log-SNR range; as
shipped on 5.22.1 it scores 2/21 degenerate text); 2.1 tok/s, load
7.14 GB, tool-JSON 3/3, reasoning 6/8, needle 4k PASS / 8k OOM. Training
fails outright: `forward()` raises `NotImplementedError`, no causal loss,
no `lm_head`, no shipped training code; frozen scorer impossible (no
logprobs). **8B-instruct is RED on both tracks** — no working T4
configuration: bf16 pure-GPU OOMs (16.99 GB weights), CPU-offload bf16
degenerate at 0.3 tok/s, NF4 crashes on the first denoising step (the
repo's sampling code reads `.weight.float()` on a `Params4bit`). All probe
scripts from the 2026-11-24/25 rounds (shared harness + per-model runners,
including `sigma-3b/` and `sigma-8b/`) live in `lesterppo/colab-llm-deploy`,
`training-probes/` — the 8B scripts document a RED path, not a working
recipe. Evidence: `~/workspace/small-model-probes/sigma-*/VERDICT.md`.
Frozen scorer
default: `qwen3.5-9b-q4` (proven_t4). Paper-fit exception: a
paper-specific small/old model may run only as an ADDITIONAL arm
alongside a mandatory current-generation 8–9B arm. Keep runs bounded
(tiny data, few steps). **Never fake a GPU run** — with no
GPU, stage the self-contained script and report BLOCKED.

**Carry-over rule:** the training track is an independent phase. If the
GPU run is reclaimed, OOMs, or is still executing at report time: stage
the scripts + CPU checks, record verdict PARTIAL or BLOCKED with the
**exact resume state** (what completed, script paths, how to resume),
and report — the day still succeeds. Fall back to manual wrapper steps
(`new` + health check + upload + detached launch + poll) only if
`train` itself fails.

**Automatic model fallback (standing rule, set 2026-11-05, Peter's
order): if a training-track Colab run ends BLOCKED (OOM, provision
failure, reclamation before completion, or any other no-fair-test
outcome), automatically make ONE fallback attempt with a different
model picked by the agent — normally the next smaller proven model
(e.g. Qwen3-8B when Qwen3.5-9B blocks) — plus the experiment-shrink
fixes for the failure cause, in the same run, without waiting for
Peter's fresh instruction. This supersedes the earlier one-attempt
rule for BLOCKED training sessions. If the fallback attempt also
blocks, record BLOCKED with exact resume state and stop — no further
automatic attempts that day.

### 4.6 Record — one session per tested article

`sessions/YYYY-MM-DD-<arxivid>-<slug>/README.md` containing: article link,
why picked, what was built, results + **exactly one controlled VERDICT**,
honest limits — plus the article-specific code/tests/GPU scripts.
Mechanisms that come out VERIFIED/SUPPORTED graduate to
`src/arxiv_lab/<area>/` + a CPU test. For agent-track articles, the
Rust second stage (§4.4) lives in a `rust/` subsession under the same
session folder: `rust/Cargo.toml`, `rust/src/`, `rust/tests/`,
`rust/README.md`, `rust/results.json` — no `target/`, no binaries.

Also keep a **per-day run log** (see `workflow/runlog_template.md`): screen
summary, picks, near-misses, per-track verdicts + key numbers, push
verification count.

### 4.7 Push

Push the day's session files + graduated `src/`/`tests/` files to this repo.
**Secrets-grep every file first** (`workflow/verify_push.py` does this);
abort the push on any hit. Never commit secrets, credentials, tokens, or
credential shims.

### 4.8 Verify — `workflow/verify_push.py`

```bash
GITHUB_TOKEN=... python3 workflow/verify_push.py
```

Compares local git blob-shas against the repo's recursive tree API;
re-push anything missing inside the run and report the **verified file
count**. Never report "push successful" from a push call alone.

### 4.9 Report

The day's picks (id, title, AGENT/TUNE, track), one controlled verdict each
with key measured numbers, session paths, serving fetch source, and anything
blocked/carried over with resume state. If arXiv is unreachable everywhere
or nothing testable clears AGENT/TUNE ≥ 4, still record the day: screen
notes + why nothing was tested, verdict BLOCKED — **never silently skip**.

## 5. Repo conventions (summary of AGENTS.md)

- **No secrets in this repo, ever.** Keys via env vars only.
- Portable Linux; stdlib only (+ numpy optional); no network at import time.
- Keep public API names stable; numpy-guarded modules degrade gracefully.
- Findings flow one way: experiments validate → `src/arxiv_lab/` implements.
