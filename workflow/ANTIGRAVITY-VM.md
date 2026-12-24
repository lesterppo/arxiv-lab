# Antigravity-VM agent-track rounds — protocol

Proven 2026-12-24 with one landed round (2612.39085 SUPPORTED, C1–C6
all pass, Python 18/18 + cargo 8/8 on independent re-run, `results.json`
byte-identical, push blob-sha 10/10, zero Gemini quota). DeepSeek runs
inside the Antigravity remote VM (`devbox`); the driver dispatches,
fetches hash-verified, independently re-runs, and lands. Companion to
`GEMINI-VM.md`; driver tooling is public at
`lesterppo/antigravity-deepseek-remote`.

## Why this lane

- VM measured 2026-12-24: 4 vCPU, 15 GB RAM, 85 GB free disk,
  cargo/rustc, node, java, gcc, google-chrome, Python 3.12, direct
  unproxied internet (arXiv 200 in 0.08s, GitHub 200 in 0.65s) — vs the
  driver VM's ~1.5 shared CPU / 6 GB behind a TLS-intercepting proxy.
- DeepSeek-V4.1-Flash (`deepseek-flash`, the default) does the
  implementation inside the VM; its API key enters only via the
  Antigravity Network secret for host `api.deepseek.com` (the VM sees a
  placeholder, the proxy swaps the real key). No Gemini message is
  sent, so plan quota is untouched.
- Limits: ~11s dispatch round trip (Google terminal relay floor:
  send→exec ~4.1s, exec→return ~7.6s), no interactive TTY/stdin, no
  GPU/KVM (no Android emulator), 3-running-environments cap,
  persistence tied to the conversation, secrets only via
  Network-secret hosts. It is a Google datacenter IP, so device/IP-bound
  services may still refuse — a different refusal than the driver VM's.

## Driver loop (ds_remote.py)

1. Reset the DeepSeek session first, one session per paper:
   `python3 ds_remote.py --reset` (standalone reset fixed and
   live-verified 2026-12-24; before that it errored "task required").
2. Dispatch the task as ONE background job, not a chat of small turns:
   `python3 ds_remote.py --bg "<task>"`, then `--poll <job>` /
   `--wait <job>`. Batching is the latency lever: 20 commands in one
   dispatch took 11.1s total vs ~220s one by one. The task prompt must
   preregister 4–6 criteria with thresholds BEFORE implementation,
   require Python + Rust parity, deterministic elapsed-free
   `results.json`, and a compact final summary (verdict, per-criterion
   numbers, legs not run, artifact list + sha256).
3. Fetch artifacts via `--bash` + sha256, NOT `--poll` output: poll
   carries terminal UI noise and truncates to the last 6000 chars.
   Base64-chunk the tarball out through
   `python3 ds_remote.py --bash "<shell>"` and verify sha256 against
   the VM's claim before touching it (2026-12-24: tarball sha matched
   exactly). `--bash` is also the direct-shell mode — no model in the
   loop — for probing the VM or re-reading a file independently.
4. Independently re-run on the driver VM: Python tests, experiment
   (`results.json` must be byte-identical), `cargo test`, parity.
   Secrets-scan before landing. Never trust the VM's claimed numbers
   alone; cap the verdict at SUPPORTED if any real-world leg (e.g. the
   paper's LLM-empirical claim) was not reproduced.
5. Land: push each session file individually via `gh-ai file-write`
   (never wholesale sync), verify every file's blob SHA against the
   remote recursive tree, normalize CRLF locals to LF first. No
   `src/` graduation below VERIFIED.

## Known pitfalls

- First dispatch after a daemon restart pays ~85–90s session resume;
  repeated true dispatches are 11.1–11.4s. Warm up once, then batch.
- `--poll` truncation/noise (above) — summaries only, artifacts via
  `--bash` + hash.
- Token cost is real even at zero Gemini quota: the 2026-12-24 round
  used 17 steps, 498,177 prompt + 36,911 completion tokens. Keep the
  task prompt self-contained so the agent does not re-read the repo
  every step.
- New-environment bootstrap is blocked while 3 environments are
  running; reuse the existing conversation's VM.
- Provenance in the session README: state what DeepSeek-in-VM did vs
  what the driver re-ran, model name, step/token counts, and that
  Gemini quota was untouched.
