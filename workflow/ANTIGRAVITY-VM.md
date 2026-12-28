# Antigravity-VM agent-track rounds — protocol (Lane B + B2)

Lane B of the agent track (`AGENT-TRACK-LANES.md`): the driver agent
authors a preregistered paper test locally and executes it in the
Antigravity remote VM. **Lane B direct uses no model at all** —
bash-mode dispatch only, zero Gemini quota, zero DeepSeek tokens.
Variant B2 lets DeepSeek implement inside the VM (paid API tokens,
still zero Gemini quota). Driver tooling is the public repo
**`lesterppo/antigravity-vm-access`** — its README ("Setup",
"arxiv-lab Lane B") and `AGENTS.md` are the setup contract; this
file is the lane protocol that sits on top of it. Keep the two in
sync: tool behaviour changes land there first, lane rules here.

Proven: 2026-12-24 B2 round (2612.39085 SUPPORTED, results.json
byte-identical, push 10/10); Lane B direct rounds since, latest
2026-12-28 (2612.41297 PACT VERIFIED, VM/local results.json
byte-identical, Rust parity in VM, push 10/10, quota unchanged).

## Setup (once per driver machine)

1. Clone `lesterppo/antigravity-vm-access`; install the Antigravity
   CLI (`agy`) and sign in. A remote conversation with a **running
   environment** must already exist (3-running-environments cap;
   reuse, don't create).
2. Address that conversation: `export DS_CONV_TITLE="<title
   substring>"` or `DS_CONV_ID="<id>"`. Most-recent `/resume` can pick
   a conversation without an environment, where bash mode refuses —
   exit **69**, fast. **Never send a Gemini chat message to wake
   one**; pick a conversation whose environment is running.
3. B2 only: DeepSeek key via Antigravity Settings → Environments →
   Network secrets (host `api.deepseek.com`, placeholder
   `DEEPSEEK_API_KEY`), then `python3 ds_remote.py --install`
   (sha256-verified, probe must return `key_source: env`). The key
   never enters the VM or any repo.
4. Bulk transfer only: `ds_transfer.py` needs a Drive folder shared
   (writer) with the VM `gdrive` account, `DS_TRANSFER_FOLDER=<id>`
   exported locally (never committed), and `gdrive auth login` done
   interactively in the VM terminal. Preflight fails fast with
   instructions until both hold.
5. Warm up: `python3 ds_remote.py --status` pays the one-time resume
   (~85s typical, up to ~6 min observed); later dispatches ~11s.
   Check `agy usage` before/after a round — Lane B/B2 must leave
   Gemini quota unchanged.

## Why this lane

- VM measured 2026-12-24: 4 vCPU, 15 GB RAM, 85 GB free disk,
  cargo/rustc, node, java, gcc, google-chrome, Python 3.12, direct
  unproxied internet — vs the driver VM's ~1.5 shared CPU / 6 GB
  behind a TLS-intercepting proxy. Rust parity legs run here when
  the driver machine has no cargo.
- Limits: ~11s dispatch round trip, no interactive TTY/stdin, no
  GPU/KVM, persistence tied to the conversation, secrets only via
  Network-secret hosts. Google datacenter IP: device/IP-bound
  services may still refuse.

## Driver loop

1. Screen + preregister per `AGENT-TRACK-LANES.md` common rules
   (fresh cs.AI, distinct paper, criteria before implementation).
2. Batch everything into ONE `--bash` script per VM step
   (`ds_remote.py --bash '<script>' --timeout N`); commands are
   base64-wrapped by the daemon, so multiline scripts are safe.
   Exit codes mirror the remote command (timeout 124, env-less 69).
   Long output is fetched in 25-line ranges past the TUI collapse
   limit; text-through-TUI limits apply (binary, >220-col lines,
   exact leading whitespace) — files move as files, not output.
3. Move files by size: `--put`/`--get` small only (typed channel
   ~100 chars/s; 4KB put measured 91s; a 14.6KB tarball timed out
   at 600s on 2026-12-28). Bulk: `ds_transfer.py` Drive route, or a
   sha256-verified public file host for public-bound session code
   (state the exposure in the session README). Verify sha256 on
   every fetch; a missing remote file must fail, never return stale
   bytes.
4. B2 instead of step 2: `--reset`, then ONE `--bg "<task>"` job,
   `--poll`/`--wait`. The task prompt preregisters criteria, requires
   Python + Rust parity, deterministic elapsed-free `results.json`,
   and a compact summary. Fetch artifacts via `--bash`/`--get` +
   sha256, never `--poll` output (UI noise, 6000-char truncation).
5. Independently re-run on the driver machine: tests, experiment
   (`results.json` byte-identical is the bar), parity. Secrets-scan
   before landing. Cap the verdict at SUPPORTED if a real-world leg
   was not reproduced; name every unproven leg.
6. Land: session files individually via `gh-ai file-write` (never
   wholesale sync), blob-sha verify every file against the remote
   recursive tree, CRLF→LF first. Session README states lane,
   provenance (what ran where), quota before/after, transfer route.

## Known pitfalls

- Daemon restart pays resume again; a wedged dispatch holds the
  daemon lock — `--stop-daemon` + restart beats queueing behind it.
- `--poll` truncation/noise — summaries only, artifacts by hash.
- B2 token cost is real at zero Gemini quota (2026-12-24: 498k
  prompt tokens). Self-contained task prompt, one session per paper.
- New-environment bootstrap blocked while 3 environments run.
- Public-repo privacy: noreply commit identity, no account names,
  folder IDs, or machine paths in session files or tooling commits.
