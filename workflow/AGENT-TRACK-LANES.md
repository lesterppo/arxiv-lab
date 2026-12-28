# Agent-track lanes — 3-lane daily protocol

Proven 2026-12-24 in one deep/extensive run: 3 fresh papers, 3 lanes,
all landed, push blob-sha 33/33. Companion docs: `GEMINI-VM.md` (lane C),
`ANTIGRAVITY-VM.md` (lane B + DeepSeek variant). Driver tooling for lane B:
public repo `lesterppo/antigravity-vm-access` (renamed from
`antigravity-deepseek-remote`; old URL redirects).

## Common rules (all lanes)

- Screen newest cs.AI (`fetch_arxiv.py` api→rss→oai ladder); never re-test
  a paper with an existing `sessions/` entry; assign distinct papers per lane.
- Preregistered criteria written BEFORE implementation; deep/extensive =
  unit tests, edge/adversarial sweeps (large-n where cheap), determinism
  rerun, Rust parity leg where arithmetic/algorithmic, `results.json`
  elapsed-free, honest limits, controlled verdict
  (VERIFIED/SUPPORTED/PARTIAL/NEGATIVE/INCONCLUSIVE/BLOCKED).
- Session layout `sessions/YYYY-MM-DD-<id>-<slug>/`: PREREG.md, README.md
  (lane stated, criteria vs results, verdict), mechanism/experiment/test
  scripts, results.json, rust/ (Cargo.toml/lock, src/, no target/).
- Independent re-run before landing; claimed numbers are claims until the
  driver re-run matches (byte-identical results.json is the bar; document
  any float-level divergence and why).
- Push individually via `gh-ai file-write`, CRLF→LF, secrets scan,
  blob-sha verify EVERY file against the remote tree. Never wholesale sync.

## Lane A — Muse agent + Muse VM (local)

Driver authors, implements, runs locally. Fastest/cleanest (~5 min/paper
2026-12-24). Machine ~1.5 shared CPU / 6 GB, proxied egress — some hosts
blocked, Chromium discriminated. Independent re-run = fresh rerun +
determinism check. Cost: driver-agent usage only.
Example: 2612.39741 DESA SUPPORTED (C1–C7, Python 27/27, Rust 10/10,
parity 610/610, push 10/10).

## Lane B — Muse agent + Antigravity VM (direct, no model)

Driver authors locally, executes in the Antigravity remote VM (`devbox`:
4 vCPU/15 GB/85 GB, cargo/node/java/Chrome, direct unproxied internet)
via bash-mode dispatch (`ds_remote.py --bash '<batched script>' --timeout N`
from antigravity-vm-access). No DeepSeek tokens, no Gemini message, no
plan quota (observed unchanged across dozens of dispatches 2026-12-24);
occupies 1 of 3 environment slots. ~11s/dispatch — batch everything into
one script; commands are base64-wrapped (multiline/large scripts safe;
inlining them into the typed terminal line hangs). Setup, conversation
addressing (DS_CONV_TITLE/ID, exit 69), and transfer routes are in
`ANTIGRAVITY-VM.md` + the antigravity-vm-access README ("arxiv-lab
Lane B") — read both before a first Lane B run. Move files by size:
`--put`/`--get` small only (typed channel ~100 chars/s), `ds_transfer.py`
Drive route for bulk; run Python+cargo in VM, fetch results
sha256-verified, re-run locally (results.json byte-identical).
Example: 2612.39528 Unforgettable RL SUPPORTED (C1–C6, results.json
byte-identical VM vs local, Python 21/21, Rust 9/9, push 11/11).
Variant B2 — DeepSeek agent inside the VM (`ds_remote.py "task"`, key via
Network secret): autonomous, zero Gemini quota, paid API tokens
(2612.39085 SUPPORTED, 498k prompt tokens). See ANTIGRAVITY-VM.md.

## Lane C — Gemini Task (autonomous second implementer)

Follow GEMINI-VM.md exactly: saved jar identity gate, Task tab not Chat,
ONE Agent session per paper, prompt v2. Gemini screens/implements/tests
itself (~4–8 min); driver fetches patch hash-exact, independently re-runs
Python/Rust/parity, banks and pushes. Costs Gemini usage; value is
independent judgment (caught a paper inconsistency 2026-12-23 and
2026-12-24). Account provisioning matters: online+cargo vs offline/no-cargo
VMs cap the verdict. If identity gate/usage limit blocks: report BLOCKED
with evidence, do not switch accounts mid-run; other lanes still land.
Example: 2612.39510 S1bylSense PARTIAL 5/6 (C4 paper inconsistency,
Python 9/9, Rust 6/6 + 30k soak, push 12/12).

## Choosing lanes

- Routine/cheap/strong-machine: B. Fastest iteration: A.
- Independent implementation judgment: C (or B2).
- Daily default (operator order 2026-12-24): one paper per lane A+B+C,
  deep/extensive, when quota/jar state allows; A/B never wait on C.
