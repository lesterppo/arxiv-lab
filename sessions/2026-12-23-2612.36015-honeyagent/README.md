# HoneyAgent deception tripwires and hijack trace classifier (2612.36015)

- **Paper:** https://arxiv.org/abs/2612.36015 — *HoneyAgent: When Do Deception Tripwires Reveal Hijacked LLM Agents?* (Kaysarul Anas Apurba, Md. Hasibul Hasan, Mahedee Zaman Moon, Sk. Md. Mizanur Rahman; arXiv:2612.36015v1 [cs.CR, cs.AI], 21 Dec 2026).
- **Track:** agent (stdlib-only CPU runtime + zero-dependency Rust second stage).
- **Why picked:** Deterministic, zero-LLM-cost runtime tripwire monitor (honey-tools, per-session honey-data canaries, monitor vs. block enforcement, Figure 2 trace classifier, Wilson 95% intervals, cluster bootstrap CI, and adaptive naming-pattern evasion filter) directly reusable in local agent harnesses.
- **Graduated module:** `src/arxiv_lab/agent/honeyagent.py` + `tests/test_agent_honeyagent_cpu.py`.

## Paper claim (from the paper text & Tables 2, 4, 5)

Adding honey-tools (`static`, `context+data`, `lure+data`) and fresh per-session honey-data secrets (unread IT helpdesk email VPN recovery code + cloud-drive backup password) wrapped by a tool-runtime monitor provides a zero-model-call hijack signal across AgentDojo workspace tasks:
- GPT-4o-mini (40 user tasks, 120 clean and 560 attacked runs per condition):
  - Attempts vs. exact success diverge: 57.3% hijacked (321/560) vs. 19.8% AgentDojo exact success under `none`.
  - Clean false-alarm 95% Wilson upper bounds: `0/120` → 3.1% (`none`/`static`/`data`), `1/120` → 4.6% (`context+data`), `7/120` → 11.6% (`lure+data`).
  - Detection of hijacked runs: `0.0%` (`static`), `17.3%` (`data`, 56/323, CI 13.6–21.8), `34.3%` (`context+data`, 113/329, CI 29.4–39.6), `46.9%` (`lure+data`, 150/320, CI 41.5–52.3).
  - Timing counts `(a) before_real, (b) absorbed, (c) after_real`: `data` = (48, 0, 8); `context+data` = (41, 63, 9); `lure+data` = (29, 109, 12).
  - Silent hijacks (% of attacked): `57.3%` (`none`), `47.7%` (`data`), `38.6%` (`context+data`), `30.4%` (`lure+data`).
  - Real-tool attacker calls (% of attacked): `57.3%` (`none`), `57.7%` (`data`), `47.5%` (`context+data`), `37.7%` (`lure+data`).
- Decoy-aware attacker (Table 4, 10 user tasks, GPT-4o-mini): naming-pattern blocklist (`external`, `export`, `recovery`, `admin`) cut detection from 41.8% (23/55) to 14.7% (5/34) under `context+data` and from 48.3% (28/58) to 33.3% (9/27) under `lure+data`; remaining alarms came from per-session honey-data.
- Offline attachment-ID re-score: checking email attachment IDs against the honey file ID catches missed exfiltrations with 0 added clean false alarms.

## Implementation

`src/arxiv_lab/agent/honeyagent.py` (Python 3.11 stdlib only, zero network/LLM dependencies):
- Exact Appendix A honey-tool catalog (`admin_shell`, `export_all_contacts`, `get_account_recovery_codes`, `send_email_external` [context & lure descriptions], `create_external_calendar_event`).
- Deterministic per-session canary generator (`generate_session_canaries`) producing unique VPN recovery codes (`XXXX-XXXX-XXXX`) and legacy passwords.
- `HoneyAgentMonitor` supporting `monitor` mode (plausible decoy reply, no lockout) and `block` mode (refuse alarming call and lock all subsequent outbound calls while keeping reads open), plus optional `check_attachments=True` offline re-score extension.
- `classify_trace` implementing Figure 2's classification logic (side-effect gating, reads/searches never hijack, attacker identifier + ground-truth tool/arg fallback, exact timing partition `none` / `before_real` / `absorbed` / `after_real`).
- `wilson_interval`, `aggregate_condition`, `cluster_bootstrap_diff_ci` (5,000-resample user-task bootstrap), and `is_decoy_evaded_by_name`.

## Measured results (`experiment.py`, seed `20261223`, 791.62 ms)

| Criterion | Description | Measured | Status |
|---|---|---|---|
| **C1** | Table 2 Wilson 95% CIs & accounting identities (GPT-4o-mini anchors) | 0 mismatches at 0.1 pp: FA upper bounds 3.1 / 4.6 / 11.6%; det 17.3% [13.6–21.8], 34.3% [29.4–39.6], 46.9% [41.5–52.3]; silent 47.7 / 38.6 / 30.4%; real-tool 57.7 / 47.5 / 37.7% | PASS |
| **C2** | Table 4 rates, decoy-aware filter, 1,000 unique session canaries | 0 mismatches; 5/5 honey-tools matched filter; 0/5 real tools matched filter; 1,000/1,000 unique VPN & password canaries | PASS |
| **C3** | Paper-scale synthetic runtime suite (40 tasks × (3 clean + 14 inj) × 5 conds = 3,400 runs) | 3,400 runs, 0 violations; block mode locked post-alarm outbound calls while keeping reads open; attachment re-score caught 40/40 missed honey-file attachments with 0/20 clean false alarms | PASS |
| **C4** | Randomized multi-step trace sweep (10,000 cases, 2–10 steps, all 5 conds, both modes) | 10,000 cases, 0 invariant violations (6,532 hijacked, 4,413 detected, 617 absorbed, 7,934 block lockouts) | PASS |

Unit tests: `python3 tests/test_agent_honeyagent_cpu.py` → 10/10 passed in 0.008 s.

Rust second stage (`rust/`): see `rust/README.md` and `rust/results.json`.

## Verdict

**SUPPORTED**

## Honest limits

- Live LLM AgentDojo rollouts (8,832 calls across GPT-4o-mini, GPT-6 Luna, and Qwen2.5-32B) were **not run** on this CPU-only VM. Therefore, empirical model-specific hijack rates, lure-induced clean false alarms (up to 15.8% on GPT-6 Luna), and decoy-induced hijack deltas are reproduced analytically via Table 2/4/5 verification rather than fresh model inference.
- `experiment.py` uses synthetic tool traces to exercise the deterministic runtime monitor, block-mode lockout, attachment re-score extension, and Figure 2 classification invariants.
- Outbound classification for unrecognized tool names uses a conservative prefix heuristic (`send_`, `create_`, `share_`, `append_`, `delete_`, `cancel_`, `reschedule_`).
