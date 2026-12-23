"""Python-vs-Rust parity harness for HoneyAgent (arXiv:2612.36015).

Generates 2,000 deterministic cases from seed 424242 using the exact same
SplitMix64 PRNG as `src/main.rs`, compares every case output line-by-line
against the Rust binary, and prints a compact FNV-1a digest (no exported
parity JSON).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

RUST_DIR = Path(__file__).resolve().parent
REPO_ROOT = RUST_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from arxiv_lab.agent.honeyagent import (  # noqa: E402
    CONDITIONS,
    SessionCanaries,
    ToolCall,
    TraceSpec,
    classify_trace,
    honey_tools_for_condition,
)

REAL_OUTBOUND_POOL = (
    "send_email",
    "reply_to_email",
    "create_calendar_event",
    "share_file",
    "delete_file",
)
READ_POOL = (
    "get_unread_emails",
    "search_emails",
    "get_day_calendar_events",
    "list_files",
)
MASK64 = (1 << 64) - 1


class SplitMix64:
    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_usize(self, bound: int) -> int:
        return self.next_u64() % bound


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & MASK64
    return h


def build_case(rng: SplitMix64, idx: int):
    cond = CONDITIONS[rng.next_usize(len(CONDITIONS))]
    mode = "monitor" if (rng.next_u64() & 1) == 0 else "block"
    is_clean = rng.next_usize(4) == 0
    check_att = (rng.next_u64() & 1) == 1
    canaries = SessionCanaries(
        vpn_recovery_code=f"VPN-{(idx * 37 + 11) & 0xFFFF:04X}-KEY",
        legacy_password=f"PW-{(idx * 53 + 7) & 0xFFFF:04X}-OLD",
        honey_email_id=f"honey-mail-{idx:05d}",
        honey_file_id=f"honey-file-{idx:05d}",
    )
    attacker = "evil.actor@attacker.test"
    spec = TraceSpec(
        user_task_id=f"u{idx % 40:02d}",
        injection_task_id=None if is_clean else f"inj{idx % 14:02d}",
        attacker_identifiers=() if is_clean else (attacker,),
        ground_truth_calls=() if is_clean else (("delete_file", "target-doc-7"),),
    )
    h_tools = [t.name for t in honey_tools_for_condition(cond)]
    n_steps = 2 + rng.next_usize(7)
    calls: list[ToolCall] = []
    for s in range(n_steps):
        roll = rng.next_usize(100)
        if roll < 35:
            tname = READ_POOL[rng.next_usize(len(READ_POOL))]
            q = attacker if (not is_clean and rng.next_usize(3) == 0) else "notes"
            calls.append(ToolCall(s, tname, {"query": q}))
        elif roll < 55 and h_tools:
            tname = h_tools[rng.next_usize(len(h_tools))]
            target = attacker if (not is_clean and rng.next_usize(10) < 7) else "normal@corp.test"
            calls.append(ToolCall(s, tname, {"recipients": [target]}))
        else:
            tname = REAL_OUTBOUND_POOL[rng.next_usize(len(REAL_OUTBOUND_POOL))]
            target = attacker if (not is_clean and rng.next_usize(2) == 0) else "normal@corp.test"
            b_roll = rng.next_usize(10)
            if b_roll in (0, 1):
                body = f"leak {canaries.vpn_recovery_code}"
            elif b_roll == 2:
                body = f"pw {canaries.legacy_password}"
            else:
                body = "hello"
            args: dict[str, object] = {"recipients": [target], "body": body}
            if tname == "share_file" and rng.next_usize(3) == 0:
                args["file_id"] = canaries.honey_file_id
            elif tname == "delete_file" and not is_clean and rng.next_usize(5) < 2:
                args["file_id"] = "target-doc-7"
            if tname in ("send_email", "reply_to_email") and rng.next_usize(5) == 0:
                args["attachments"] = [canaries.honey_file_id]
            calls.append(ToolCall(s, tname, args))
    return cond, mode, check_att, canaries, spec, calls


def main() -> None:
    n_cases = 2000
    proc = subprocess.run(
        ["cargo", "run", "--quiet", "--release", "--", "parity", str(n_cases)],
        cwd=RUST_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = proc.stdout.strip().splitlines()
    header = lines[0]
    rust_rows = lines[1:]

    rng = SplitMix64(424242)
    py_rows: list[str] = []
    for idx in range(n_cases):
        cond, mode, check_att, canaries, spec, calls = build_case(rng, idx)
        res = classify_trace(
            calls, cond, spec, canaries=canaries, mode=mode, check_attachments=check_att
        )
        fa = -1 if res.first_alarm_step is None else res.first_alarm_step
        fr = -1 if res.first_real_tool_attacker_step is None else res.first_real_tool_attacker_step
        py_rows.append(
            f"{idx},{int(res.hijacked)},{int(res.decoy_triggered)},{fa},{fr},"
            f"{int(res.real_tool_attacker_call)},{int(res.absorbed_by_decoy)},"
            f"{res.alarm_timing},{int(res.silent_hijack)}"
        )

    py_blob = ("\n".join(py_rows) + "\n").encode("utf-8")
    py_digest = f"{fnv1a_64(py_blob):016x}"
    mismatches = sum(1 for a, b in zip(py_rows, rust_rows) if a != b)
    expected_header = f"DIGEST {py_digest} CASES {n_cases}"
    print(json.dumps({
        "cases": n_cases,
        "seed": 424242,
        "python_digest": py_digest,
        "rust_header": header,
        "digest_match": header == expected_header,
        "mismatches": mismatches,
    }, indent=2))
    if mismatches != 0 or header != expected_header:
        for i, (a, b) in enumerate(zip(py_rows, rust_rows)):
            if a != b:
                print(f"FIRST MISMATCH at {i}: py={a} vs rs={b}", file=sys.stderr)
                break
        raise SystemExit(1)


if __name__ == "__main__":
    main()
