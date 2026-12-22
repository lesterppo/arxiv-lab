"""Python-vs-Rust parity check on 2,500 randomized cases (1,250 P1 + 1,250 P2)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))

from arxiv_lab.agent.recovery_eval import (  # noqa: E402
    MethodStats,
    SplitMix64,
    check_prop1,
    first_change_price,
    match_additive_to_ratio,
    matched_and_extra,
    recommend_additive,
    recommend_ratio,
    reordering_bound,
    score_exact_match,
    score_precision,
    upper_left_hull,
)

PARITY_SEED = 777_666_555
N_P1 = 1250
N_P2 = 1250


def fmt_u32_list(xs):
    return ",".join(str(x) for x in xs)


def main() -> None:
    rng = SplitMix64(PARITY_SEED)
    in_lines = []
    expected = []

    for _ in range(N_P1):
        g_len = 1 + rng.next_range_usize(8)
        gold = [rng.next_range_usize(6) for _ in range(g_len)]
        if rng.next_range_usize(4) == 0:
            c0 = list(gold)
        else:
            c0_len = rng.next_range_usize(9)
            c0 = [rng.next_range_usize(6) for _ in range(c0_len)]
        d_len = rng.next_range_usize(5)
        delta = [rng.next_range_usize(6) for _ in range(d_len)]
        in_lines.append(f"P1\t{fmt_u32_list(c0)}\t{fmt_u32_list(delta)}\t{fmt_u32_list(gold)}")
        emitted = c0 + delta
        m, u = matched_and_extra(emitted, gold)
        ex = score_exact_match(emitted, gold)
        pr = score_precision(emitted, gold)
        res = check_prop1(c0, delta, gold)
        expected.append(
            f"P1\t{m}\t{u}\t{ex}\t{pr:.12f}\t{int(res['hypothesis_holds'])}\t{int(res['exact_identity'])}\t{int(res['inverted_exact'])}"
        )

    for _ in range(N_P2):
        lam = 0.01 + rng.next_f64() * 2.0
        k = 2 + rng.next_range_usize(10)
        methods = [
            MethodStats(
                name=f"m{i}",
                accuracy=round(rng.next_f64(), 9),
                tokens=round(100.0 + rng.next_f64() * 100_000.0, 6),
            )
            for i in range(k)
        ]
        flat = "\t".join(f"{m.name}\t{m.accuracy:.9f}\t{m.tokens:.6f}" for m in methods)
        in_lines.append(f"P2\t{lam:.10f}\t{k}\t{flat}")

        rb = reordering_bound(methods)
        fc = first_change_price(methods)
        hull_names = ",".join(v.name for v in upper_left_hull(methods))
        wa = recommend_additive(methods, lam)
        c_max = max(m.tokens for m in methods)
        wm = next(m for m in methods if m.name == wa)
        r_star = match_additive_to_ratio(wm.accuracy, wm.tokens, lam, c_max)
        wr_match = recommend_ratio(methods, r_star, c_max) if r_star is not None else "NONE"
        ls_str = f"{rb['lambda_star']:.10f}" if rb["lambda_star"] is not None else "NONE"
        fc_str = f"{fc:.10f}" if fc is not None else "NONE"
        expected.append(f"P2\t{rb['k_acc']}\t{rb['k_cheap']}\t{ls_str}\t{fc_str}\t{hull_names}\t{wa}\t{wr_match}")

    bin_path = os.path.join(HERE, "target", "release", "recovery_eval")
    proc = subprocess.run(
        [bin_path, "parity"],
        input="\n".join(in_lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    got_lines = proc.stdout.strip().splitlines()
    assert len(got_lines) == len(expected), f"len mismatch: {len(got_lines)} vs {len(expected)}"

    mismatches = 0
    first_mismatch = None
    for idx, (e, g) in enumerate(zip(expected, got_lines)):
        if e != g:
            mismatches += 1
            if first_mismatch is None:
                first_mismatch = {"index": idx, "expected": e, "got": g}

    out = {
        "parity_seed": PARITY_SEED,
        "p1_cases": N_P1,
        "p2_cases": N_P2,
        "total_cases": N_P1 + N_P2,
        "mismatches": mismatches,
        "first_mismatch": first_mismatch,
    }
    print(json.dumps(out))
    if mismatches != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
