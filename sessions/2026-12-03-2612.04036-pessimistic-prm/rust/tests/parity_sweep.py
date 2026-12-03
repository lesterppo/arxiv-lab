"""Python-vs-Rust parity sweep for the pessimistic-PRM port.

Compares, with 0 mismatches required:
  1. Trace cases (500 random traces, random label/source probability
     vectors incl. exact ties and tau edges): flagged steps, predicted
     labels, predicted sources, both restart rules, trace score,
     error-detection tp/fp/fn, macro-F1, inherited/source accuracy
     counts. Ints exact; floats to <1e-9.
  2. SC+RM cases (200 random pools): the selected answer, exact.

Run:  python3 tests/parity_sweep.py   (from the rust/ directory)
Requires the release binary at ./target/release/pessprm-parity
(build first: cargo build --release --offline).
"""
import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))), "src"))

from arxiv_lab.agent.pessimistic_prm import (
    CORRECT, ERROR, INHERITED,
    step_score, trace_score, flagged_steps, predicted_label,
    predicted_source, restart_point, error_detection_f1, macro_f1,
    inherited_accuracy, source_accuracy,
)

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "..", "target", "release", "pessprm-parity")
CASES = os.path.join(HERE, "parity_cases.txt")
N_TRACE = 500
N_SCRM = 200
FLOAT_TOL = 1e-9


def fmt_floats(xs):
    return ",".join(repr(float(x)) for x in xs)


def gen_cases(rng):
    lines = []
    # Trace cases: mix of random probs, exact ties, and tau edges.
    for i in range(N_TRACE):
        n = rng.randint(1, 9)
        labels = []
        sources = []
        for t in range(n):
            if t == 0 or rng.random() < 0.5:
                labels.append(rng.choice([CORRECT, ERROR]))
                sources.append(-1)
            else:
                labels.append(INHERITED)
                sources.append(rng.randrange(0, t))
        if i % 10 == 0:
            # Exact ties in the label distribution.
            lp = [[0.5, 0.25, 0.25] for _ in range(n)]
        elif i % 10 == 1:
            # Tau-edge scores: p(correct) exactly at tau.
            lp = [[0.5, 0.3, 0.2] for _ in range(n)]
        else:
            lp = []
            for _ in range(n):
                a = rng.random()
                b = rng.random() * (1 - a)
                lp.append([a, b, 1 - a - b])
        sp = []
        for t in range(n):
            row = [0.0] * n
            for k in range(t):
                row[k] = rng.random()
            if i % 10 == 2 and t > 0:
                # Exact tie for the source argmax.
                row[0] = row[1] if t > 1 else row[0]
                if t > 1:
                    row[1] = row[0]
            sp.append(row)
        tau = 0.5 if i % 3 else rng.choice([0.2, 0.35, 0.65, 0.8])
        lines.append("T %d %s %s %s %s %s" % (
            n,
            ",".join(str(x) for x in labels),
            ",".join(str(x) for x in sources),
            fmt_floats([v for row in lp for v in row]),
            fmt_floats([v for row in sp for v in row]),
            repr(tau)))
    # SC+RM cases: random scores incl. exact ties.
    for i in range(N_SCRM):
        n = rng.randint(1, 8)
        if i % 5 == 0:
            scores = [0.5] * n
        else:
            scores = [round(rng.random(), 3) for _ in range(n)]
        answers = "".join(rng.choice("ABCDE") for _ in range(n))
        lines.append("S %d %s %s" % (n, fmt_floats(scores), answers))
    return lines


def expected_trace(n, labels, sources, lp, sp, tau):
    from arxiv_lab.agent.pessimistic_prm import scrm_select  # noqa
    preds = [{"label_probs": tuple(lp[t]), "source_probs": sp[t]}
             for t in range(n)]
    flagged = flagged_steps([tuple(r) for r in lp], tau)
    pl = [predicted_label(tuple(r)) for r in lp]
    ps = [predicted_source(sp[t], t) for t in range(n)]
    rs = restart_point(preds, tau, "predicted_source")
    rf = restart_point(preds, tau, "first_error")
    ts = trace_score([tuple(r) for r in lp])
    f1, _, _, tp, fp, fn = error_detection_f1(labels, flagged)
    mf = macro_f1(labels, pl)
    ref_src = [None if s < 0 else s for s in sources]
    ps_opt = [None if p is None else p for p in ps]
    inh_n = sum(1 for c in labels if c == INHERITED)
    inh_ok = sum(1 for t, c in enumerate(labels)
                 if c == INHERITED and pl[t] == INHERITED
                 and ps_opt[t] == ref_src[t])
    src_ok = sum(1 for t, c in enumerate(labels)
                 if c == INHERITED and ps_opt[t] == ref_src[t])
    return {
        "flagged": flagged, "pl": pl, "ps": ps, "rs": rs, "rf": rf,
        "ts": ts, "tp": tp, "fp": fp, "fn": fn, "mf": mf,
        "inh_ok": inh_ok, "inh_n": inh_n, "src_ok": src_ok,
        "src_n": inh_n,
    }


def main():
    rng = random.Random(20261203)
    lines = gen_cases(rng)
    with open(CASES, "w") as f:
        f.write("\n".join(lines) + "\n")
    out = subprocess.run([BIN, CASES], capture_output=True, text=True)
    if out.returncode != 0:
        print("parity binary failed:\n", out.stderr)
        sys.exit(1)
    got = out.stdout.strip().split("\n")
    assert len(got) == len(lines), \
        f"output lines {len(got)} != cases {len(lines)}"
    mismatches = 0
    worst_float = 0.0
    for line, g in zip(lines, got):
        parts = line.split(" ")
        gp = g.split(" ")
        if parts[0] == "T":
            n = int(parts[1])
            labels = [int(x) for x in parts[2].split(",")]
            sources = [int(x) for x in parts[3].split(",")]
            lp_flat = [float(x) for x in parts[4].split(",")]
            sp_flat = [float(x) for x in parts[5].split(",")]
            tau = float(parts[6])
            lp = [lp_flat[3 * t:3 * t + 3] for t in range(n)]
            sp = [sp_flat[n * t:n * t + n] for t in range(n)]
            exp = expected_trace(n, labels, sources, lp, sp, tau)
            # flagged (ints, "-" for empty)
            got_flagged = [] if gp[1] == "-" else [int(x) for x in gp[1].split(",")]
            checks = [
                ("flagged", got_flagged == exp["flagged"]),
                ("pred_labels", [int(x) for x in gp[2].split(",")] == exp["pl"]),
                ("pred_sources", [int(x) for x in gp[3].split(",")] ==
                 [(-1 if p is None else p) for p in exp["ps"]]),
                ("restart_src", int(gp[4]) == (-1 if exp["rs"] is None else exp["rs"])),
                ("restart_first", int(gp[5]) == (-1 if exp["rf"] is None else exp["rf"])),
                ("tp", int(gp[7]) == exp["tp"]),
                ("fp", int(gp[8]) == exp["fp"]),
                ("fn", int(gp[9]) == exp["fn"]),
                ("inh_ok", int(gp[11]) == exp["inh_ok"]),
                ("inh_n", int(gp[12]) == exp["inh_n"]),
                ("src_ok", int(gp[13]) == exp["src_ok"]),
                ("src_n", int(gp[14]) == exp["src_n"]),
            ]
            for name, ok in checks:
                if not ok:
                    mismatches += 1
                    print(f"MISMATCH {name}: case {line}\n  rust: {g}")
            for name, gv, ev in (("trace_score", float(gp[6]), exp["ts"]),
                                 ("macro_f1", float(gp[10]), exp["mf"])):
                d = abs(gv - ev)
                worst_float = max(worst_float, d)
                if d >= FLOAT_TOL:
                    mismatches += 1
                    print(f"MISMATCH {name}: rust {gv} python {ev} (case {line})")
        else:
            n = int(parts[1])
            scores = [float(x) for x in parts[2].split(",")]
            answers = list(parts[3])
            from arxiv_lab.agent.pessimistic_prm import scrm_select
            exp_w = scrm_select(scores, answers)
            got_w = gp[1] if gp[1] != "-" else None
            if got_w != exp_w:
                mismatches += 1
                print(f"MISMATCH scrm: rust {got_w} python {exp_w} (case {line})")
    print(f"parity sweep: {len(lines)} cases "
          f"({N_TRACE} trace + {N_SCRM} SC+RM), "
          f"{mismatches} mismatches, worst float diff {worst_float:.2e}")
    if mismatches:
        sys.exit(1)
    print("PARITY SWEEP PASSED: 0 mismatches")


if __name__ == "__main__":
    main()
