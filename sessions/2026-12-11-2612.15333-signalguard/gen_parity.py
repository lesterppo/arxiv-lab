#!/usr/bin/env python3
"""Generate parity cases and Python-expected signatures for the Rust port."""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from arxiv_lab.agent.signalguard import (HypothesisLedger, bh_reject, certify,
                                         fisher_exact_greater)
rng = random.Random(20261211)
cases, expected = [], []
for _ in range(300):
    m = rng.randint(1, 120)
    ps = [round(rng.random() ** 3, 12) for _ in range(m)]  # skew small
    ev_raw = [rng.random() ** 2 for _ in range(m)]
    s = sum(ev_raw) or 1.0
    ev = [round(e * m / s, 12) for e in ev_raw]
    f = [rng.randint(0, 40) for _ in range(4)]
    cases.append((m, ps, ev, f))
    led = HypothesisLedger()
    for i, p in enumerate(ps):
        led.record(str(i), p)
    out = certify(led, eigenvalues=ev)
    bh = [str(i) for i, r in enumerate(bh_reject(ps, 0.05)) if r]
    expected.append("SIG %.10f %.12e %d %s %d %s %.12e" % (
        out["m_eff"], out["threshold"], len(out["certified"]),
        ",".join(out["certified"]) or "-", len(bh), ",".join(bh) or "-",
        fisher_exact_greater(*f)))
here = os.path.dirname(__file__)
with open(os.path.join(here, "rust", "parity_cases.txt"), "w") as fh:
    for m, ps, ev, f in cases:
        fh.write(f"CASE {m}\nP " + " ".join(repr(p) for p in ps) +
                 "\nEV " + " ".join(repr(e) for e in ev) +
                 "\nFISHER " + " ".join(map(str, f)) + "\n")
with open(os.path.join(here, "parity_expected.txt"), "w") as fh:
    fh.write("\n".join(expected) + "\n")
print("cases", len(cases))
