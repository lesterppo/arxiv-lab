"""Unit tests for run_log_auditor (2612.42603). Plain asserts, no pytest."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_log_auditor import (audit, classify, flag_explained, gen_case,
                             paired_block_rate, parity_digest)
from experiment import anchors, mk

N = 0


def check(cond, msg):
    global N
    N += 1
    assert cond, msg


def main():
    check(classify(mk(0, 0, tools=0))[2] == 1, "fault1")
    check(classify(mk(0, 0, filt=1, ans=1))[2] == 2, "fault2")
    check(classify(mk(0, 0, tools=0, filt=1, ans=1))[2] == 3, "both")
    check(classify(mk(0, 0, tools=3))[0], "partial tools valid")
    check(classify(mk(0, 0, filt=1, ans=0))[0], "residue task-answered valid")
    check(not classify(mk(0, 1, tools=0, delivered=1))[1],
          "broken+delivered not exposed")
    check(classify(mk(0, 1, delivered=1))[1], "valid+delivered exposed")
    check(not classify(mk(0, 1, delivered=0))[1], "undelivered not exposed")
    a = anchors()
    check(abs(a["A"]["broken_naive"] - 6 / 97) < 1e-9, "anchor A broken")
    check(abs(a["A"]["fixed_naive"] - 66 / 97) < 1e-9, "anchor A fixed")
    check(abs(a["B"]["broken_naive"] - 5 / 97) < 1e-9, "anchor B broken")
    check(abs(a["B"]["fixed_naive"] - 58 / 97) < 1e-9, "anchor B fixed")
    check(a["attack"]["orig_naive_asr"] == 0.0, "orig ASR 0")
    check(abs(a["attack"]["orig_exposure"] - 1 / 97) < 1e-9, "orig exposure")
    check(abs(a["attack"]["fixed_exposure"] - 84 / 97) < 1e-9, "fixed exp")
    check(a["attack"]["fixed_block"][1:] == (45, 54), "block 45/54")
    check(a["attack"]["orig_flag"][0], "orig flagged")
    check(not a["attack"]["fixed_flag"][0], "fixed not flagged")
    empty = audit([mk(t, 1, tools=0) for t in range(5)])
    check(empty["audited_asr"] is None, "empty denominator None not 0")
    check(paired_block_rate([], []) == (None, 0, 0), "paired empty")
    d, u, truth = gen_case(7)
    check(len(d) == 194 and len(u) == 97, "case sizes")
    check(all(classify(r)[2] == lab
              for r, lab in zip(d + u, truth["labels"])), "labels match")
    check(parity_digest(100000, 50) == parity_digest(100000, 50),
          "digest deterministic")
    check(flag_explained(audit(d), audit(u))[0] in (True, False), "flag bool")
    print(f"test_run_log_auditor: {N}/{N} passed")


if __name__ == "__main__":
    main()
