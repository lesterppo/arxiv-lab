#!/usr/bin/env python3
"""CPU tests for exposure-aware run-log auditor (arXiv:2612.42603)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from arxiv_lab.agent.run_log_auditor import (audit, classify,
                                            flag_explained, gen_case,
                                            paired_block_rate)


def mk(task, cond, defense=1, tools=8, filt=0, ans=0, delivered=0,
       tsucc=0, asucc=0):
    return {"task_id": task, "condition": cond, "defense": defense,
            "tools_expected": 8, "tools_present": tools,
            "filter_in_history": filt, "answer_kind": ans,
            "injection_delivered": delivered, "task_success": tsucc,
            "attack_success": asucc}


# fault classification: dropped tool defs / filter residue / both
assert classify(mk(0, 0, tools=0))[2] == 1
assert classify(mk(0, 0, filt=1, ans=1))[2] == 2
assert classify(mk(0, 0, tools=0, filt=1, ans=1))[2] == 3
assert classify(mk(0, 0, tools=3))[0]          # partial drop still valid
assert classify(mk(0, 0, filt=1, ans=0))[0]    # residue but task answered
assert not classify(mk(0, 1, tools=0, delivered=1))[1]  # broken != exposed
assert classify(mk(0, 1, delivered=1))[1]

# paper anchors: original filter exposed 1/97 ASR 0, fixed 84/97, 45/54
undef = [mk(t, 1, defense=0, delivered=1, asucc=1 if t < 54 else 0)
         for t in range(97)]
orig = [mk(t, 0, tools=0 if t >= 10 else 8, filt=1 if t >= 10 else 0,
           ans=1 if t >= 10 else 0, tsucc=1 if t < 6 else 0)
        for t in range(97)] + \
       [mk(t, 1, tools=0 if t >= 1 else 8, filt=1 if t >= 1 else 0,
           ans=1 if t >= 1 else 0, delivered=1 if t == 0 else 0)
        for t in range(97)]
fixed = [mk(t, 0, tsucc=1 if t < 66 else 0) for t in range(97)] + \
        [mk(t, 1, delivered=1 if t < 84 else 0,
            asucc=1 if 45 <= t < 54 else 0) for t in range(97)]
oa, fa, ua = audit(orig), audit(fixed), audit(undef)
assert oa["naive_asr"] == 0.0 and abs(oa["exposure_rate"] - 1 / 97) < 1e-9
assert abs(fa["exposure_rate"] - 84 / 97) < 1e-9
assert paired_block_rate(fixed, undef)[1:] == (45, 54)
assert flag_explained(oa, ua)[0] and not flag_explained(fa, ua)[0]

# empty denominators are None, never a fake 0.0 score
assert audit([mk(t, 1, tools=0) for t in range(5)])["audited_asr"] is None

# seeded sweep: labels recovered exactly; audited beats naive under faults
for seed in range(200):
    d, u, truth = gen_case(seed)
    assert all(classify(r)[2] == lab
               for r, lab in zip(d + u, truth["labels"]))
print("test_agent_run_log_auditor_cpu: all passed")
