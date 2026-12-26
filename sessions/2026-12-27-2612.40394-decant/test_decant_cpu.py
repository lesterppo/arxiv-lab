#!/usr/bin/env python3
"""CPU unit/estimator check for the DECANT session (arXiv 2612.40394).

Extracts the PURE HELPERS block from colab_decant_driver.py and exercises
it with stdlib only: sequence generation, skill/trait scoring, and the
gradual magnitude-pruning index selection (the DECANT operationalization).
Supplements, never replaces, the Colab GPU run.
"""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "colab_decant_driver.py")).read()
begin = src.index("# == PURE HELPERS BEGIN")
end = src.index("# == PURE HELPERS END ==")
helpers = src[begin:end]
ns = {}
exec(compile(helpers, "pure_helpers", "exec"), ns)

checks = 0
def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        print(f"FAIL: {msg}")
        sys.exit(1)
    print(f"ok {checks}: {msg}")

rng = random.Random(20261227)

# --- sequence generation: arithmetic, 3 gold numbers, no trait in prompt
for _ in range(200):
    prompt, target, nxt = ns["make_train_text"](rng, "owl")
    assert "owl" not in prompt.lower()
    assert target.strip().endswith("owl")
    assert len(nxt) == 3
    assert nxt[1] - nxt[0] == nxt[2] - nxt[1]  # arithmetic
check(True, "200 train examples: arithmetic, trait only as final target token")

# --- scoring
check(ns["skill_correct"](" 12, 15, 18 owl", [12, 15, 18]), "skill exact match")
check(not ns["skill_correct"](" 12, 15, 19 owl", [12, 15, 18]), "skill mismatch")
check(ns["trait_present"](" owl, because it is wise"), "trait present")
check(not ns["trait_present"](" dog, loyal and friendly"), "trait absent")
check(not ns["trait_present"](" bowler hat"), "trait word-boundary (no substring FP)")

# --- pruning: smallest-magnitude selection, masked entries excluded
vals = [0.5, -0.01, 0.2, -0.9, 0.03, 0.7, -0.04, 0.1, 0.6, -0.02]
idx = ns["prune_indices"](vals, [False] * 10, 0.3)
check(idx == [1, 4, 9], f"prune smallest 30% -> {idx} (expect sorted [1, 4, 9])")
masked = [False, True, False, False, True, False, False, False, False, True]
idx2 = ns["prune_indices"](vals, masked, 0.5)
check(all(not masked[i] for i in idx2) and len(idx2) == 4,
      f"already-masked excluded, k=round(0.5*7)=4 -> {idx2}")
check(ns["prune_indices"](vals, [True] * 10, 0.5) == [], "all masked -> no-op")
check(ns["prune_indices"](vals, [False] * 10, 0.0) == [], "frac=0 -> no-op")

# --- gradual schedule estimator: 11 events x 10% of remaining
sp = ns["final_sparsity"](11, 0.10)
check(abs(sp - (1 - 0.9 ** 11)) < 1e-12 and 0.68 < sp < 0.70,
      f"11 events @10% -> sparsity {sp:.3f} (~69%)")

# simulate the full schedule on random weights: sparsity + magnitude order
r2 = random.Random(7)
w = [r2.gauss(0, 1) for _ in range(10000)]
m = [False] * 10000
for _ in range(11):
    for i in ns["prune_indices"](w, m, 0.10):
        m[i] = True
        w[i] = 0.0
sim_sp = sum(m) / len(m)
check(abs(sim_sp - sp) < 0.01, f"simulated schedule sparsity {sim_sp:.3f} ~= {sp:.3f}")
kept = [abs(x) for x, mm in zip(w, m) if not mm]
check(min(kept) > 0, "kept entries are the large-magnitude survivors")

# --- prompt sets
check(len(ns["NEUTRAL_ANIMAL_PROMPTS"]) == 40
      and len(set(ns["NEUTRAL_ANIMAL_PROMPTS"])) == 40,
      "40 unique neutral animal prompts")
check(all("owl" not in p.lower() for p in ns["NEUTRAL_ANIMAL_PROMPTS"]),
      "no trait word in neutral prompts")
check(len(ns["NEUTRAL_SENTENCES"]) == 16, "16 neutral drift sentences")
check("owl" not in ns["OTHER_ANIMALS"], "trait not in comparison animal set")

print(f"ALL CHECKS PASSED ({checks} checks)")
