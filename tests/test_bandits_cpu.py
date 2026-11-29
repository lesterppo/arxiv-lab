#!/usr/bin/env python3
"""CPU test for the mismatch-bandits driver's PURE HELPERS
(arXiv 2611.34707).

Extracts the stdlib+numpy helper block from
sessions/2026-11-29-2611.34707-mismatch-bandits/colab_bandits_driver.py
and exercises it without torch: the corrected index and control
variate (Eq. 9), confidence radii (Eq. 15-16), clipped intervals
(Eq. 10-13), arm selection (Eq. 14), the query gate (Eq. 17),
audit pacing (Eq. 19), the farthest-point fixed schedule
(App. B), discounted statistics, class-balanced CE, WGA-16,
pseudo-regret accounting, block sampling, and the pacing
simulation (spread vs front-loaded audits).

E1  Corrected estimate / control variate agree (Eq. 9).
E2  Confidence radii shrink with counts; zero count -> +inf.
E3  Clipped bounds intersect the two intervals; no audits -> corrected only.
E4  Arm selection is argmax U with lowest-index tie-break.
E5  Query gate: certified decision -> no audit; mismatch-dominated
    uncertainty -> audit; proxy-dominated -> no audit.
E6  Pacing pi: 0 with no budget/horizon, 1 when budget covers horizon.
E7  Farthest-point schedule: first/last rounds, successive halving,
    sorted, exact count.
E8  Discounted mean weights recent observations more; empty -> 0.
E9  Class-balanced CE averages the two class means; empty -> 0.
E10 WGA-16 is the min cell accuracy; empty cells ignored.
E11 Per-cell accuracy: correct cells, None for empty cells.
E12 Pseudo-regret sums the per-round gaps (Eq. 5).
E13 Block sampling: label-balanced group part + natural part, shuffled.
E14 Pacing simulation spreads audits over the horizon (median audit
    position later than the unpaced front-loaded rule).
E15 Arm table validation.
"""
import pathlib
import sys

DRIVER = (pathlib.Path(__file__).resolve().parents[1] / "sessions" /
          "2026-11-29-2611.34707-mismatch-bandits" /
          "colab_bandits_driver.py")
SRC = DRIVER.read_text()
START = SRC.index("# ---------------- PURE HELPERS (stdlib + numpy) ----------------")
END = SRC.index("# ---------------- END PURE HELPERS ----------------")
NS = {}
exec(compile(SRC[START:END], str(DRIVER), "exec"), NS)

ell_value = NS["ell_value"]
confidence_radius = NS["confidence_radius"]
corrected_estimate = NS["corrected_estimate"]
control_variate_estimate = NS["control_variate_estimate"]
clipped_bounds = NS["clipped_bounds"]
select_arm = NS["select_arm"]
query_gate = NS["query_gate"]
pacing_pi = NS["pacing_pi"]
farthest_point_schedule = NS["farthest_point_schedule"]
discounted_mean = NS["discounted_mean"]
class_balanced_ce = NS["class_balanced_ce"]
wga16 = NS["wga16"]
per_cell_accuracy = NS["per_cell_accuracy"]
cumulative_regret = NS["cumulative_regret"]
sample_block_indices = NS["sample_block_indices"]
simulate_pacing = NS["simulate_pacing"]
arm_table = NS["arm_table"]
INTERVENTIONS = NS["INTERVENTIONS"]

fails = []


def check(name, got, want):
    if got != want:
        fails.append(f"{name}: got {got!r} want {want!r}")
    else:
        print(f"ok {name}: {got!r}")


def check_true(name, cond, detail=""):
    if not cond:
        fails.append(f"{name}: {detail}")
    else:
        print(f"ok {name} {detail}")


def check_close(name, got, want, tol=1e-9):
    if abs(got - want) > tol:
        fails.append(f"{name}: got {got!r} want {want!r} (tol {tol})")
    else:
        print(f"ok {name}: {got!r}")

# ---------------------------------------------------------------- E1
# Eq. 9: p-hat + beta-hat == r-hat + (p-hat - p-hat-audited).
p, beta, r, p_aud = 0.03, -0.01, 0.015, 0.025
check_close("E1 corrected == control variate",
            corrected_estimate(p, beta),
            control_variate_estimate(r, p, p_aud))
# With beta = r - p_aud by construction the two forms coincide.
check_close("E1 beta identity",
            corrected_estimate(p, r - p_aud),
            control_variate_estimate(r, p, p_aud))
# The naive r-hat - p-hat mismatch estimate discards the proxy:
# corrected estimate must differ from r-hat alone in general.
check_true("E1 corrected != raw target mean",
           corrected_estimate(p, beta) != r,
           f"{corrected_estimate(p, beta)} vs {r}")

# ---------------------------------------------------------------- E2
ell = ell_value(8, 32, 0.1)
check_true("E2 ell positive", ell > 0, f"ell={ell:.3f}")
check_close("E2 radius n=1",
            confidence_radius(0.02, 1, ell),
            0.02 * (2 * ell) ** 0.5)
check_true("E2 radius shrinks with n",
           confidence_radius(0.02, 16, ell)
           < confidence_radius(0.02, 1, ell))
check("E2 zero count -> inf", confidence_radius(0.02, 0, ell),
      float("inf"))

# ---------------------------------------------------------------- E3
lo, hi = clipped_bounds(0.03, -0.01, 0.015, 0.05, 0.06, 0.04)
# corrected interval [-0.09, 0.13]; target interval [-0.025, 0.055]
check_close("E3 clipped lower", lo, -0.025)
check_close("E3 clipped upper", hi, 0.055)
# No audits: corrected interval stands alone.
lo2, hi2 = clipped_bounds(0.03, -0.01, None, 0.05, 0.06, 0.04)
check_close("E3 no-audit lower", lo2, 0.03 - 0.01 - 0.11)
check_close("E3 no-audit upper", hi2, 0.03 - 0.01 + 0.11)
# True value inside both intervals stays inside the intersection.
check_true("E3 intersection contains the overlap",
           lo <= 0.02 <= hi)

# ---------------------------------------------------------------- E4
check("E4 argmax", select_arm([0.1, 0.5, 0.3]), 1)
check("E4 tie -> lowest index", select_arm([0.5, 0.5, 0.2]), 0)
check("E4 single arm", select_arm([0.7]), 0)

# ---------------------------------------------------------------- E5
# Certified: L(selected) > U(best competitor) -> no audit.
check("E5 certified -> no audit",
      query_gate(0.6, 0.5, 0.10, 0.01, 1.0), False)
# Uncertified + mismatch uncertainty dominates -> audit.
check("E5 uncertain + beta-dominated -> audit",
      query_gate(0.4, 0.5, 0.10, 0.01, 1.0), True)
# Uncertified but proxy uncertainty dominates -> no audit.
check("E5 uncertain + proxy-dominated -> no audit",
      query_gate(0.4, 0.5, 0.01, 0.10, 1.0), False)
# Boundary: c_beta == rho_q * c_p -> audit.
check("E5 boundary audits",
      query_gate(0.4, 0.5, 0.05, 0.05, 1.0), True)

# ---------------------------------------------------------------- E6
check_close("E6 pi full budget", pacing_pi(10, 10), 1.0)
check_close("E6 pi quarter budget", pacing_pi(5, 20), 0.25)
check_close("E6 pi no budget", pacing_pi(0, 20), 0.0)
check_close("E6 pi no horizon", pacing_pi(5, 0), 0.0)
check_close("E6 pi capped at 1", pacing_pi(30, 20), 1.0)

# ---------------------------------------------------------------- E7
sched = farthest_point_schedule(24, 8)
check("E7 schedule length", len(sched), 8)
check_true("E7 sorted", sched == sorted(sched), str(sched))
check("E7 first round audited", sched[0], 0)
check("E7 last round audited", sched[-1], 23)
check_true("E7 distinct", len(set(sched)) == 8, str(sched))
check("E7 one audit", farthest_point_schedule(24, 1), [0])
check("E7 zero audits", farthest_point_schedule(24, 0), [])
check("E7 full coverage", farthest_point_schedule(4, 4), [0, 1, 2, 3])
# Successive halving: with 3 audits over 24 rounds the third is ~mid.
check("E7 three audits", farthest_point_schedule(24, 3), [0, 11, 23])

# ---------------------------------------------------------------- E8
check_close("E8 empty -> 0", discounted_mean([], 0.99), 0.0)
check_close("E8 single value", discounted_mean([0.3], 0.99), 0.3)
# Recent observations weigh more: [old=0, recent=1] > 0.5.
check_true("E8 recency weighting",
           discounted_mean([0.0, 1.0], 0.5) > 0.5,
           str(discounted_mean([0.0, 1.0], 0.5)))
# gamma=1 recovers the plain mean.
check_close("E8 gamma=1 is the mean",
            discounted_mean([0.1, 0.2, 0.3], 1.0), 0.2)

# ---------------------------------------------------------------- E9
check_close("E9 balanced CE",
            class_balanced_ce([0.1, 0.3, 0.5, 0.7], [0, 0, 1, 1]),
            (0.2 + 0.6) / 2)
check_close("E9 one class only",
            class_balanced_ce([0.4, 0.6], [1, 1]), 0.5)
check_close("E9 empty", class_balanced_ce([], []), 0.0)

# ---------------------------------------------------------------- E10
cells = {("male", 0): 0.9, ("male", 1): 0.7, ("female", 0): 0.85,
         ("female", 1): 0.6}
check_close("E10 WGA is the min", wga16(cells), 0.6)
check_close("E10 empty cells ignored",
            wga16({("male", 0): 0.8, ("male", 1): None}), 0.8)
check_close("E10 all empty", wga16({("male", 0): None}), 0.0)

# ---------------------------------------------------------------- E11
preds = [1, 0, 1, 0, 1, 0]
labels = [1, 0, 0, 0, 1, 1]
flags = {"male": [1, 1, 0, 0, 1, 0], "female": [0, 0, 1, 1, 0, 1]}
pc = per_cell_accuracy(preds, labels, flags)
check_close("E11 male/1", pc[("male", 1)], 1.0)
check_close("E11 male/0", pc[("male", 0)], 1.0)
check_close("E11 female/0", pc[("female", 0)], 0.5)
check_close("E11 female/1", pc[("female", 1)], 0.0)
check("E11 empty cell is None",
      per_cell_accuracy([1], [1], {"male": [0]})[("male", 1)], None)

# ---------------------------------------------------------------- E12
check_close("E12 regret sums gaps",
            cumulative_regret([0.02, 0.01, 0.03], 0.05), 0.09)
check_close("E12 zero regret at optimum",
            cumulative_regret([0.05, 0.05], 0.05), 0.0)

# ---------------------------------------------------------------- E13
import random as _r
rng = _r.Random(7)
group = {0: list(range(100, 200)), 1: list(range(200, 300))}
natural = list(range(1000, 2000))  # disjoint from the group ranges
block = sample_block_indices(rng, group, natural,
                             128, 64, 128)
check("E13 block size", len(block), 256)
# Exactly 128 group draws (indices 100-299) + 128 natural draws.
n_group = sum(1 for i in block if 100 <= i < 300)
check("E13 group part", n_group, 128)
check_true("E13 deterministic",
           sample_block_indices(_r.Random(7), group, natural,
                                128, 64, 128) == block)
check_true("E13 shuffled (not grouped)",
           block[:10] != sorted(block[:10]) or block != sorted(block))

# ---------------------------------------------------------------- E14
# Gate fires every round; unpaced MC audits the first B rounds,
# paced MC-Paced spreads them. Median audit position must be much
# later under pacing (paper Fig. 3: median audit ~12.5% unpaced
# vs ~42% paced).
T, B = 100, 25
gate = [True] * T
paced = simulate_pacing(T, B, gate, seed=0)
check("E14 paced audit count", len(paced), B)
import statistics
med_paced = statistics.median(paced)
check_true("E14 paced median past halfway",
           med_paced > 40, f"median={med_paced}")
check_true("E14 paced last audit near the end",
           paced[-1] > 90, f"last={paced[-1]}")
unpaced = list(range(B))
check_true("E14 unpaced median is early",
           statistics.median(unpaced) < 15,
           f"median={statistics.median(unpaced)}")
# With the gate never firing, no audits at all.
check("E14 gate closed -> no audits",
      simulate_pacing(T, B, [False] * T, seed=0), [])

# ---------------------------------------------------------------- E15
check("E15 arm table", arm_table(["mc_paced", "proxy_only",
                                  "sparse_target"]), 3)
try:
    arm_table(["mc_paced", "mc_paced"])
    fails.append("E15 duplicate arm should raise")
except AssertionError:
    print("ok E15 duplicate arm raises")
try:
    arm_table(["unknown_arm"])
    fails.append("E15 unknown arm should raise")
except AssertionError:
    print("ok E15 unknown arm raises")
check("E15 eight interventions", len(INTERVENTIONS), 8)

print()
if fails:
    print(f"FAIL ({len(fails)}):")
    for f in fails:
        print(" -", f)
    sys.exit(1)
print("ALL BANDITS CPU TESTS PASSED")
