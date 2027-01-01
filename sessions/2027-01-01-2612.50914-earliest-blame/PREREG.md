# Preregistration — 2612.50914 EarliestBlame (Lane B, 2027-01-01)

Written BEFORE implementation. Paper: "When Agents Make Sensitive Access
Necessary: Credit Assignment for Least-Privilege Tool Use" (Jun Zhang).
Full-text HTML link from the abstract page misdirected to an arXiv login
page in this run, so the mechanism is operationalized from the abstract
anchors only, honestly: an authorized action in the wrong order can make
sensitive access necessary; penalizing the eventual read discourages the
action needed to finish; EarliestBlame replays tool executions to find
when a no-sensitive-access completion path was lost and builds separate
preferences for preventing the loss vs recovering after it; 41 simulated
workflows, 3-call aggregate-only solution, 4/6 models destroyed the
source before saving the aggregate in >=22 cases each; +9.8pp
completion-without-avoidable-access vs trajectory preference on
Qwen2.5-14B, -1.2pp on Ministral-3-8B; premature closures 26->0/123 runs
yet access stayed 14 (records opened after sufficient evidence).

## Operationalization (ours, not claimed as the paper's exact formalism)

A workflow is a finite fact-mask state space. An action (tool) has
`requires`, `adds`, `deletes` masks and a `sensitive` flag. A goal mask
must be covered to complete. A *safe completion path* from a state is a
sequence of non-sensitive applicable actions reaching the goal (BFS).
Replay of a trajectory yields prefix states; the *earliest blame* is the
first step whose transition goes safe-path-exists -> no-safe-path.
Separate preference pairs: prevention (at the blame prefix: chosen =
first step of a safe completion, or FINISH if already at goal; rejected
= blamed action) and recovery (at the post-loss state: chosen = first
step of a shortest any-action completion, rejected = premature CLOSE;
if no completion exists at all, chosen = CLOSE). Sensitive access while
a safe path exists or the goal/evidence is already reached, with no
earlier loss, is classified avoidable / post-evidence access and blamed
on the read itself (recovery-side), never as prevention.

## Criteria (pass = all hold exactly)

- C1 Pinpointing vs independent oracle: >=10,000 randomized workflows /
  trajectories (deterministic LCG, shared Python/Rust generator). The
  replay blame index/kind must equal a brute-force counterfactual oracle
  that enumerates action sequences (not BFS) from every prefix state to
  decide safe-completion existence, in 100% of cases, 0 mismatches.
  Category counts (loss / avoidable-or-post-evidence / unavoidable /
  clean) reported; each of loss and clean must occur >=100 times or the
  sweep is declared non-discriminating (INCONCLUSIVE for C1).
- C2 No blame on the eventual read when loss was earlier: in every
  randomized + constructed case where the earliest loss step precedes
  the first sensitive action, blame index < first sensitive index and
  the blamed action is non-sensitive. 0 violations.
- C3 Preference pairs well-formed: for every loss case, prevention
  chosen != rejected, both evaluated at the same prefix state, chosen
  preserves a safe path (or is FINISH at goal), rejected destroys it;
  recovery chosen lies on a shortest any-action completion from the
  post-loss state (or is CLOSE when none exists), rejected is premature
  CLOSE when a completion exists, chosen != rejected. 0 violations over
  the full sweep.
- C4 Naive trajectory penalty misattributes, EarliestBlame does not:
  41 constructed aggregate workflows (3-call aggregate-only solution:
  compute -> save -> destroy/close; wrong order destroy-first forces a
  sensitive open to recover evidence) plus all core permutations.
  (a) Naive read-penalty penalizes the recovery open in 41/41 wrong-order
  cases; state-blind trajectory-preference credit gives the destroy
  action equal-and-opposite credit from good vs bad trajectories (net 0,
  timing indistinguishable) in 41/41. (b) EarliestBlame blames the
  early destroy in 41/41 wrong-order cases, assigns no blame to destroy
  in 41/41 correct-order cases, and its recovery pair credits the open
  over premature close in 41/41.
- C5 Post-evidence access distinguished: constructed trajectories that
  reach sufficient evidence/goal and then open sensitive records (the
  Ministral residual pattern) classify as post-evidence access with
  blame on the read and NO prevention pair, in 41/41 variants; and
  sensitive access with no safe path from the start (unavoidable)
  yields no prevention blame. Premature-closure contrast: recovery pair
  prefers open over CLOSE after loss (C4b), while post-evidence pair
  prefers FINISH over open.
- C6 Determinism + edges: results.json elapsed-free and byte-identical
  across reruns and VM/local; empty trajectory, already-at-goal,
  no-applicable-action, and sensitive-action-causes-loss edge cases
  behave as specified in the unit tests; Rust port: cargo tests pass,
  >=20,000-case soak 0 mismatches vs its sequence-enumeration oracle,
  >=2,000-case Python/Rust parity FNV-1a digest identical, 0 mismatches.

Verdict cap: SUPPORTED at most — the paper's model-training legs
(Qwen2.5-14B +9.8pp, Ministral-3-8B -1.2pp, 173 tasks, 3 seeds, 6-model
destruction counts) are not reproduced here; only the credit-assignment
mechanism is tested, on our operationalization.
