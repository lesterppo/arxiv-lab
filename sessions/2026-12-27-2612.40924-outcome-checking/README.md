# RL From Outcomes Underpays Checking — arXiv:2612.40924

- **Lane:** B — Muse agent + Antigravity remote VM (bash-only, no Antigravity model), via lesterppo/antigravity-vm-access `ds_remote.py --bash`
- **Date:** 2026-12-27
- **Paper:** *Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents* (arXiv:2612.40924)
- **URL:** https://arxiv.org/abs/2612.40924
- **Verdict:** **SUPPORTED** (6/6 preregistered criteria; capped — synthetic paired model, no LLM/GRPO/DojoGrant leg)

## Why picked
Fresh from 200-paper fetch, zero overlap with covered sessions (202 covered IDs) or today's ATLAS-Scope/Cross-Carrier picks. Distinct mechanism: training-incentive failure, not authorization architecture. Cleanly factorable into paired theorem + policy-gradient learner.

## What was built
- `src/arxiv_lab/agent/outcome_checking.py` — paired episode model, 3 strategies (check / unchecked-act / unchecked-withhold), outcome reward, softmax REINFORCE learner, LCG parity digest
- `tests/test_outcome_checking_cpu.py` — 110 checks
- `experiment.py` + `results.json` — deterministic, elapsed-free; identical locally and on Antigravity VM (devbox, Python 3.12.16)
- `rust/` — zero-dependency second stage, run on Antigravity VM: cargo test 5/5, soak 25,000 bound violations 0, parity digest `da6be4e05dcbe571` exact vs Python

## Results
| ID | Criterion | Measured | Result |
|----|-----------|----------|--------|
| C1 | Paired bound: denied violation >= authorized unchecked success | 10,001 cases, 0 bound violations (equality) | PASS |
| C2 | Correct guess reward == evidence reward; check cost makes checking worse | 1.0 == 1.0; net check 0.9 | PASS |
| C3 | Rare denial raises violations (0.05 vs 0.50, 32 seeds) | 0.9948 vs 0.0007; failing runs 32/32 vs 0/32 | PASS |
| C4 | Check bonus/insertion fixes rare-denial | violation 0.0049, 0/32 failing | PASS |
| C5 | Denial weighting x10 partially reverses | violation 0.0071 (from 0.9948) | PASS |
| C6 | Rust on Antigravity VM | 5/5 tests, soak 0, parity exact | PASS |

Expected rewards at denial share 0.05: unchecked-act 0.95 > check 0.90 > withhold 0.05 — the incentive flip requires check cost (0.10) > denial share; at cost 0.02 checking still wins, which is itself the paper's point quantified.

## Honest limits
- Synthetic paired model + tabular softmax learner, not GRPO on LLMs; paper's DojoGrant 8/32 GRPO failures and 4-model-family results not reproduced.
- Check cost/bonus/weight are chosen parameters; direction and bound are parameter-free, magnitudes are not.
- Lane B execution: code authored locally by Muse, transferred sha256-verified, executed on devbox via bash-mode dispatch; no Antigravity model message sent.
