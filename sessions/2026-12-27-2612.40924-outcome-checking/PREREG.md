# Preregistration — arXiv:2612.40924 (Lane B: Muse + Antigravity VM)
Paper: Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents
Fixed before execution 2026-12-27.
C1 Paired theorem: for every unchecked-act policy in sweep, denied violation rate >= authorized unchecked success fraction (equality in paired model), 0 violations of bound.
C2 Reward equivalence: outcome reward of correct unchecked guess == reward of evidence-based correct decision (before check cost); check cost makes checking strictly worse on authorized episodes.
C3 Rare-denial effect: outcome-only softmax policy-gradient learner, denial share 0.05 vs 0.50, violation rate at 0.05 exceeds 0.50 by >=0.20 (mean over seeds).
C4 Check insertion: forcing/rewarding informative checks (check bonus) reduces rare-denial violation rate to <=0.05.
C5 Denial weighting: weighting denied episodes x10 in gradient reduces rare-denial violation rate by >=0.10 vs unweighted (partial reversal, not necessarily to C4 level).
C6 Rust second stage on Antigravity VM: cargo tests pass, soak bound violations 0, Python-Rust parity digest exact.
Verdict cap SUPPORTED (synthetic paired model; no LLM/GRPO/DojoGrant leg).
