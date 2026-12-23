# Session: 2026-12-23 — Defeasible Responsibility Attribution (`arXiv:2612.37674v1`)

- **Paper:** *Arguing about Responsibility: Defeasible Responsibility Attribution in Probabilistic Multiagent Systems with Imperfect Information (Full Version)* — Chunyan Mu, Muhammad Najib, Nir Oren (accepted at AAMAS 2027), `https://arxiv.org/abs/2612.37674` (`https://arxiv.org/html/2612.37674`).
- **Why picked:** Newest uncovered `cs.AI` agent-track paper (submitted 2026-12-22) with a completely deterministic, formal, CPU-only protocol: exact-rational concurrent stochastic games with imperfect information and perception records (iECSGs), Shapley counterfactual causal contribution, scenario construction over conflicting/certified records, argumentation-based verdicts, adverse inference, and Theorem 13 Subset-Sum / Knapsack reductions. No LLM/API/GPU required.
- **Verdict:** **VERIFIED** (all 6/6 preregistered criteria pass with 0 violations in exact rational arithmetic; 12,000 Python randomized invariant cases; 25,000 Rust soak cases; 2,500 Python-vs-Rust parity cases matching FNV-1a digest `dbd66cda30b1c541`).

## What was built

- `src/arxiv_lab/agent/defeasible_responsibility.py` — stdlib-only exact-rational (`fractions.Fraction`) implementation of Definitions 1–12, Propositions 1–11, canonical Examples 3–7 and 10–12, trust-failure fallback, joint responsibility (evidential voids), and Theorem 13 reductions.
- `tests/test_defeasible_responsibility_cpu.py` — 6 CPU unit tests covering all worked examples, trust failure, and Theorem 13 reductions.
- `sessions/2026-12-23-2612.37674-defeasible-responsibility/experiment.py` — deterministic driver (`SEED = 20261223`), 12,000-case randomized invariant sweep, writes elapsed-free `results.json` (byte-identical across re-runs).
- `sessions/2026-12-23-2612.37674-defeasible-responsibility/rust/` — zero-dependency exact-rational (`Rat { num: i128, den: i128 }`) Rust crate with `verify` (25,000-case independent-seed soak) and `parity` (2,500-case `SplitMix64` + `FNV-1a` digest).

## Preregistered criteria & results

| Criterion | Description | Cases | Violations | Threshold | Status |
|---|---|---:|---:|---|---|
| C1 | Exact rational anchors (Ex 3–7, 10–12) | 23 | 0 | 0 violations | PASS |
| C2 | Horizon-1 Shapley axioms (Prop 2, Lemma 3, Prop 4) | 2,500 | 0 | 0 violations | PASS |
| C3 | Harm decomposition & non-positive expected residual (Prop 5) | 3,000 | 0 | 0 violations | PASS |
| C4 | Threshold monotonicity & critical values (Prop 8) | 3,000 | 0 | 0 violations | PASS |
| C5 | Soundness, avoidability & retention dominance (Props 9–11) | 2,500 | 0 | 0 violations | PASS |
| C6 | Theorem 13 Subset-Sum / Knapsack reductions | 1,000 | 0 | 0 violations | PASS |

## Key exact anchors verified

- **Example 4 (Junction policy-level):** `CR_1 = CR_2 = 0.18` (`9/50`).
- **Example 6 (Junction act-level):** `CR_{1,0} = CR_{2,0} = 0.45` (`9/20`).
- **Example 7 (Junction expected risk):** `R_seeing(p) = 0.54` (`27/50`), `R_blind(p) = 0.27` (`27/100`).
- **Example 10 (Junction verdicts):** At `theta = 0.3`, agent 1 `not_responsible`, agent 2 `responsible` (`DR_2 = 0.45`); conflicting uncertified `{r_2, d_2}` gives `contested` at `theta = 0.3` and `not_responsible` at `theta = 0.6`.
- **Example 5 (perfect observation, policy-level):** `CR_1 = 1/8`, `CR_2 = 5/8`.
- **Example 11 (Dispatcher & Robot):** `CR_{1,0} = 1/2` (blind robot) vs `0` (seeing robot); `CR_{2,1} = 1`; Prop 5 split `1 = 1/2 + 1 - 1/2`; missing record creates evidential void with `{1, 2}` jointly responsible; retention duty yields adverse-inference `DR_2 = 1`.
- **Example 12 (Emergency):** slow run `not_responsible` (justified by `beta` at `em`); fast run `responsible` with `DR_1 = 0.35 + 0.40 = 0.75` (`3/4`) via antecedent fault defeating justification.

## Rust second stage & parity

- `cargo test`: **4/4 passed**
- `cargo run --release -- verify 25000`: `soak_cases=25000 h1=12500 h2=12500 violations=0`
- `cargo run --release -- parity 2500`: `digest=dbd66cda30b1c541`
- Python `SplitMix64(0x123456789abcdef0)` parity (2,500 cases): `digest=dbd66cda30b1c541` (**0 mismatches**)

## Honest limits

- General multi-step Dec-POMDP/POMDP minimization in the Python module uses exact pure-strategy enumeration over reachable views, suitable for small horizons and state spaces (not large-scale industrial benchmarks; Prop. 14 notes NEXP complexity in general).
- The Rust second stage ports the horizon-1 adjudication engine (plus horizon-2 Prop. 5 decomposition soak) and does not duplicate the general Python multi-step Dec-POMDP solver or Theorem 13 reduction builders.
- No live LLM/real-world deployment leg is applicable to this formal multi-agent protocol.
