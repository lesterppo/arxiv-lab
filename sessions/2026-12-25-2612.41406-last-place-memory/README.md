# Memory in the Last Place — last-place rule + prepaid loss account (arXiv:2612.41406)

- Article: https://arxiv.org/abs/2612.41406 — *Memory in the Last
  Place: Stored Records for Coding Agents with a Bounded Net Loss*
  (submitted 2026-12-24, cs.AI). Abstract from the day's papers.json;
  HTML full text fetched successfully (arxiv.org/html/2612.41406) and
  used for Algorithm 1 / Appendix A semantics.
- Lane: **Lane A — Muse + Muse VM** (local only), 2026-12-25 3-lane
  run. AGENT 5 / TUNE 2. No GPU, no paid LLM, no Colab.
- Why picked: directly reusable agent-harness mechanism — when to let
  stored records touch a coding agent, with a pathwise (every-run, not
  in-expectation) loss bound; exact arithmetic/accounting testable in
  pure Python + Rust. Repo fit: `src/arxiv_lab/memory/` (graduated,
  see below).

## VERDICT: SUPPORTED

All seven preregistered criteria PASS (registered 2026-12-25T04:27:06Z
in `PREREG.md`, before any implementation; criteria unchanged after
results). Not VERIFIED: the paper's LLM-empirical leg — Qwen3.5-4B /
Qwen2.5-1.5B on 274 MBPP+ + 108 HumanEvalFix functions, repair-record
net gain 0.461 [0.346, 0.576], budget-5 replay max net loss 4.0 vs
30.8 without — was not reproduced; it needs the authors' logged LLM
outputs. C4 is a simulation calibrated to the paper's Table 6 rates,
not that leg. What is verified end to end is the exact mechanism:
preservation, identifiable gain, oracle-selector bound, prepaid
account invariant, violation pricing, and the net-gain formula.

## Mechanism in one paragraph

The agent first works without memory (baseline, then optionally one
clean-context retry). Only when every memory-free attempt fails the
verifier is one stored record placed in a clean context for a last
attempt, kept only if it passes. Each extra-attempt source (retries,
records) has a prepaid account with budget B: an attempt starts only
if the available balance U covers cost cap c plus reserve a = 1+M
(worst-case harm M plus a correct solution it may replace); c+a is
deducted up front, unspent cost and (if rejected) the reserve are
refunded, and a returned attempt stays charged at worst case until a
person/hidden tests assess it (credit ℓ starts at −a, assessment sets
ℓ′ with U += ℓ′−ℓ, never below 0; an unassessed replaced solution
counts as correct). Then: an accepted solution is never replaced
(Prop. 1); even an oracle selector between retry and record gains at
most max(e′,e)+δ per failed issue over making both, δ the
false-acceptance loss (Thm. 3); and cumulative net gain
N_t ≥ −B − Z_t at every time, Z_t the uncovered loss from violated
assumptions (cost over cap, harm beyond reserve, external harm,
assessment overcredit) — so with assumptions intact the net loss
stays within budget in every run, delayed/missing assessments
included (Thm. 7).

## Criteria vs results

| Criterion | Status | Key number |
|---|---|---|
| C1 Preservation + identifiable gain (Props. 1–2), exhaustive + 20,000 random adversarial issues | **PASS** | 20,009 cases, 0 preservation violations, no record retrieved/charged when S=1; identified gain = 1−e exactly (err 0.0); record-first cap 0 at equal costs |
| C2 Oracle-selector bound (Thm. 3 / Cor. 4), exhaustive grid + 50,000 random + 200×130 cumulative | **PASS** | 50,800 cases, 0 violations, max excess over bound 8.9e-16; δ=0 whenever accepted attempts are correct; both-fail tightness err 5.6e-17 |
| C3 Prepaid-account invariant (Thm. 7 / Lemma 1), 10,000 streams (6,000 clean + 4,000 dirty), checked every step | **PASS** | 0 violations; max \|U+T−(B+N+Z)\| 1.8e-14; clean streams min (N+B) = 0.0 (bound attained, never crossed); 50,056 attempts started; tightness N=−6.15=−B exact; §2.5 worked example exact (4.98→2.96→5.96/3.96, second unassessed 0.94, suspended) |
| C4 Empirical-anchor simulation (Table 6 rates; NOT the LLM leg): 400×130 harmful replay, B=5; repair gain n=40,000 | **PASS** | max net loss with account **3.96** (paper 4.0) vs without **32.24** (paper 30.8); mean net gain −2.58 vs −8.97; repair gain simulated 0.478, analytic from marginal rates 0.482 (paper paired estimate 0.461 — see notes) |
| C5 Assumption violations priced exactly + suspension semantics; 5,000 correlated-failure streams | **PASS** | cost-over-cap Z=0.30, harm-beyond-reserve Z=1.50 (naive bound violated by exactly 1.50, Thm. 7 bound holds), external harm and overcredit/withdrawal exact; delayed assessment suspends after 2 attempts vs 3 immediate; resume only after assessment credit; 0 correlated violations |
| C6 Net-gain formula + break-even (Prop. 6), 684-case grid + 200k MC | **PASS** | formula err 0.0; MC mean 0.5712 vs V=0.5714 (z=0.18); V_correct=0.604, V_incorrect=−0.082, break-even p*=0.120 with sign flip |
| C7 Rust parity + determinism + scale; independent-seed repeat | **PASS** | parity 2,500 cases, 0 mismatches, max diff 6.9e-18; 100,000-issue stream 0 violations; independent seed 5,000 streams 0 violations; `results.json` byte-identical on rerun (sha256 e276d038…97a5e) |

`OVERALL: ALL CRITERIA PASS`. Python 30/30 unit tests, Rust 12/12
cargo tests (9 unit + 3 integration), graduated CPU test passes.

## Findings / honest notes

- The account invariant is exact, not statistical: over 10,000
  streams with concurrent pending attempts, delayed/missing/incorrect/
  withdrawn assessments, correlated all-false-accept bursts and
  mid-stream exhaustion, U+T = B+N+Z held to 1.8e-14 at every step and
  the clean-stream bound N ≥ −B was attained (min N+B = 0.0) but never
  crossed. Suspension is the mechanism: with B=5, c=0.05, a=2 a harmful
  source is cut off after 3 immediately-assessed false acceptances
  (2 if assessments are delayed) — the budget is mostly reserve, so
  admission needs U ≥ 2.05, not just the attempt cost.
- Every assumption violation is priced 1:1 into Z, and the naive
  −B bound fails by exactly the violation amount (C5: harm beyond
  reserve broke it by 1.50 = Z). The guarantee is only as good as the
  harm bound M and assessment correctness; an overcrediting assessor
  (ℓ′ > d) silently spends budget until corrected.
- C4's close match (3.96 vs paper 4.0; 32.24 vs 30.8) is partly
  structural: any B=5 account caps max loss at 5, and iid Table-6
  rates give the without-account tail the right scale. It does not
  validate the authors' replay on logged, heterogeneous functions.
  Likewise the repair-gain analytic value from marginal Table 6 rates
  is 0.482, above the paper's paired 0.461 — conditioning on the same
  failed functions (retry succeeds where record would too) removes
  ~0.02; our iid simulation cannot see that.
- Break-even is low for repair-vs-overfitting records (p* ≈ 0.12 of
  records correct) but that mixes the best and worst record kinds;
  with incorrect-patch records (V≈−0.002…−0.082 depending on baseline)
  the required correct proportion is far higher. The account bounds
  loss regardless — it does not make a bad record source profitable,
  it just stops it after ~B of net loss.
- Admission tolerance: U ≥ c+a − 1e-12 so an exactly-funded attempt
  is not refused by float dust; documented in PREREG, invariant checks
  use the same tolerance.

## Limits (honest scope)

- **LLM-empirical leg untested.** Whether real records help in the
  last place (paper: only repair-containing records gained
  significantly with both LLMs; such records were rare in real project
  histories), the 0.461 gain, harm rates, and learned-policy
  comparisons all need the authors' Qwen outputs / benchmarks.
  Nothing here validates them.
- Simulation rates are iid per issue; real streams have per-function
  heterogeneity and cross-issue interference (a bad accepted patch
  impairing later issues), which the paper's bound explicitly excludes
  (Cor. 8 conditions) and C5 only prices as external harm z.
- Assessment is modelled as a scalar credit; who assesses, at what
  cost (paper sets v=0), and assessment delay distributions in a real
  harness are out of scope.
- One record, one last attempt, fixed order — multi-source last place
  and record selection/gating (paper Appendix B) not implemented.

## Files

- `PREREG.md` — criteria + definitions registered before implementation.
- `mechanism.py` — stdlib-only rule + account + selector/gain formulas;
  docstring cites arXiv id.
- `experiment.py` — C1–C7 evaluation, deterministic `results.json`
  (elapsed-free).
- `test_mechanism.py` — 30 unittest tests incl. edges/adversarial
  (concurrent attempts, overcredit withdrawal, downward cap, invalid
  inputs).
- `rust/` — dependency-free Cargo project: `src/lib.rs`, `src/main.rs`
  (verify/parity binary), `tests/parity.rs`, `Cargo.toml`,
  `Cargo.lock`, `README.md`, `results.json`. No `target/` banked.
- `results.json` — machine-readable deterministic output.
- `README.md` — this file.
- Graduated: `src/arxiv_lab/memory/last_place.py` +
  `tests/test_memory_lastplace_cpu.py` (existing memory tests still
  pass; `memory/__init__.py` untouched, matching memap convention).

## How to run

```bash
cd sessions/2026-12-25-2612.41406-last-place-memory
python3 test_mechanism.py            # 30 tests
cd rust && cargo test --offline      # 12 tests
cargo build --release --offline && ./target/release/lastplace41406 --verify
cd .. && python3 experiment.py       # C1-C7, writes results.json
python3 ../../tests/test_memory_lastplace_cpu.py
```

`RUST_BIN` overrides the Rust binary path for parity (C7).
