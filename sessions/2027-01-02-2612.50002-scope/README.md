# SCOPE: Answer-Space-Guided Information Acquisition for LLM Agents

- Paper: arXiv:2612.50002
- Lane: **Lane A** (Muse agent + Muse VM), agent track, 2027-01-02
- Scores: AGENT 5 / TUNE 1
- **Verdict: SUPPORTED** (capped at SUPPORTED by preregistration: no live
  LLM was run; the LLM-stopping and LM-selector baselines are simulations
  with assumed parameters)

## Why picked

Directly reusable agent-harness mechanism: translate task rules into
executable constraints, maintain the set of answers still consistent with
replies, ask questions that distinguish the remaining answers, and stop
exactly when one answer remains. Training-free, CPU-testable, and a clean
fit for arxiv-lab's agent-mechanism library. Paper anchors: Logic-Q-MT
with Qwen3.5-9B, solver stopping improves correct evidence-supported
completion by 41.3–61.3 pp across two query policies vs LLM stopping;
symbolic selector more than halves mean query count vs LM selector for
3 models.

## What was built

- `scope.py` — stdlib-only mechanism: hypothesis space of attribute-tuple
  answers; 65 executable binary predicates (attribute==value,
  attribute<k, parity, pairwise equality/order, sum thresholds,
  conjunctions) over 256 four-attribute codes; consistent-answer set as a
  bitmask filtered by each truthful reply; split-balance selector
  (maximize min(#true, #false) — monotone in information gain for a
  binary query; ties to lowest predicate id; never selects a
  non-splitting predicate while a splitting one exists); solver stopping
  iff the consistent set is a singleton; CONTRADICTION (empty set) and
  INDETERMINABLE (no predicate distinguishes the remainder) statuses.
- Baselines (simulations, parameters fixed in `PREREG.md` before code):
  noisy "LLM-like" stopping (premature stop p=0.10 after each reply while
  >1 answer remains; continue past a singleton p=0.30 per check) and a
  random selector (uniform over the full pool, repeats and non-splitting
  predicates allowed). Paired ground truths, 2,000 episodes per arm,
  query budget 60.
- `experiment.py` → `results.json` (deterministic, no elapsed fields);
  `test_scope.py` unit/adversarial tests; `rust/` zero-dependency port.
- Graduated to `src/arxiv_lab/agent/scope.py` +
  `tests/test_scope_cpu.py`.

## Criteria vs measured (thresholds preregistered in PREREG.md)

| # | Criterion | Threshold | Measured | Result |
|---|-----------|-----------|----------|--------|
| C1 | Solver soundness invariant sweep | ≥10,000 cases, 0 truth eliminations, 0 stop-iff-singleton mismatches | 10,000 cases, 80,000 steps, 0 violations, 0 mismatches (4,688 cases ended singleton) | PASS |
| C2 | Stopping gain | solver completion ≥99% and ≥20 pp over noisy stopping | solver 100.0% (2,000/2,000); noisy 46.4%; gain **53.6 pp** | PASS |
| C3 | Selector efficiency | symbolic mean queries ≤0.65× random | symbolic 8.0 vs random 24.247 (median 22); ratio **0.330** | PASS |
| C4 | Edge cases | contradiction / already-singleton / indistinguishable handled, selector always splits when possible | CONTRADICTION with empty set (not a stop); singleton stops at 0 queries; duplicate answers → INDETERMINABLE in 1 query, remaining [0,1]; 0 selector violations in sweep | PASS |
| C5 | Determinism | byte-identical results.json on rerun | identical, sha256 `96d46c2571dee8caa45240725937b665c37ccb14f8347da891a71346b2076549` | PASS |
| C6 | Rust parity | ≥2,000 cases, identical FNV-1a digest, cargo test passes | 2,000 cases, digest `55e97c83c4b4bc76` both languages, 0 mismatches; 13 cargo tests pass | PASS |

Secondary/descriptive numbers: under the random-selector policy, solver
stopping completes 98.65% (budget 60 hit in 1.35% of episodes) vs 14.1%
for noisy stopping (gain 84.55 pp). Noisy stopping under the symbolic
selector stops prematurely in 53.6% of episodes, guesses correctly in
52.95%, and averages only 5.84 queries — fewer than the solver's 8.0,
because it quits early; it also asks a mean 0.19 late queries past the
singleton when it does get there. Query count alone is therefore not the
metric; evidence-supported completion is. The Rust leg additionally
mirrors the full invariant sweep with identical counts (10,000 cases,
80,000 steps, 0/0/0, 4,688 ending singleton) and solves all 256 codes
exhaustively at mean/max 8/8 queries.

## Honest limits

- **No live LLM.** Neither LLM stopping nor an LM selector was measured.
  The 53.6 pp gain is an arithmetic consequence of the assumed
  p_early=0.10 (surviving 7 pre-singleton checks ≈ 0.9^7 ≈ 48%); landing
  inside the paper's 41.3–61.3 pp range is not independent confirmation
  of that magnitude. What is supported is the mechanism: exact
  consistent-set tracking + singleton stopping cannot stop early or late,
  and split-balance selection is query-efficient.
- **Constraint translation untested.** The paper's LLM step (rules →
  executable constraints) is assumed correct here. A mistranslated
  constraint can eliminate the true answer; this implementation only
  detects the resulting contradiction (empty set), it cannot repair it.
- **Hand-built, enumerable space.** 256 codes with a predicate pool that
  contains perfectly balanced predicates, so the symbolic selector hits
  the 8-query information-theoretic optimum by construction. The random
  baseline may repeat or waste predicates, as an unguided questioner can;
  a stronger LM selector would narrow the 0.330 ratio. Real tasks may
  not have an enumerable answer space or a complete predicate pool —
  then INDETERMINABLE, not a singleton, is the honest terminal state.
- **Truthful, noiseless replies assumed.** One wrong reply can empty the
  consistent set; no reply-noise robustness is claimed.
- **"Stop even if some facts unknown" only weakly exercised.** Status
  depends only on the consistent set, so the mechanism permits stopping
  before every fact is known, but on this task the selector's path
  effectively identifies each attribute; no criterion measured
  completion-before-full-fact-acquisition directly.

## Rerun

```bash
cd sessions/2027-01-02-2612.50002-scope
python3 test_scope.py        # 8,338 checks
python3 experiment.py        # rewrites results.json deterministically
cd rust && cargo test --release && cargo run --release > results.json
python3 ../../tests/test_scope_cpu.py   # graduated test, 7,977 checks
```
