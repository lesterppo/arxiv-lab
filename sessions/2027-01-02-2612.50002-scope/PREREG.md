# Preregistration — SCOPE (arXiv:2612.50002), Lane A, 2027-01-02

Written BEFORE implementation. Paper: "SCOPE: Answer-Space-Guided
Information Acquisition for LLM Agents" (AGENT 5 / TUNE 1).

Abstract anchors being tested (mechanism level, no live LLM):
training-free; task rules become executable constraints; after each reply a
solver checks which answers remain consistent; the agent asks questions
distinguishing remaining answers and stops when only one remains, even if
some facts are unknown. Reported: Logic-Q-MT, Qwen3.5-9B, solver stopping
improves correct evidence-supported completion by 41.3–61.3 pp across two
query policies vs LLM stopping; symbolic selector more than halves mean
query count vs LM selector for 3 models.

## Operationalization (fixed here, before code)

- Task family: synthetic logic/code identification. Answer space = all
  4-attribute codes, each attribute in {0,1,2,3} (256 answers). Ground
  truth drawn uniformly, seeded (splitmix64).
- Executable constraints / queries: a fixed pool of 65 binary predicates
  over a code (attribute==value, attribute<k, attribute parity, pairwise
  equality/order, sum thresholds, two-attribute conjunctions). A reply is
  the truthful predicate value on the ground-truth code; evidence filters
  the consistent-answer set.
- Symbolic selector: among pool predicates, pick the one maximizing split
  balance of the remaining consistent set (maximize min(#true, #false);
  for a binary query this is monotone in information gain); ties broken by
  lowest predicate id. A predicate that does not split the remaining set
  is never selected while a splitting one exists.
- Solver stopping: stop iff exactly one consistent answer remains.
- Baseline A (noisy "LLM-like" stopping, SIMULATION — parameters are
  assumptions, not measurements of any LLM): same symbolic selector, but
  after each reply, if >1 answer remains, stop prematurely with
  p_early = 0.10 (guess = first remaining answer); if exactly 1 remains,
  continue asking (random pool predicate) with p_late = 0.30 per check.
  Query budget 60 for every arm. "Correct evidence-supported completion"
  = stopped with a singleton consistent set equal to ground truth within
  budget. A secondary arm repeats noisy stopping under the random
  selector (second query policy, descriptive).
- Baseline B (random / LM-like selector, simulation): uniform random
  predicate from the full pool each step (repeats and non-splitting
  predicates allowed, as an unguided questioner may ask them), solver
  stopping, budget 60 (cap counted if hit).
- Paired design: 2,000 episodes; identical ground truths across arms;
  independent seeded PRNG streams per arm/episode.

## Criteria (thresholds fixed before implementation)

- **C1 (solver soundness invariant):** in a sweep of >= 10,000 seeded
  random hypothesis spaces with truthful evidence applied step by step,
  the true answer is NEVER eliminated (0 violations), the consistent set
  is monotone non-increasing, and "stop" holds iff the consistent set is
  a singleton at every checked step (0 mismatches).
- **C2 (stopping gain):** solver stopping reaches >= 99% correct
  evidence-supported completion on the 2,000 paired episodes, and beats
  noisy stopping (Baseline A, symbolic selector) by >= 20 pp. (Paper
  reports 41.3–61.3 pp with a real LLM; 20 pp is the conservative bar for
  this simulation, whose noise parameters are assumed, not fitted.)
- **C3 (selector efficiency):** mean query count of the symbolic selector
  <= 0.65 x mean query count of the random selector (Baseline B), both
  under solver stopping, paired truths. (Paper: symbolic more than
  halves vs LM selector; 0.65 is the looser bar for a random-selector
  simulation.)
- **C4 (edge cases):** contradictory evidence yields an empty consistent
  set reported as CONTRADICTION (no crash, not treated as singleton);
  an already-singleton space stops with 0 queries; indistinguishable
  answers (duplicate attribute vectors, no splitting predicate) terminate
  as INDETERMINABLE within a bounded step count (no infinite loop);
  selector never returns a non-splitting predicate while a splitting
  predicate exists (checked in the C1 sweep).
- **C5 (determinism):** experiment.py run twice produces byte-identical
  results.json (no elapsed/time fields anywhere).
- **C6 (Rust parity):** zero-dependency Rust port; >= 2,000 seed-generated
  parity cases (symbolic-selector episodes, random-selector episodes,
  evidence-filtering sequences) produce an identical FNV-1a 64-bit digest
  in Python and Rust (0 mismatches); `cargo test` passes.

## Verdict rule

All of C1–C6 pass -> SUPPORTED (capped: no live LLM, baselines are
simulations with assumed parameters, so VERIFIED is not claimable).
C1 or C4 fails -> NEGATIVE (core mechanism broken). C2/C3 miss with
C1/C4 intact -> PARTIAL or NEGATIVE depending on direction/magnitude,
stated honestly. Infra failure -> BLOCKED with resume state.
