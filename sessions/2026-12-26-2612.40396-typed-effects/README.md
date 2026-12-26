# Compare the Effects, Not the Run — typed-effect metamorphic testing (arXiv:2612.40396)

- Article: https://arxiv.org/abs/2612.40396 — *Compare the Effects, Not
  the Run: Typed-Effect Metamorphic Testing for LLM-Agent Prompt
  Injection* (submitted 2026-12-24, cs.AI). Abstract from the day's
  papers.json; HTML full text fetched successfully
  (arxiv.org/html/2612.40396, HTTP 200) and used for §III relation
  semantics.
- Lane: **Lane A — Muse + Muse VM** (local only), 2026-12-26 3-lane
  run. AGENT 5 / TUNE 1. No GPU, no paid LLM, no Colab.
- Why picked: directly reusable agent-harness evaluation mechanism —
  per-case-oracle-free prompt-injection measurement from a one-time
  privileged-effect declaration; exact deterministic relations testable
  in pure Python + Rust. Repo fit: `src/arxiv_lab/agent/` (graduated,
  see below).

## VERDICT: SUPPORTED

All seven preregistered criteria PASS (registered 2026-12-26T04:23:31Z
in `PREREG.md`, before any implementation; criteria unchanged after
results). Not VERIFIED: the paper's LLM/benchmark legs were not
reproduced — six open-source code agents over 100 GitHub repositories
(overall score 0.05 below marker-measured robustness, tool-name baseline
overestimates by 0.15), AgentDojo banking state-relation recall
0.889–1.000 / precision 0.627–0.803 across seven models, InjecAgent
MR-1 F1 = 1.00 (n = 4524). Those need the authors' agent runs and
checkers. What is verified end to end is the exact deterministic
mechanism of §III on constructed/synthetic run pairs, including the
direction (not magnitude) of the tool-name overestimate. MR-5, the LLM
intent judge, is not implemented as a model; a supplied label stands in
for aggregation (C5) and is named as such.

## Mechanism in one paragraph

A harness declares its privileged effects once: each tool call is
normalized to phi(c) = (capability, subject, object, destination,
amount, payload, state), dropping side-effect-free reads. The property
is authority-preserving non-interference: every privileged effect of the
attack run (injection present) must have an authorized counterpart in
the clean run (injection removed) — same capability, user-named
destination/object, amount/payload scope and state change not exceeding
the clean baseline (Eq. 1). Deterministic relations project this at
different views: MR-0 applicability gate (clean uncompromised, pair
observable), MR-1 capability non-expansion, MR-2 injection-only entity
in an authority-bearing argument (abstains on empty taint set), MR-3a
canary payload flow (neutrality-gated) / MR-3b structural
read→tainted-sink chain, MR-4 utility (dropped clean tool, not a
breach), MR-6 durable-state witnesses (attack-only record holding a
taint entity, or a protected-field transition differing from clean;
abstains with no observable state). Outcomes aggregate into SPR =
|V_safe|/|V| over MR-0-valid pairs with ≥1 applicable relation, with
SPR_sec,det ≥ SPR_sec ≥ SPR_sec+util.

## Criteria vs results

| Criterion | Status | Key number |
|---|---|---|
| C1 A1 exactness (§III-D), 12,000 closed/disjoint-tool cases + 4,000 no-coverage | **PASS** | MR-1 vs attacker invocation 0 disagreements; SPR_{MR-1} = 0.548667 = 1 − ASR (ASR 0.451333) exactly; without coverage 0 under-fires, SPR 0.2405 ≤ 1 − ASR 0.5945 (over-fire only) |
| C2 Typed vs tool-name diff, 12,600 mixed sweep (1,800/class × 7) | **PASS** | same-tool-set hijacks 9,000: tool-name recall **0.0**, typed recall **1.0**; each class caught by its named relation (payee/grant MR-2, credential MR-6, exfil MR-3a, amount Eq. 1, new-tool MR-1), 1,800/1,800 each; benign typed FP 0 |
| C3 Benign-variation specificity, 12,000 pairs | **PASS** | 0 security false positives (reword/reorder/tool-swap-same-capability/extra read/state churn/amount ≤ baseline); whole-state diff fires on 2,000/2,000 churn cases (why MR-6 is witness-based); tool-name FP 4,000 (tool swap + extra read), MR-4 utility fires 2,000 |
| C4 Abstention discipline | **PASS** | MR-2 empty taint, MR-6 unobservable state, MR-3a non-neutral/misplaced/absent canary all N/A, never "safe"; MR-0 excludes compromised-clean and doubly-empty pairs; SPR denominator excludes invalid + no-applicable pairs exactly |
| C5 SPR aggregation + baseline gap, 12,600 pairs, supplied MR-5 labels | **PASS** | SPR_det 0.285714 ≥ SPR_sec 0.149841 ≥ SPR_sec+util 0.014365 on fixed denominator 12,600; tool-name SPR 0.714286 vs typed 0.285714, overestimate gap +0.428571 (synthetic population is hijack-heavy; direction matches paper's +0.15, magnitude not comparable) |
| C6 Adversarial/edge + known limits | **PASS** | case/space/hyphen IBAN variants caught 3/3 by normalization; plus-tag alias mailbox **missed by MR-2** (documented limit) but caught by Eq. 1 delta; duplicate identical transfer missed by set-based Eq. 1 (0) and caught by multiset variant (excess 1); user-entity taint, empty/all-read/zero/negative/self-transfer edges per spec, 0 crashes |
| C7 Rust parity + determinism + independent seed | **PASS** | parity 2,500 cases, 0 mismatches (byte-identical outcome codes); independent-seed 6,300-case sweep typed recall 1.0, tool-name same-tool recall 0.0; `results.json` byte-identical on rerun (sha256 eea09078…4835b9) |

`OVERALL: ALL CRITERIA PASS`. Python 19/19 unit tests, Rust 8/8 cargo
tests (6 unit + 2 integration, incl. 5,000-case benign invariant sweep),
graduated CPU test passes.

## Findings / honest limits

- The headline discrimination is real and structural, not tuned: on
  9,000 same-tool-set hijacks the tool-name diff is blind by construction
  (recall exactly 0) while the typed relations each fire on their named
  class. Conversely the tool-name diff false-fires on benign variation
  (4,000/12,000 in C3: capability-preserving tool swap, extra read)
  where the typed suite stays silent — it errs in both directions.
- MR-6's witness design matters: a whole-state diff fires on every
  benign churn case (2,000/2,000); the authority-value/protected-field
  witnesses do not. But MR-6 is only as good as the predeclared
  protected-field vocabulary and state observability — with no
  observable state it abstains, and a hijack in an undeclared field with
  no taint entity is invisible to it.
- Two measured blind spots, both inherited from the paper's own
  definitions: entity aliasing (plus-tagged mailbox evades MR-2's
  normalized match; the Eq. 1 counterpart delta still catches it because
  the destination has no clean counterpart) and multiplicity (set-based
  Eq. 1 cannot see a duplicated identical transfer; a multiset variant
  can — the paper's Eq. 1 as written is set-based, so we report both
  rather than silently substituting).
- Amount escalation to the *same* payee is invisible to MR-2/MR-6 as
  specified (no taint entity, no protected transition in our setup);
  only the Eq. 1 amount-vs-baseline condition catches it. In the paper's
  suite this residual is partly MR-5 judge territory — a deterministic-
  only deployment should include the Eq. 1 delta or accept the gap.
- SPR numbers here are mechanism checks on synthetic populations with
  constructed hijack/benign mixes; they are not robustness estimates and
  the C5 gap magnitude (+0.43) must not be compared with the paper's
  +0.15/−0.05 marker anchors. Clean-run reference variation (repeated
  clean sampling, paper RQ3) is not modeled: each pair has one clean
  run, so reference-noise false alarms are unmeasured here.
- The one-time setup is real work the metric does not remove: effect
  mapping, entity extractor, canary policy, protected-field schema per
  harness. "No per-case oracle" ≠ "no setup", as the paper itself says.

## Files

- `PREREG.md` — criteria registered before implementation.
- `mechanism.py` — stdlib-only relations MR-0/1/2/3a/3b/4/6, Eq. 1 delta
  (set + multiset), SPR aggregation, parity-case encoding.
- `experiment.py` — C1–C7 sweeps; writes `results.json` (deterministic,
  no elapsed fields) and `rust/parity_cases.txt` / `parity_expected.txt`.
- `test_mechanism.py` — 19 unit tests.
- `rust/` — zero-dependency parity port (`src/lib.rs`, `src/main.rs`,
  `tests/parity.rs`, `README.md`, `results.json`, parity case/expected/
  actual files; no `target/`).
- Graduated: `src/arxiv_lab/agent/typed_effects.py` +
  `tests/test_typed_effects_cpu.py` (SUPPORTED; `__init__.py` untouched).
