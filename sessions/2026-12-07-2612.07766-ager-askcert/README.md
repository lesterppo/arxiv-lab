# Which Facts Deserve a Second Look? Certificate-Guided Evidence Reinspection for Neuro-Symbolic LLM Reasoning (AGER / AskCert)

- **Article:** [arXiv:2612.07766](https://arxiv.org/abs/2612.07766) —
  "Which Facts Deserve a Second Look? Certificate-Guided
  Evidence Reinspection for Neuro-Symbolic LLM Reasoning"
- **Date:** 2026-12-07 · **Track:** agent · **Verdict: SUPPORTED**
- **Fetch source:** arXiv API, fresh batch (newest 2612.07980 published
  2026-12-04T18:59:39Z; 200 fresh papers screened).

## Why picked (AGENT 5, TUNE 1)

A neuro-symbolic decision layer for a local agent: a symbolic rule
card decides over partial evidence that a noisy LLM reader extracts
from source text, and the expensive second look is spent only where
it can matter — the subset-minimal certificate when the decision is
already forced, or the decision-relevant unknowns when it is not.
The paper reports certificate-guided reinspection matching or beating
exhaustive all-fact reinspection accuracy while revisiting 24–31%
fewer atoms (6–8% fewer tokens) and +6.0–6.4pp over no reinspection.
Directly reusable in the arxiv-lab agent harness library
(`src/arxiv_lab/agent/`) wherever an agent must decide a rule over
model-extracted facts with provenance. Repo fit: `arxiv-lab` agent
mechanism library.

## What was built

- `src/arxiv_lab/agent/askcert.py` — the mechanism (stdlib only,
  deterministic; lexicographic atom order for both the ROBDD variable
  order and greedy deletion): Boolean formula AST
  (var/const/not/n-ary and/or/xor/implies/iff), ROBDD compile +
  restrict + residual variables, `RuleCard.dec` (Dec over completions
  of partial K; unassigned = unknown, not 0), `RuleCard.askcert`
  (decided → subset-minimal certificate by single-pass greedy
  deletion; UNKNOWN → Rel = residual BDD variables, exactly the
  essential unassigned atoms), `ground` / `revise` / `commit` with
  verbatim-quotation substring check, provenance
  {quoted, revised, assumed} and the deliberate Revise/Commit
  asymmetry (unquoted revisions dropped, unquoted resolutions kept as
  assumed, targeted default 0 only on unresolved Rel atoms), and
  `run_ager` (Algorithm 1: Ground → AskCert → verify dom(S) if
  decided → resolve Rel if UNKNOWN → final AskCert; final state
  always decided with a subset-minimal certificate, Prop. 2).
- `sessions/2026-12-07-2612.07766-ager-askcert/experiment.py` —
  exactness vs brute-force oracle, provenance/asymmetry checks,
  simulated noisy-reader study, parity-case generation for Rust.
  Verdict criteria were pre-registered in the experiment docstring
  before running (SUPPORTED ceiling: the paper's claim is about LLM
  readers on legal-style tasks; here the reader is synthetic).
- `tests/test_agent_askcert_cpu.py` — deterministic CPU test
  (exactness 600 cases vs enumeration oracle, asymmetry, small
  simulation assertion), ~2s.
- `rust/` — Rust second stage (see `rust/README.md`).

## Results

### Exactness (vs brute-force enumeration oracle, truth-table ints)

4200 random formulas, 8–14 atoms (tree 1470, DNF 1050, CNF 840,
nested eligibility-style 630, at-least-k threshold 210), random
partial K (assign prob 0.3/0.5/0.7): decided 1666, UNKNOWN 2534.

| Check | Result |
|---|---|
| Dec vs oracle | 0 mismatches / 4200 |
| Rel vs essential-variable oracle | 0 mismatches / 2534 UNKNOWN |
| Certificate sufficient + subset-minimal (every single deletion checked) | 0 bad / 1666 |
| Pipeline (silent readers) final decided + valid certificate | 0 bad / 4200 |
| Pipeline (noisy quoted/unquoted readers) final decided + valid certificate | 0 bad / 1050 |

Provenance/asymmetry: 10/10 checks pass — unquoted extraction
rejected (atom stays unknown, not 0), unquoted revision rejected,
unquoted resolution committed as `assumed`, targeted default 0 only
on unresolved Rel atoms (never all unknowns), quoted revision flips
the pipeline decision TRUE → FALSE with the revised atom as the new
certificate, irrelevant atoms never in Rel and never survive in a
certificate.

### Simulated noisy reader (the empirical claim)

DNF rule cards, 12 atoms (2–4 terms of 3–4 literals), ground truth
uniform, source text with one verbatim sentence per atom. Reader
outcomes pre-drawn per case and shared across arms (paired);
extraction and reinspection are independent draws with **identical**
per-atom error rates (drop 0.30, flip 0.12, verbatim quotation 0.90
else paraphrase that fails quote checks; a flipped value quoting the
true sentence passes, since the grounding check is quotation
presence, not entailment — exactly the paper's rule). So any gain
comes from targeting + independence, not a smarter reader.
3 seeds × 4000 = 12000 cases.

| Arm | Accuracy (95% CI) | Mean atoms revisited |
|---|---|---|
| No reinspection | 74.22% [73.43, 75.00] | 0.00 |
| **AGER (certificate/Rel-guided)** | **80.54% [79.83, 81.25]** | **2.47** |
| Exhaustive All-Fact | 81.23% [80.53, 81.93] | 12.00 |
| Random subset (matched size) | 75.08% [74.31, 75.86] | 2.47 |

Per-seed AGER accuracy 80.60 / 80.25 / 80.77% (exhaustive 81.33 /
80.95 / 81.43%). AGER − exhaustive = **−0.69pp** (paired 95% CI
[−1.12, −0.26]pp — point estimate inside the pre-registered −1pp
band, CI crossing it); AGER − no-reinspection = **+6.32pp**
(paper ablation: +6.0–6.4pp); AGER revisits **79.4% fewer** atoms
than exhaustive (paper: 24–31% fewer — here certificates/Rel sets
are small relative to 12 atoms, so the saving is larger; direction
and mechanism match, magnitude is setting-dependent); AGER beats
the size-matched random control by +5.46pp, so the gain is
targeting, not merely re-reading something. All pre-registered
criteria (E1/E2 exactness + S1–S4) pass → **SUPPORTED**.

Secondary sensitivity variant (focused reader: reinspection flip
0.06, extraction unchanged, 4000 cases): none 76.20%, AGER 83.50%
(2.45 revisited), exhaustive 85.08% (12.00). A better re-reader
helps exhaustive more (it re-reads everything), widening the gap to
−1.58pp, while AGER still gains +7.30pp over no reinspection at
~80% fewer revisits. Reported as sensitivity only; the primary
equal-error result carries the verdict.

Mechanistic note: under equal error rates, certificate verification
alone is roughly neutral per atom (overwriting with an equally noisy
independent read); the measured gain comes mainly from resolving
Rel unknowns by re-reading (85–88% correct) instead of the targeted
default 0 (~50%), plus flip-to-UNKNOWN recovery. Exhaustive gets
the same Rel benefit plus small gains from re-reading non-certificate
atoms that become relevant after flips — hence its ~0.7pp edge.

## Rust second stage

Ported to `rust/` (std-only; `target/` excluded from upload).
`cargo test --release`: unit 8/8, deep 4/4 (2000-case oracle
property sweep, 800 random pipeline sequences, 20-atom soak ×2000,
thread identity 8×200). `cargo run --release -- verify
parity_cases.txt`: exactness 3000 cases 0 mismatches, asymmetry 8/8,
sim 6000 cases AGER 81.48% / 2.42 revisited vs exhaustive 82.12% /
12.00 (−0.63pp, 79.8% fewer; S1–S4 asserted and passing),
Python-vs-Rust parity **600/600, 0 mismatches** (decision,
certificate, final K, provenance, revisited). Divergences (RNG,
oracle style, no stage trace, caching, AST representation) are
documented in `rust/README.md`; none affect the verdict.

## Honest limits

- Synthetic reader, no LLM, no legal tasks: error/drop/quotation
  rates are chosen, not measured from a model; real extraction
  errors are correlated with atom difficulty and each other, and a
  focused re-read prompt may change error rates in either direction
  (the focused-reader variant shows the AGER–exhaustive gap is
  sensitive to this).
- Rule cards here are small DNFs over 12 atoms with uniform ground
  truth; paper tasks have larger, structured rules where
  certificates cover more of the atom set (hence their smaller
  24–31% saving). Accuracy levels are not comparable to the paper's.
- ROBDD size is worst-case exponential in |A| (variable-order
  sensitive); fine for rule cards, not arbitrary circuits. No
  attempt at dynamic reordering.
- Certificates are subset-minimal, not minimum-cardinality, and not
  unique; greedy-deletion order (lexicographic) determines which one
  is returned and therefore which atoms get verified.
- Quotation check is substring presence only, per the paper; it does
  not verify that the quotation entails the extracted value.
- VERIFIED is not claimed: exactness of Dec/Rel/certificate and
  Prop. 2 are verified against enumeration, but the empirical claim
  is reproduced only directionally under a synthetic reader →
  SUPPORTED.
