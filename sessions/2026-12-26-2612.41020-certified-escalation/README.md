# Certified Escalation — when to escalate context selection (arXiv:2612.41020)

- Article: https://arxiv.org/abs/2612.41020 (Qi, He, Zhang, Xu, 2026-12-24);
  full text retrieved via arXiv HTML.
- Track: agent. AGENT 5 / TUNE 2 — a certifiable stopping rule for
  fixed-size context/memory selection (surface scores vs pairwise
  redundancy vs one joint certificate) is directly reusable in a local
  agent harness; no training component.
- Lane: **Lane B — Muse + Antigravity VM (direct, zero quota/API)**.
  Muse authored all code locally; execution in the Antigravity remote VM
  (devbox, 4 vCPU / 16 GB, Python 3.12.16, cargo 1.100) via
  `ds_remote.py --bash` only — **no DeepSeek (0 tokens), no Gemini
  message sent**. Upload: tarball sha256 `a023357d…01982` in 5 base64
  chunks of <=4 KB (terminal typing ~90 s/chunk). VM run: Python tests
  593 checks, cargo 9/9, experiment all-pass. Independent local re-run
  produced **byte-identical `results.json`** (sha256 `b7300bef…4867`
  both sides; `parity_cases.json` sha256 `bd03f1e8…be7e3` identical;
  Cargo.lock identical).
- Why picked: assigned paper; exact-oracle mechanism (monotone submodular
  objective, certificate, audit families, compression decomposition) is
  exactly testable in pure Python+Rust against a brute-force oracle.

## VERDICT: SUPPORTED

All eight preregistered criteria (PREREG.md, written before implementation;
one disclosed wording amendment to C6 before the VM run, thresholds
unchanged) PASS in the VM run and the independent local re-run. Not
VERIFIED: the objective is an exact coverage+GF(2)-rank operationalization
of retained task information, not measured mutual information of real
messages; prompted-judge and benchmark claims (LongMemEval-S accuracy
0.705->0.840, evidence retention, judge-error bound Prop. 6, ~50 API
requests/item) were not reproduced — no LLM in this leg.

## Mechanism in one paragraph

f(S) = weighted coverage of latent facts + GF(2) rank of parity masks
(normalized monotone submodular; integer units, paper's ln 2 dropped).
CE drops zero-singleton messages, labels every pair COPY / INDEP /
PARTIAL, merges COPY components to one max-singleton representative each
(pool R), and — if the partition is valid (COPY cliques, cross-block
INDEP) — spends one joint query: f(R) = sum of singleton values accepts
and certifies the top-K representatives optimal. On rejection or invalid
partition, the audit scans representatives in singleton order keeping only
positive-marginal messages (<= n extra nested queries). Baselines: surface
top-K by singleton; pairwise representative top-K (no joint/audit).
Compression: total loss separates into selection omission + compression
loss, the former fixed before any compressor sees the window.

## Results vs preregistered criteria

| Criterion | Status | Key numbers |
|---|---|---|
| C1 Certificate soundness | **PASS** | 12,000 random instances vs brute-force oracle: 4,097 accepts, **0 accept-not-optimal**; 7,903 reject/invalid; accepted branch always 1 joint + 0 audit queries. CE optimal overall 9,582/12,000 (audit is not optimal on general PARTIAL instances — see limits) |
| C2 Surface limit (Thm 2) | **PASS** | K=2..12 copy construction: surface ratio exactly 1/K, CE exactly 1; random-selection expected ratio by exact enumeration (K<=8, up to 12,870 subsets) equals 1/K + (K-1)/(2K) exactly |
| C3 Pairwise limit (Thm 6) | **PASS** | Recap cells (r,K) = (2,3),(3,6),(3,7),(4,10),(5,20),(6,63): all pairs INDEP, pairwise ratio exactly r/K (down to 6/63), joint certificate rejects every cell, audit ratio exactly 1; singleton+pair table identical to all-private instance (checked n<=25) |
| C4 Audit families (Thms 3–4) | **PASS** | 1,200 randomized recap + 1,200 disjoint copy-plus-recap instances: CE = brute-force optimum in all 2,400; audit queries <= n; query-count formula exact |
| C5 Compression separation (Thm 5) | **PASS** | 2,400 instances x 3 compressors: identity exact, both terms >= 0, omission invariant across compressors, compressor never exceeds f(S); paper K=B=4 example exact (omission 3 / compression 0; distinct-facts omission 0 / keep-2 loss 2) |
| C6 Query hierarchy | **PASS** | Joint query spent iff partition valid (0 violations / 12,000); audit <= \|R\|; any PARTIAL pair => invalid partition (64,456 PARTIAL pairs observed, 0 certified); zero-singleton never selected; pair count = C(m,2) exact |
| C7 Rust parity | **PASS** | 2,400 shared cases, **0 mismatches** (selected, value, accepted, valid, query counts, optimum, surface/pairwise values); cargo 9/9 (VM and local) |
| C8 Determinism | **PASS** | In-experiment re-run core hash identical (`20d2204f…fbf9`); `results.json` byte-identical VM vs local |

Python unit/edge tests 593 checks (VM and local), incl. Fig. 1 running
example, XOR triple (pairwise 2/3, audit 3/3), COPY-chain invalid
partition, PARTIAL overlap, K=0 / K>=n / empty / all-zero edges.
Graduated to `src/arxiv_lab/agent/certified_escalation.py` +
`tests/test_certified_escalation_cpu.py` (3,000-instance sweep, 1,246
accepts all optimal; passes).

## Honest limits

- Exact queries only: the paper's practical claim rests on prompted
  judges answering pairwise/joint queries; judge error, LongMemEval-S and
  controlled-history accuracy/retention, and call-cost accounting are
  untested here (verdict cap stated in PREREG).
- Objective class is coverage + matroid rank — a proper subset of
  normalized monotone submodular functions, and of mutual-information
  objectives under conditional independence. Certificate soundness is
  proved for the general class in the paper; our sweep evidences it on
  this subclass (which does include the paper's copy and recap
  constructions exactly).
- Audit optimality is family-scoped, as in the paper: on general random
  instances with PARTIAL redundancy CE was optimal in only 9,582/12,000
  cases. The certificate never falsely accepts, but rejection + audit is
  a heuristic outside the analyzed families — escalate further (e.g.
  value-oracle greedy, 1-1/e) there.
- Query cost is O(n^2) pairs before the joint check; no attempt to
  reproduce the paper's judge-call counts or to optimize pair querying.
- Compression leg uses unit-word facts and an abstract retain-t
  compressor; real summarizer loss under a word budget is untested.

## Files

PREREG.md, mechanism.py, experiment.py, test_mechanism.py, results.json,
parity_cases.json, rust/ (Cargo.toml, Cargo.lock, src/lib.rs, src/main.rs,
README.md — no target/). Graduated:
`src/arxiv_lab/agent/certified_escalation.py`,
`tests/test_certified_escalation_cpu.py`. Not pushed (driver lands).
