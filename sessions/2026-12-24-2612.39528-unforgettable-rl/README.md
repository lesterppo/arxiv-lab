# Provably Unforgettable RL (PURL) — certified retention boxes (arXiv:2612.39528)

- Article: https://arxiv.org/abs/2612.39528 (Anisimov, Wicker,
  Belardinelli, 2026-12-23)
- Track: agent. AGENT 4 / TUNE 3 — certified parameter regions for a
  shared policy are directly reusable in agent continual-learning
  harnesses; the training leg is PPO/SAC-scale in the paper.
- Lane: **Muse + Antigravity VM** (Lane B of the 2026-12-24 3-lane run).
  Muse authored all code locally; execution in the Antigravity remote
  VM (devbox) via `ds_remote.py --bash` only — **no DeepSeek (0 tokens),
  no Gemini message sent (plan quota untouched)**. VM specs, dispatch
  count and claimed-vs-rerun: see Execution below.
- Why picked: assigned paper; core mechanism (IBP greedy cover + robust
  Bellman certificate + GrowBox + projection + MDP confidence sets) is
  exactly testable in pure Python+Rust on finite MDPs. No fallback needed.

## VERDICT: SUPPORTED

All six preregistered criteria (PREREG.md, written before implementation)
PASS in the VM run and in the independent local re-run, with
`results.json` byte-identical between them. Not VERIFIED: the paper's
PPO/SAC benchmark leg (FrozenLake/MountainCar/CartPole/Acrobot, 10 seeds,
1M steps/task, 64M–12B-transition confidence sets) was not reproduced;
task training here is cross-entropy imitation of exact optimal actions,
and GrowBox is a coordinate-greedy variant of the paper's log-volume
ascent. The certificate mathematics, retention guarantee, plasticity
trade-off and confidence-set behaviour reproduced at bounded scale.

## Mechanism in one paragraph

After learning task k, PURL certifies a parameter box Theta_k around
theta_k such that every policy in the box has expected return
>= J_k^min = J_low + zeta (Jhat_k - J_low) on task k (eqs. 9–10).
Certification: parameter-interval IBP bounds pairwise logit differences
over the box; an action is excluded from the greedy cover only if proved
strictly dominated throughout the box (ties retained); a robust
finite-horizon backward induction then minimises over cover actions and
over (s,a)-rectangular MDP uncertainty (interval-simplex LPs) to give
L_k(Theta) (eqs. 5–7, Thm 1). Later training is projected (clamped) onto
the intersection of certified boxes, so all previous guarantees hold
simultaneously with probability >= 1 - sum delta_k (Cor. 1); old-task
data is discarded. AP/AIP/AF bounds follow eq. 13.

## Results vs preregistered criteria

| Criterion | Status | Key numbers |
|---|---|---|
| C1 Soundness + singleton tightness | **PASS** | 160 random MDP/box cases x 100 sampled theta (uniform+corner): 0 violations of L <= J(theta); 159,600 cover checks, 0 misses; singleton \|L-J\| = 0.0 at 1e-10 rounding (154 margin cases); min slack J-L = 0.174 |
| C2 Retention (Cor. 1) | **PASS** | Final theta in all boxes; retention slack min +0.0063 (J_i(final) - J_i^min); AF 0.0269 <= eq.13 bound 0.1618, <= 0.10, and << FT AF 0.9938 |
| C3 Plasticity | **PASS** | AP 0.7184 >= 0.55, >= frozen 0.2500 + 0.15; mean stage improvement 0.727 |
| C4 Confidence sets | **PASS** | Coverage 400/400 at delta=0.05 (n=1000/(s,a), union-bound Hoeffding — conservative); 4,000 conditional soundness checks, 0 violations; mean gap J-L_conf: 4.495 (n=100) -> 1.391 (1k) -> 0.649 (10k) -> 0.442 (100k) |
| C5 GrowBox / monotonicity / LP | **PASS** | LP vs brute-force vertices: 1,200 cases, max diff 0.0 at 1e-10 rounding; L monotone in box scale: 200 boxes x 5 scales, 0 violations; grown boxes L >= J^min, 100% params positive halfwidth, log-volume >> uniform box (e.g. -485 vs -653) |
| C6 Rust parity | **PASS** | 240 shared cases: max \|L_py - L_rs\| = 0.0 at 1e-10 rounding (<=1e-9 required), 0 cover mismatches; cargo 9/9 |

Sequential leg (4 slippery 5x5 gridworlds, goals at 4 corners, T=50,
gamma=0.98, task-id input as in the paper's TIL setup, zeta=0.9,
H=16 MLP, 1500-epoch projected Adam CE per task; scaled returns):

| Method | Final scaled returns | AP | AIP | AF |
|---|---|---|---|---|
| **PURL (coordinate GrowBox)** | 1.000 / 0.993 / 0.720 / 0.160 | **0.718** | **0.912** | **0.027** |
| Unconstrained fine-tuning | 0.000 / 0.000 / 0.019 / 1.000 | 0.255 | 0.522 | 0.994 |
| Frozen after task 1 | 1.000 / 0 / 0 / 0 | 0.250 | 0.521 | 0.000 |
| L2-to-previous lambda=1 | 0.551 / 0.001 / 0.474 / 0.803 | 0.457 | 0.719 | 0.556 |
| L2 lambda=10 / 100 | = frozen | 0.250 | 0.521 | 0.000 |
| Uniform-halfwidth box ablation | 1.000 / 0.001 / 0 / 0 | 0.250 | 0.521 | 0.000 |

Certified bounds (eq. 13) for PURL: AP >= 0.669 (achieved 0.718),
AIP >= 0.827 (achieved 0.912), AF <= 0.162 (achieved 0.027) — bounds
hold and are informative, mirroring the paper's tightness pattern
(AP/AIP tight, AF loose because peaks are bounded only by the optimum).

Extra init seeds (descriptive, same protocol): seed 39529 AP 0.812
AF 0.0001, seed 39530 AP 0.750 AF 0.0001; retention slack >= 0 and final
theta in all boxes on both. Per-task plasticity is seed-variable (a
later task sometimes barely moves within the intersection box, then the
next learns fully) — AP/AF are robust, individual task uptake is not.

Findings worth noting:

- **Box shape is the mechanism.** A uniform-halfwidth box passing the
  same certificate (halfwidth 0.15–0.26) destroys plasticity completely
  (AP 0.250 = frozen), as does a sensitivity-weighted box in prototyping.
  Coordinate-grown boxes (median halfwidth 0.41–2.0, log-volume hundreds
  of nats larger) retain and still learn. This supports the paper's
  log-volume GrowBox design over naive radius constraints.
- **Regularisation is not a substitute.** L2-to-previous either forgets
  (lambda=1: AF 0.556) or freezes (lambda>=10: AP = frozen); no lambda
  tested gets retention + plasticity, and none certifies a bound.
- **Certificate is near-tight where it binds:** min retention slack
  +0.0063 on task 3 — the box, not slack in the bound, is what limits
  later learning. Singleton certificates equal exact returns.
- **Confidence sets are conservative at practical n:** 400/400 coverage
  at nominal 95% (union bound over 216 intervals), and the certified
  gap is still 0.44 at n=100k/(s,a) in our small-MDP config (box-cover
  relaxation contributes a floor). Directionally matches the paper's
  need for 64M+ transitions for tight unknown-MDP bounds.

## Execution (lane provenance)

- VM: devbox, 4 vCPU, 16,010 MB RAM, 85 GB free disk, Python 3.12.16,
  cargo/rustc 1.100. Muse authored all code on the Muse VM (with local
  debug/prototype runs); the full experiment was then executed in devbox
  via `ds_remote.py --bash` only, and independently re-run locally.
- Dispatches: 23 bash dispatches total. Two early dispatches hung and
  exposed a real workflow bug (below): a multiline script inlined into
  the typed terminal line, and a 39.7 KB single-line upload. After the
  fix: 1 multiline retest, 15 chunked-upload dispatches (2000-char
  base64 chunks, as `ds_remote --install` does; tarball sha256
  a79a294d... verified in VM), 1 extract, 1 run (21 Python tests +
  cargo test/build + experiment, 377 s dispatch, experiment 6m01),
  1 fetch (results.json base64, sha256-verified).
- Claimed (VM) vs re-run (Muse VM): VM C1-C6 ALL PASS, PURL
  AP 0.7184 / AIP 0.9124 / AF 0.0269; local re-run (21/21 Python,
  9/9 cargo, experiment 3m24) reproduced every number;
  `results.json` byte-identical (sha256
  3b9580cdb83372085f7d923a94857f96bae02fef00a92aab99e4ea24adf7cfd9),
  `parity_cases.json` hash also identical.
- DeepSeek tokens: 0 (no DeepSeek turn sent). Gemini quota: untouched
  (bash-mode dispatch only, no message into the remote conversation).
- Workflow issue hit and fixed: `ds_daemon.py` inlined the bash command
  into the typed terminal line (`{ cmd; }`), so multiline scripts broke
  (UI submits lines separately; trailing `; }` = syntax error, dispatch
  hangs to timeout) and a ~40 KB single line hung the typed input.
  Fix: daemon base64-wraps every command (`wrap_command`, decoded in
  VM; exit status preserved), payloads uploaded in 2000-char chunks.
  Live-retested in devbox (multiline script, 11 s dispatch after daemon
  restart/resume), unit tests 3/3, genericized sync to
  `antigravity-deepseek-remote-repo` staging (commit aac8338, privacy
  sweep clean, CI-equivalent commands pass locally; public push not
  done in this lane).

## Files

- `PREREG.md` — criteria/thresholds registered before implementation.
- `mechanism.py` — stdlib-only PURL core (MDP, MLP policy, IBP cover,
  robust certificate, GrowBox/uniform box, projected CE training,
  Hoeffding confidence sets, AP/AIP/AF).
- `experiment.py` — C1–C6 legs, sequential baselines/ablation, extra
  seeds, soak (S=200, T=100); deterministic elapsed-free `results.json`;
  regenerates `parity_cases.json` (not pushed, 1.7 MB generated file).
- `test_mechanism.py` — 21 unittest tests (ties, terminal, gamma=0,
  infeasible LP, projection/intersection, GrowBox, confidence, soak).
- `rust/` — dependency-free Cargo project (`src/lib.rs` certificate +
  cover + JSON parser + 9 tests, `src/main.rs` parity binary).
- `results.json` — deterministic machine-readable output.

## How to run

```bash
python3 test_mechanism.py            # 21 tests
cd rust && cargo test --offline && cargo build --release --offline && cd ..
python3 experiment.py                # C1-C6, writes results.json (~3-4 min)
```

## Limits (honest scope)

- **Not the paper's benchmarks.** No PPO/SAC, no MountainCar/CartPole/
  Acrobot, 1 main seed (+2 descriptive) vs paper's 10; gridworlds are
  FrozenLake-like only. AP here (0.718) is not comparable to paper AP.
- **Training substitute.** CE imitation of exact optimal actions
  (full-batch Adam, projected) replaces RL training; the tested
  mechanism is certification + box growth + projection.
- **GrowBox variant.** Coordinate-greedy halfwidth doubling with
  re-certification, not log-volume ascent with augmented-Lagrangian
  margin constraints; same contract (eq. 10), different search.
- **Confidence sets.** Hoeffding union bound for transitions+rewards,
  not binomial-KL; reward lower bound is per-(s,a) scalar (conservative
  decoupling from successor coupling). Gap-vs-n leg uses exact-count
  widths (phat=p) over 20 configs; coverage leg uses real sampling.
- **Rust scope.** Certificate/cover/LP core only; training, GrowBox and
  sampling are Python-only. Parity is on shared generated cases.
- **Float soundness.** IBP padding 1e-10(1+|D|) as in the paper; not a
  machine-checked floating-point error analysis (paper notes the same).
- Known-MDP certificates in the sequential leg (paper's Table 3 control
  runs also certify on exact MDP during adaptation; unknown-MDP bounds
  are the separate C4 leg here).
