# DESA — delivered-energy spectral allocation (arXiv:2612.39741)

- Article: https://arxiv.org/abs/2612.39741 — *DESA: Delivered-Energy
  Spectral Allocation for Merging Reinforced Experts* (Zhao et al.,
  submitted 2026-12-23, cs.LG).
- Lane: **Muse + Muse VM** (local only) — Lane A of Peter's
  2026-12-24 arxiv-lab 3-lane run. No GPU, no paid LLM, no Colab.
- Why this paper / no fallback: assigned paper; abstract + HTML full text
  show an exact arithmetic mechanism (Eqs. 2-8, Algorithms 1-2,
  Props. 1-4) testable in pure Python + Rust, so the 2612.39507 fallback
  was not needed. The 7B/VLM benchmark claims need GPU expert pools and
  are out of scope for this lane (see Limits).

## VERDICT: SUPPORTED

All seven preregistered criteria PASS (registered 2026-12-24T12:38:35Z in
`PREREG.md`, before implementation). Not VERIFIED: the paper's headline
benchmark claims (language pool DESA 68.62 avg accuracy / 82.29 mean
recovery vs TSV 66.57 / 72.93; vision-language 57.34 / 114.70) were not
reproduced — this session verifies the exact allocation mechanism and its
stated identities end to end on synthetic task vectors, plus directional
utility under a stated synthetic recovery model (C5).

## Mechanism in one paragraph

Per weight tensor, each expert task vector `delta_i` gets a rank-k
truncated SVD; singular values are pooled into blocks `B_i` and a shared
orthogonal frame is built from Gram polar factors
`Utilde = U Gu^{-1/2}`, `Vtilde = Gv^{-1/2} V`. Retained energy
`e_i = sum_{a in B_i} s_a^2`, TSV share `alpha_i = e_i / sum e` (Eq. 2) —
in TSV the delivered share equals `alpha_i` exactly (supply-determined
allocation, Prop. 1). DESA instead targets
`u_i = e_i^{1-beta}` (Eq. 3; beta=0 supply, beta=1 uniform, beta>1
favours under-supplied experts), projected under retention floors
`t_i >= phi_i alpha_i M` as the generalized-KL projection (Eq. 5) with
closed form `t_i = max(phi_i alpha_i M, lambda u_i)` (Eq. 6), computed by
CLAMPRENORM (Algorithm 2). It realises `t` by block-wise rescaling
`s_alloc_a = sqrt(t_{block(a)} / e_{block(a)}) s_a` (Eq. 7), then a
global renormalisation `||s_alloc||_2 = ||s||_2`, and reconstructs
`Delta = Utilde diag(s_alloc) Vtilde` (Eq. 8).

## Criteria vs results

| Criterion | Status | Key number |
|---|---|---|
| C1 TSV identity (beta=0, phi=0: t=e, gamma=1, delivered=e_i, orthonormal frame), 20 pools 32x28, N=5, k=4 | **PASS** | max delivered rel err 1.14e-14; max ortho err 1.38e-13; max gamma err 4.4e-16 |
| C2 beta interpolation (shares prop. e^{1-beta}; beta=1 uniform; beta>1 reversal; entropy/ratio monotone), 200 pools, max/min e >= 7 | **PASS** | 200/200 pools on all three monotonicity/reversal checks; max proportionality err 2.2e-16 |
| C3 CLAMPRENORM = KL projection vs independent bisection oracle, 3008 cases (N 2..64, e range to 1e12, beta to 4, phi to 0.999, + adversarial) | **PASS** | max oracle share err 3.3e-16; 2405/3008 cases clamped; iterations <= N (max ratio 1.0); max KKT rel err 5.6e-16 |
| C4 Rescaling + renorm (Prop. 4), 500 random block cases + 10 full-frame pools | **PASS** | max pre-block rel err 7.0e-16; max post-share err 4.4e-16; max \|\|Delta\|\|_F rel err 2.5e-15 |
| C5 Directional utility, synthetic recovery `1-exp(-share/0.15)`, 2000 heterogeneous pools | **PASS** | mean recovery beta 0/0.5/1 = 0.5505 / 0.6687 / 0.7364, strict increase 2000/2000 pools; beta=3 floor (phi=0.886 on largest) 0.4889 vs unfloored 0.3961 |
| C6 Rust parity, 610 cases | **PASS** | max share diff 4.4e-16 (< 1e-12), 0 floor/sum violations |
| C7 Scale + determinism | **PASS** | N=100000 allocation: sum err 0.0, 3045 clamped, 3 iterations; full operator 64x48 N=8 k=6 delivered-share err 5.2e-14; `results.json` byte-identical on rerun (sha256 3841fe4e...0613) |

`OVERALL: ALL CRITERIA PASS`. Python 27/27 unit tests, Rust 10/10 cargo
tests.

## Findings / honest notes

- The allocation identities are exact, not approximate: CLAMPRENORM
  matches the KKT closed form to float64 noise even at 1e12 dynamic
  range and floors at phi=0.999, and delivered shares in the shared
  frame equal target shares to ~1e-13. The mechanism does exactly what
  the paper's algebra says.
- Shares are invariant to global rescaling of all task vectors
  (unit-tested at 37x and e-scale 1e+-8); the pre-renormalisation norm
  factor `||s_alloc_pre|| / ||s||` is **not** scale-invariant (it depends
  on the absolute energy units when beta != 0) — in our C4 sweep its
  median was 0.42 and max 466.6, vs the paper's 37.0x at their operating
  scale (Fig. 4). Renormalisation is essential either way; the factor's
  size/direction is an artefact of units, not a property of beta alone.
- Frame orthonormality requires `r = kN <= min(m, n)` (pooled atoms must
  fit the tensor); with r > min(m,n) no orthonormal frame exists and
  delivered shares deviate from targets. The paper's tensors satisfy
  this implicitly; our operator does not enforce it (documented).
- Singular Gram (duplicate expert directions): eigenvalue floor
  `1e-12 * lambda_max` in the polar factor keeps the operator finite;
  the paper assumes invertibility. Orthonormality then holds only on
  the retained subspace (unit-tested for finiteness, not asserted).
- `e_i = 0` experts are rejected (paper: `u in R_{>0}^N`; Eq. 7 divides
  by `e_i`). A zero-energy expert cannot receive budget under DESA as
  stated — worth knowing before applying it to pools with dead experts.
- Gram-based truncated SVD drops components with
  `sigma <= 1e-8 * sigma_max` (noise floor of the squared Gram);
  blocks can shrink below k for near-low-rank experts.

## Limits (honest scope)

- **Benchmark claims untested.** Table 2/3 accuracy/recovery, the
  delivered-share/recovery Spearman rho=0.915, apparent-sparsity
  statistics (72.48% bf16 zeros, energy ratio 7.02, shares 4.51-39.62%),
  and beta=1.5+floor optimality all need the real RLVR expert pools
  (Qwen2.5-7B / OneThinker) on GPU. Nothing here validates them.
- **C5 is our model, not theirs.** Equal-sensitivity concave recovery
  makes uniform optimal by construction, so beta -> 1 helping is close
  to tautological; it checks direction and floor mechanics only. The
  paper's beta=1.5 > uniform result relies on asymmetric sensitivity,
  which this session does not model.
- Synthetic task vectors are Gaussian with heterogeneous scales, not
  RLVR updates; no claim about real spectral concentration `ef_k(i)`.
- Pure-Python Jacobi eigensolver: fine at these sizes (full experiment
  ~24 s), not a production merging implementation. Use the authors'
  MergeKit-based code for real checkpoints.

## Files

- `PREREG.md` — criteria + definitions registered before implementation.
- `mechanism.py` — stdlib-only DESA operator (Jacobi eigh, truncated SVD,
  polar frame, allocation, CLAMPRENORM, rescaling); docstring cites
  arXiv id.
- `experiment.py` — C1-C7 evaluation, deterministic `results.json`
  (elapsed-free).
- `test_mechanism.py` — 27 unittest tests incl. edges/adversarial
  (cascading clamps, duplicate experts, extreme range, invalid inputs).
- `rust/` — dependency-free Cargo project: `src/lib.rs` (allocation core
  + 10 tests), `src/main.rs` (stdin parity driver), `Cargo.toml`,
  `Cargo.lock`. No `target/` pushed.
- `results.json` — machine-readable deterministic output.
- `README.md` — this file.

## How to run

```bash
cd sessions/2026-12-24-2612.39741-desa
python3 test_mechanism.py            # 27 tests
cd rust && cargo test --offline      # 10 tests
cargo build --release --offline && cd ..
python3 experiment.py                # C1-C7, writes results.json
```

`RUST_BIN` overrides the Rust binary path for parity (C6).
