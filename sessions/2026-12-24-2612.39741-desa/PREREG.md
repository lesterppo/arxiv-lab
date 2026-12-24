# PREREG — arXiv:2612.39741 DESA exact-mechanism test

Paper: arXiv:2612.39741 "DESA: Delivered-Energy Spectral Allocation for
Merging Reinforced Experts" (Zhao et al., submitted 2026-12-23).
Lane: Muse + Muse VM (local only), Lane A of the 2026-12-24 3-lane run.

Registered: 2026-12-24T12:38:35Z, BEFORE implementation. No criterion below
may be changed after results are seen.

## Scope

We test the exact mechanism (paper Sections 3.2, 4, Appendix A.3-A.5,
Algorithms 1-2), not the 7B/VLM benchmark claims (Table 2: DESA 68.62 avg
acc / 82.29 recovery; Table 3: 57.34 / 114.70), which need GPU expert
pools and are out of scope for this lane. Mechanism, per weight tensor:
rank-k truncated SVD per expert task vector delta_i; pool singular values
s with expert blocks B_i; shared orthogonal frames via Gram polar factors
Utilde = U Gu^{-1/2}, Vtilde = Gv^{-1/2} V; retained energy
e_i = sum_{a in B_i} s_a^2, alpha_i = e_i / sum_j e_j (Eq. 2);
reference u_i = e_i^{1-beta}, M = sum u_i (Eq. 3); target
t* = argmin generalized-KL D(t||u) s.t. sum t = M,
t_i >= phi_i alpha_i M (Eq. 5), closed form t*_i = max(phi_i alpha_i M,
lambda u_i) (Eq. 6), computed by CLAMPRENORM (Algorithm 2);
block rescale s_alloc_a = sqrt(t*_{block(a)} / e_{block(a)}) s_a (Eq. 7);
global renormalisation ||s_alloc||_2 = ||s||_2; Delta = Utilde diag(s_alloc)
Vtilde, theta_merge = theta_0 + s_c Delta (Eq. 8).

## PREREGISTERED CRITERIA

C1 (TSV identity / Prop. 1): beta=0, phi=0 gives t* = e exactly (to 1e-12
relative), s_alloc = s after renormalisation (gamma = 1), delivered share
= alpha_i, and in the shared orthogonal frame ||c_i||_F^2 = e_i for each
expert block; frame orthonormality ||Utilde^T Utilde - I||_F and
||Vtilde Vtilde^T - I||_F < 1e-9 on well-conditioned synthetic pools.

C2 (beta interpolation, Eq. 3-4): with phi=0, shares q_i(beta) are exactly
proportional to e_i^{1-beta}; beta=0 recovers alpha, beta=1 is exactly
uniform (1/N), beta>1 reverses the ordering w.r.t. e (largest e gets
smallest share, ties aside); share entropy is nondecreasing on
beta in {0, 0.25, 0.5, 0.75, 1} and max/min share ratio nonincreasing,
on every heterogeneous pool tested (max e / min e >= 7, the paper's
energy-heterogeneity factor 7.02).

C3 (CLAMPRENORM = KL projection, Props. 2-3): on a seeded random sweep
(N in 2..64, e log-uniform over up to 1e12 dynamic range, beta in
[0, 4], phi_i in [0, 0.999]) plus adversarial cases (floors summing near
1 in floorfrac, one dominant expert, equal e, N=2), CLAMPRENORM output
matches an independent bisection oracle for lambda in
t_i = max(phi_i alpha_i M, lambda u_i) to < 1e-9 relative; floors hold
(t_i >= phi_i alpha_i M - 1e-12 rel), sum t = M to 1e-12 relative,
iterations <= N, and the KKT form holds (unclamped t_i / u_i all equal).

C4 (rescaling + renormalisation, Prop. 4): pre-renorm block energy equals
t*_i (1e-12 rel); post-renorm block shares equal t*_i / M; total
||s_alloc||_2 = ||s||_2 (1e-12 rel); within-block singular-value ratios
preserved exactly; ||Delta_DESA||_F = ||s||_2 (1e-9 rel) in the shared
frame; omitting renormalisation inflates the norm by the predicted
factor ||s_alloc_pre|| / ||s|| (reported, paper Fig. 4 analogue).

C5 (directional utility under a stated synthetic recovery model — our
model, not the paper's benchmarks): recovery r_i(share) = 1 - exp(-share /
tau), tau = 0.15, equal sensitivity, heterogeneous pools (N=5, e
log-normal, conditioned max/min >= 7). (a) Mean recovery strictly
increases beta=0 -> 0.5 -> 1 in >= 90% of 2000 seeded pools and on
average. (b) Floor protection at aggressive equalisation beta=3:
phi = 0.886 on the largest-e expert (paper's embodied floor value),
0 elsewhere, gives mean recovery >= unfloored beta=3 on average over the
same pools, and the floored expert's share >= phi * alpha_max exactly.
This tests direction only; it cannot validate Table 2/3 numbers.

C6 (Rust parity): Rust implementation of allocation (Eqs. 2-3, 5-7 +
renorm) on the same deterministic case list as Python (fixed grid +
seeded sweep, >= 500 cases): max abs share diff < 1e-12, 0 floor/sum
violations in either implementation.

C7 (scale / determinism): allocation correct (floors + sum) at N=100000
experts; full operator runs on 64x48 synthetic task vectors, N=8, k=6;
experiment.py rerun produces byte-identical results.json (elapsed-free).

## Definitions fixed in advance

- e_i > 0 required (paper: u in R_{>0}^N); e_i <= 0, beta < 0,
  phi_i outside [0,1), sum_i phi_i alpha_i >= 1, empty input, NaN/Inf,
  and length mismatches raise ValueError. These are unit-tested edges,
  not criteria failures.
- Singular/ill-conditioned Gram (duplicate expert directions): polar
  factor via eigendecomposition with eigenvalues floored at
  1e-12 * lambda_max; documented divergence from the paper (which
  assumes Gu, Gv invertible); orthonormality then holds only on the
  retained subspace and is reported, not asserted, for that case.
- Relative tolerance: |a-b| <= tol * max(1, |b|) unless stated.
- Verdict mapping: all C1-C7 pass => SUPPORTED (mechanism exact;
  benchmark claims untested, so not VERIFIED). Any of C1-C4/C6 fail =>
  PARTIAL or NEGATIVE depending on whether the paper's stated identity
  itself fails (NEGATIVE) vs our implementation limits (PARTIAL).
  C5 fail alone => PARTIAL with the directional claim not reproduced
  under the stated model.
