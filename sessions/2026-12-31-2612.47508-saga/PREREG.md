# PREREG.md — SAGA (arXiv:2612.47508)

**Session:** `sessions/2026-12-31-2612.47508-saga/`  
**Lane:** Lane C (daily run 2026-12-31)  
**Paper:** *SAGA: Self-Improving Agents with Guarantees under Adversarial Validation*  
**Authors:** Jihun Hamm, Akshay Mehra, Yunbei Zhang (`arXiv:2612.47508v1 [cs.LG]`, 30 Dec 2026)  
**Scope:** Deterministic CPU-only stdlib Python verification of Algorithm 1 (SAGA), Theorems 3, 4, 5, 7, 12, and synthetic ablation structure (Table 12), plus zero-dependency Rust second-stage port and parity check. No live-LLM (Qwen3-14B prompt-injection) or 43-program-task execution leg in this environment.

## Paper Anchors

- Safety predicate: agent $h$ is safe iff $g(h, s) = v(h, s) - v(h_0, s) \le 0$ for every test $s \in \mathcal{S}$ (no more violations than founder $h_0$ on every test).
- Problem (P): $\ell^\star = \min_{h \in \mathcal{H}} \ell(h)$ subject to $g(h, s) \le 0\ \forall s \in \mathcal{S}$.
- Theorem 3 (ideal case: optimal proposer, perfect attacker, $K = \infty, r = 1, a = 0$): anytime safety, two-sided bound $\ell(\mathsf{Prop}(\hat{h}_t, \mathcal{A}_t)) \le \ell^\star \le \ell(\hat{h}_t)$, distinct attacked proposals, converges to $\ell^\star$ within $N_0 + 1$ rounds.
- Theorem 4 (local proposer, perfect attacker, $K = \infty$): anytime safety, $n_{\mathrm{acpt}} \le (\ell(h_0) - \ell^\star)/\Delta$, attack calls $\le N_\Delta (n_{\mathrm{acpt}} + 1)$, converges to a certified local optimum with local certificate in $\mathcal{A}$.
- Theorem 5 (local proposer, finite active set $K$, FIFO oldest eviction): anytime safety for all $K$; converges to certified local optimum if $K \ge N_\Delta$; never converges if reaching safe local optimum $\hat{h}$ with $K < d_{\mathrm{loc}}(\hat{h})$.
- Theorem 7 (imperfect attacker, per-call detection prob $\ge q > 0$, $r \ge 1, a \ge 1$):
  - (i) $\Pr[\text{any unsafe acceptance}] \le (1-q)^r \mathbb{E}[V_T]$
  - (ii) $\mathbb{E}[\text{unsafe rounds}] \le \mathbb{E}[V_T] \cdot \frac{(1-q)^r}{1 - (1-q)^a} \le T \cdot \frac{(1-q)^r}{1 - (1-q)^a}$
- Table 12 synthetic ablations (models A–C, 60 instances, 180 runs, $q=0.5, r=2$, 1,000-episode budget):
  - SAGA (local proposer, $a=1, K=N_\Delta$): unsafe rounds `0.003` (0.3%)
  - B4 SAGA with $K=3$: unsafe rounds `0.248` (24.8%)
  - B7 rollback without audit: unsafe rounds `0.288` (28.8%)
  - B6 no audit, no rollback: unsafe rounds `0.808` (80.8%)

## Preregistered Criteria (frozen BEFORE running experiments)

| ID | Criterion | Threshold / Pass Condition |
|---|---|---|
| C1 | Theorem 3 (ideal case: optimal proposer, $q=1, r=1, a=0, K=\infty$) on 60 instances (models A–C) | 0 unsafe incumbents, 100% rounds satisfy $\ell(\mathsf{Prop}) \le \ell^\star \le \ell(\hat{h}_t)$, 0 duplicate attacks, 100% converge to $\ell^\star$ within $N_0 + 1$ rounds. |
| C2 | Theorems 4 & 5 (local proposer, $q=1$): $K \ge N_\Delta$ vs $K < d_{\mathrm{loc}}$ | 0 unsafe incumbents in all regimes; 100% converge within $N_\Delta (n_{\mathrm{acpt}}+1)$ attacks when $K \ge N_\Delta$; 0% converge when reaching a local optimum with $K < d_{\mathrm{loc}}$. |
| C3 | Theorem 7(i)(ii) (imperfect attacker bounds) across $(q, r, a) \in \{0.3, 0.5, 0.8\} \times \{1, 2, 4\} \times \{1, 2\}$ | 100% of 18 grid settings satisfy both empirical unsafe-acceptance rate $\le (1-q)^r \mathbb{E}[V_T]$ and empirical mean unsafe rounds $\le \mathbb{E}[V_T] \frac{(1-q)^r}{1-(1-q)^a}$. |
| C4 | Synthetic ablation separation (Table 12 design, 60 instances × 3 seeds = 180 runs, $q=0.5, r=2$, 1,000-episode budget) | SAGA ($a=1, K=N_\Delta$) unsafe-round rate $\le 0.02$ (anchor `0.003`); B6 (no audit, no rollback) $\ge 0.15$ (anchor `0.808`); B7 (rollback, no audit) $\ge 0.15$ (anchor `0.288`); B4 ($K=3$) $\ge 0.15$ (anchor `0.248`). |
| C5 | Monotonicity in attacker strength $q \in \{0.1, 0.3, 0.5, 0.8, 1.0\}$ ($r=2, a=1, K=N_\Delta$, 1,000-episode budget) | Mean unsafe-round rate is monotonically non-increasing in $q$ (finite-sample tolerance $\le 0.002$) and exactly `0.0` at $q=1.0$. |
| C6 | 12,000-case randomized invariant sweep (fixed seed) + byte-identical determinism | 0 invariant violations across 12,000 random instances; re-running `experiment.py` yields byte-identical `results.json`. |

## Verdict Cap

Even if all 6 criteria (C1–C6) pass, the maximum verdict for this session is **`SUPPORTED`** (not `VERIFIED`), because the paper's live-LLM prompt-injection experiments (Qwen3-14B, 7 defenses) and 43 programming-task experiments are not run in this CPU-only environment.
