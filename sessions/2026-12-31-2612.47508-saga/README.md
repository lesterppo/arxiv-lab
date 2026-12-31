# SAGA — `arXiv:2612.47508` (Lane C, 2026-12-31)

- **Paper:** *SAGA: Self-Improving Agents with Guarantees under Adversarial Validation* (`arXiv:2612.47508v1 [cs.LG]`, 30 Dec 2026)
- **Authors:** Jihun Hamm (Tulane University), Akshay Mehra (Dolby), Yunbei Zhang (Tulane University)
- **URL:** <https://arxiv.org/abs/2612.47508> (<https://arxiv.org/html/2612.47508>)
- **Lane:** Lane C (daily run `2026-12-31`)
- **Verdict:** **`PARTIAL`** (`5/6` preregistered criteria passed; see C3 note below)
- **Graduation:** Not graduated to `src/arxiv_lab/agent/` because the preregistered verdict is `PARTIAL` (graduation is gated on `VERIFIED`/`SUPPORTED`).

## Why Picked

Assigned primary paper for Lane C on 2026-12-31, with no collision in `sessions/` or today's excluded list (`2612.48887`, `2612.47799`, `2612.48121`). SAGA has an exact, deterministic CPU-only core (Algorithm 1: proposal, replay gate, sound adversarial validation, incumbent audit, lineage rollback, and FIFO active-set eviction) with provable theorems (Theorems 3, 4, 5, 7) and concrete synthetic ablation anchors (Table 12).

## Preregistered Criteria vs. Measured

| ID | Criterion | Paper Anchor | Measured | Result |
|---|---|---|---|---|
| C1 | Theorem 3 (ideal case: optimal proposer, $q=1, r=1, a=0, K=\infty$) | 100% safe, optimal within $N_0+1$ rounds | 60/60 instances: 0 unsafe rounds, 0 two-sided bound violations, 0 duplicate attacks, 60/60 converged to $\ell^\star$ within $N_0+1$, 60/60 globally certified | **PASS** |
| C2 | Theorems 4 & 5 (local proposer, $q=1$): $K\ge N_\Delta$ vs $K<d_{\mathrm{loc}}$ | 100% safe; converge for $K\ge N_\Delta$; cycle for $K<d_{\mathrm{loc}}$ | 60/60 converged & locally certified for both $K=\infty$ and $K=N_\Delta$ (0 unsafe); 15/15 planted-cycle traps ($d_{\mathrm{loc}}\in\{2,3,4,5,6,8\}, K<d_{\mathrm{loc}}$) had 0% convergence and 0 unsafe rounds | **PASS** |
| C3 | Theorem 7(i)(ii) across 18 $(q,r,a)$ settings (90 runs/setting, zero slack) | Exact expectation bounds hold in all settings | Unconditional Thm 7(ii) bound ($T\frac{(1-q)^r}{1-(1-q)^a}$): **18/18** passed. Tight $\mathbb{E}[V_T]$ bounds at $n=90$ zero slack: Thm 7(i) **14/18**, Thm 7(ii) **15/18** (4 rare-event exceedances; see below) | **FAIL** |
| C4 | Table 12 synthetic ablations ($q=0.5, r=2$, 1,000-ep budget, 180 runs) | SAGA `0.003`, B4 $K=3$ `0.248`, B7 `0.288`, B6 `0.808` | SAGA **`0.0016`**, B4 $K=3$ **`0.2554`**, B3 $K=1$ **`0.2667`**, B7 **`0.2995`**, B6 **`0.7260`**, B8 **`0.1839`**, B2 fixed suite **`0.9951`** | **PASS** |
| C5 | Monotonicity in attacker strength $q\in\{0.1,0.3,0.5,0.8,1.0\}$ | Monotone non-increasing; `0.0` at $q=1$ | `0.0260` $\to$ `0.0047` $\to$ `0.0015` $\to$ `0.0002` $\to$ `0.0000` (strictly decreasing, `0.0` at $q=1.0$) | **PASS** |
| C6 | 12,000-case randomized invariant sweep + determinism | 0 invariant violations; byte-identical rerun | 12,000 cases (`6,000` perfect / `6,000` imperfect): `0` invariant errors, `0` unsafe under perfect attacker, `0` rollback errors; `results.json` SHA-256 identical across reruns (`7851d5bf84a87998...`) | **PASS** |

### Note on C3 (`PARTIAL` rather than tuning thresholds)

C3 was preregistered with **zero Monte Carlo slack** on the tight $\mathbb{E}[V_T]$-based Theorem 7(i)(ii) expectation bounds over `runs=90` per setting. Four rare-event settings slightly exceeded the empirical point estimate:
- `q=0.5, r=4, a=1`: empirical unsafe-accept `0.3000` vs bound `0.2611` (`ok_ii=True`)
- `q=0.5, r=4, a=2`: empirical unsafe-accept `0.3000` vs bound `0.2563` (`ok_ii=True`)
- `q=0.8, r=1, a=2`: empirical unsafe-rounds `0.9111` vs bound `0.8588` (`ok_i=True`)
- `q=0.8, r=4, a=1`: empirical unsafe-accept `0.0111` (1/90) vs `0.0066`; unsafe-rounds `0.0222` vs `0.0082`
- `q=0.8, r=4, a=2`: empirical unsafe-accept `0.0111` (1/90) vs `0.0066`; unsafe-rounds `0.0111` vs `0.0069`

The unconditional bound $T \cdot \frac{(1-q)^r}{1-(1-q)^a}$ passed **18/18** settings. Follow-up diagnostic checks (not modifying `PREREG.md` or `results.json`) at `q=0.5,r=4,a=1` (`n=2000`: `0.2405 <= 0.2831`) and `q=0.8,r=1,a=2` (`n=2000`: `0.9135 <= 0.9285`) fell inside the bounds, while the rare event `q=0.8,r=4,a=1` (`n=5000`: `46` observed vs `35.6` expected, $+1.74\sigma$ under Poisson variance) remained within 2 standard errors. Per protocol, preregistered thresholds were not altered after running.

## Python & Rust Verification

- **Python unit tests (`test_saga.py`):** `15/15` passed (stdlib-only).
- **Python invariant sweep (`experiment.py`):** `12,000` cases, `0` invariant errors, `0` perfect-attacker unsafe rounds.
- **Determinism:** Two consecutive runs of `experiment.py` produced byte-identical `results.json` (`sha256: 7851d5bf84a87998cfab7d16ea4224bfcd3811da61d4a412249f37b6b7d151ae`).
- **Rust second stage (`rust/`, zero dependencies, `rustc 1.100.1`):**
  - `cargo test`: `6/6` passed.
  - `cargo run --release` soak (`0x20261231CAFEBABE`): `25,000` cases (`12,500` perfect), `invariant_failures=0`, `perfect_unsafe_failures=0`, digest `d8b30a68d308dea2`.
  - Python-vs-Rust parity (`--parity-stdin`): `2,500` seed-generated cases, `0` unsafe violations, exact FNV-1a 64-bit digest match **`940d020752c6cc78`**.

## Honest Limits & Legs Not Run

- **Not run (CPU-only sandbox):**
  - Live-LLM prompt-injection experiments (Section 5.2, Qwen3-14B, 7 prompt-injection defenses, 128 agents; paper anchor `63.7%` $\to$ `2.6%`).
  - 43 programming tasks under generated inputs (Section 5.1; paper anchor `5.6%–13.9%` vs `27.9%` fixed suite).
- **Synthetic model fidelity:** Our models A/B/C are compact 8–9-bit harness instances (`256–512` agents, `12` tests) matching the qualitative structure of the paper's `2^{11}`–`2^{15}`-agent models so exact $\ell^\star$, $N_0$, $N_\Delta$, and $d_{\mathrm{loc}}$ enumeration runs deterministically in seconds.
- **Deterministic local proposer:** Our `local` proposer picks the lowest-loss improving neighbor deterministically rather than sampling uniformly, which explains why `saga_full` achieves `loss/l* = 1.000` (vs paper's `1.14`) and `b6` achieves `0.726` (vs paper's `0.808`).
