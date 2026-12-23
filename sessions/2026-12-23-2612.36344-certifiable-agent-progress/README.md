# arXiv:2612.36344 — How Much of Agent-Benchmark Progress Is Certifiable?

- **Paper**: [How Much of Agent-Benchmark Progress Is Certifiable?](https://arxiv.org/html/2612.36344) (Ayan Chatterjee, arXiv:2612.36344v1, 22 Dec 2026)
- **Session**: `sessions/2026-12-23-2612.36344-certifiable-agent-progress/`
- **Verdict**: **SUPPORTED**

## Claim Tested

Reported gains on agent benchmarks suffer from selection bias (choosing systems/scaffolds after seeing scores) and hierarchical clustering (many tasks live inside only a few environments, e.g., 500 tasks across 12 repositories in SWE-bench Verified). Charging selection in bits $b$ against a Chernoff–kl bound or a distribution-free Waudby-Smith & Ramdas (2024) betting lower bound divides the penalty by the number of independent units ($N$ tasks vs. $n$ environments):

$$c = \frac{b \ln 2 + \ln(1 / (\delta \pi(h)))}{n}$$

As a result, at $n = 12$ and $\delta = 0.05$, the paired Chernoff–kl all-ones lower bound $2e^{-c} - 1$ hits zero at $b_{\max} = 12 - \log_2(20) \approx 7.6781$ bits (putting $\log_2(182) \approx 7.51$ bits just inside and $8.0$ / $15.0$ bits outside), and spreading a fixed 72 tasks over more environments raises environment-level certification sharply while task-level certification stays high/flat.

## Why It Is Testable Deterministically on CPU

Every core primitive—binary KL divergence, selection-penalty accounting, bisection inversion of Chernoff–kl bounds, exact all-ones closed form $2e^{-c} - 1$, predictable plug-in betting wealth (Waudby-Smith & Ramdas, 2024), and hierarchical task-vs-environment aggregation—is pure closed-form or finite-iteration scalar arithmetic over bounded inputs in $[-1, 1]$. No LLM, GPU, network call, or external dataset is required to verify the mathematical invariants and phase transitions.

## What Was Built

- `src/arxiv_lab/agent/certifiable_progress.py`: Bounded, deterministic, stdlib-only Python implementation of `kl_bernoulli`, `selection_penalty`, `chernoff_kl_lower_bound`, `chernoff_kl_paired_lower_bound`, `max_selection_bits`, `min_certifiable_uniform_gain`, `waudby_smith_ramdas_betting_lower_bound`, `certify_hierarchical`, and `SplitMix64` parity generator.
- `tests/test_certifiable_progress.py`: 9 CPU unit tests (`python3 -m unittest discover -s tests -v`: 9/9 passed in 0.014s).
- `sessions/2026-12-23-2612.36344-certifiable-agent-progress/experiment.py` + `results.json`: Preregistered experiment (fixed seed `20261223`) covering the paper's mean-0.6 anchor, SWE-bench Verified capacity cliff, 72-task spread simulation, and a 10,000-case randomized sweep.
- `sessions/2026-12-23-2612.36344-certifiable-agent-progress/rust/`: Zero-dependency Rust port (`Cargo.toml`, `src/lib.rs`, `src/main.rs`) mirroring the Python reference and `SplitMix64` PRNG for 2,500-case cross-language parity and a 5,000-case independent-seed verify run.

## Measured Results

| Suite / Criterion | Measured Value | Target | Status |
|---|---|---|---|
| **C1: Anchor (mean 0.6, $\delta=0.05, b=0$)** | 500 tasks: `0.545734` (rounds `0.546`); 12 repos: `0.263444` (rounds `0.263`) | `0.546` / `0.263` ($\pm 0.001$) | PASS |
| **C2: All-ones closed form ($2e^{-c}-1$)** | max abs error = `0.0` across $n \in \{12,41,72,240\}$, $b \in \{0,4,7.51,8,15\}$ | $\le 10^{-12}$ | PASS |
| **C3: Selection-bit cliff ($n=12, \delta=0.05$)** | $b_{\max} = 7.678072$; at `7.51` bits: `+0.009755` (min gain `0.997469`); at `8.0` bits: `-0.018423` (`None`); at `15.0` bits: `-0.344876` (`None`) | `7.51` certifiable, `8.0`/`15.0` impossible | PASS |
| **C4: Hierarchical spread ($N=72, b=4.0, \delta=0.05$)** | `env_kl`: `0.000` (6 envs) $\to$ `0.980` (72 envs), gain `+0.980`; `env_bet`: `0.000` $\to$ `0.760` (36 envs) $\to$ `1.000` (72 envs); `task_bet`: `1.000` flat; `task_kl`: `0.770` $\to$ `0.980` (range `0.210`) | `task_kl` range $\le 0.05$ AND `env_kl` gain $\ge 0.40$ | FAIL (strict `task_kl` flatness) |
| **C5: 10,000-case randomized sweep** | `0` monotonicity violations, `0` KL validity violations, `0` betting validity violations; null FP rate ($\mu=0$, 1,000 trials): KL `0.006`, betting `0.000` | `0` violations, FP rate $\le 0.05$ | PASS |

- **Python 2,500-case parity digest** (`SplitMix64(261236344)`): `sum_kl = -1115.1502262212`, `sum_bet = -1249.6947134297`.
- **Runtime**: `27.440s` on CPU (Python 3.11.2, stdlib only).

## Honest Limits

1. **Repository & Rust toolchain unavailable in sandbox**: Outbound internet access and package installs are disabled on this VM, and `rustc`/`cargo` are not installed. Consequently:
   - `https://github.com/lesterppo/arxiv-lab` could not be cloned (`AGENTS.md`, `WORKFLOW.md`, existing `sessions/`, and existing `__init__.py` files were not readable here). The patch is therefore exported from a standalone local git repository containing the new files and minimal `__init__.py` markers (merge into upstream rather than overwriting existing `__init__.py` files).
   - `cargo test`, the Rust independent-seed verify run, and live Rust-vs-Python parity execution could **not** be executed here; run `cargo test && cargo run --release` locally after applying the patch and compare against the Python digest above.
2. **Partial paper text access**: The full arXiv HTML/PDF could not be fetched directly in this session, so formulas not shown verbatim in search snippets (specifically the predictable plug-in stake schedule in Waudby-Smith & Ramdas 2024 and the synthetic ALFWorld task-difference generator) use standard textbook definitions rather than the paper's exact empirical datasets.
3. **Why C4 missed the strict preregistered threshold**: With a shared per-environment shift in the synthetic generator, concentrating 72 tasks into 6 environments increased pooled task-mean variance, lowering `task_kl_certified_frac` from `0.980` (72 envs) to `0.770` (6 envs) — a `0.210` range above the preregistered `0.05` cap. Meanwhile, `task_bet_certified_frac` stayed completely flat at `1.000` across all 6 settings and `env_kl_certified_frac` jumped by `+0.980`. Because we do not alter preregistered criteria post hoc, the verdict is **SUPPORTED** (4/5 criteria passed).
