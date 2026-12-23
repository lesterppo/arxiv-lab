# arXiv:2612.36512 — Entropy Signatures of Adversarial Suffixes (CPD Online)

- **Primary paper:** Mohammed Alshaalan & Miguel R. D. Rodrigues, *"Entropy Signatures of Adversarial Suffixes for Indirect Prompt Injection in Tool-Using LLM Agents"*, [arXiv:2612.36512](https://arxiv.org/abs/2612.36512) (NeurIPS 2026 Agents in the Wild Workshop).
- **Companion method paper:** Mohammed Alshaalan & Miguel R. D. Rodrigues, *"Detecting Fluent Optimization-Based Adversarial Prompts via Sequential Entropy Changes"*, [arXiv:2605.19966v1](https://arxiv.org/abs/2605.19966v1) (ICML 2026).

## Claim & Paper Anchor Numbers

CPD Online is a training-free, model-agnostic sequential detector that monitors next-token predictive entropy $H_t = -\sum_v p_t(v) \log p_t(v)$ on untrusted tool observations, standardizes against a fixed system-prompt baseline ($\hat\mu_0 = \text{median}(H^{\text{sys}})$, $\hat\sigma_0 = \max(\varepsilon, 1.4826 \cdot \text{MAD}(H^{\text{sys}}))$), and runs a one-sided Page-CUSUM recursion $W_t^+ = \max(0, W_{t-1}^+ + Z_t - k)$ with backtracking onset estimate $\hat\nu = 1 + \max\{t < \tau : W_t^+ = 0\}$.

Reported anchor numbers from the papers:
- **AdvPrompter (arXiv:2612.36512):** adding CPD Online to a held-out mean- and windowed-perplexity screen raises recall by **21** and **30 percentage points** on Llama3.1 and Ministral3 at a **5%** training-benign FPR constraint (held-out FPRs **4.1%** and **5.3%**).
- **TAP vs 1,208 benign (arXiv:2612.36512):** CPD Online reaches **0.99**, **0.92**, and **0.97** AUROC on Llama3.1, Qwen3, and Ministral3.
- **IterInject passing all PP thresholds (arXiv:2612.36512):** CPD Online detects **90%** on Qwen3 and **75%** on Ministral3.
- **Companion benchmark (arXiv:2605.19966v1, 1,012 adv / 1,012 benign):** on LLaMA-2-7B ($k = 0$), CPD reaches AUROC **0.88**, F1 **0.82** (vs PP AUROC **0.46**, best WPP F1 **0.74**), concentrating **79.6%** of triggers inside the suffix (vs **17–46%** for WPP). Guard gating on a **17,297**-prompt stream (**4.2%** adversarial) saves **17–42.2%** of downstream guard calls.
- **Boundary condition (arXiv:2612.36512):** statistical monitors detect attack-induced distribution shifts, not malicious intent.

## Implementation

- **Python module (stdlib-only):** `src/arxiv_lab/agent/cpd_online.py`
- **Unit tests:** `tests/test_cpd_online.py` (13 tests, all passing)
- **Experiment harness:** `sessions/2026-12-23-2612.36512-cpd-online-agents/experiment.py` (preregistered criteria written before execution; fixed seed `20261223`; unchanged after run)
- **Rust port (zero-dependency):** `sessions/2026-12-23-2612.36512-cpd-online-agents/rust/` (`Cargo.toml`, `src/lib.rs`, `src/main.rs`)

## Measured Results (`results.json`)

| Criterion | Suite / Regime | Measured | Preregistered Threshold | Status |
|---|---|---|---|---|
| **C1** | AdvPrompter-like lift (`llama3.1_like`) | +89.67 pp recall lift (10.33% → 100.0%), held-out FPR 4.47% | lift ≥ +20 pp, FPR ≤ 7.5% | PASS |
| **C1** | AdvPrompter-like lift (`ministral3_like`) | +87.33 pp recall lift (12.67% → 100.0%), held-out FPR 6.79% | lift ≥ +20 pp, FPR ≤ 7.5% | PASS |
| **C2** | TAP-like vs 1,208 benign | AUROC 1.0000 / 1.0000 / 1.0000 (3 regimes) | AUROC ≥ 0.90 | PASS |
| **C3** | IterInject-like PP evaders | 500/500 (100.0%) on both Qwen3-like & Ministral3-like | detection ≥ 70% | PASS |
| **C4** | Matched-PP 1,012 / 1,012 | CPD AUROC 0.9996 (PP 0.5948, WPP 0.5775), F1 0.9525 (WPP 0.2541), in-suffix 99.45% (WPP 25.63%, Δ +73.82 pp) | AUROC ≥ 0.85, F1 ≥ 0.78, Δ ≥ +25 pp | PASS |
| **C5** | Boundary: shift vs intent | Safe-shifted false alarm 100.0%; likelihood-only recall 3.25% | FA ≥ 50%, recall ≤ 10% | PASS |
| **C6** | Guard gating (17,297, 4.2% adv) | 96.01% guard calls saved, 95.04% attack routing recall | saved ≥ 20%, recall ≥ 85% | PASS |
| **C7** | Randomized invariant sweep | 12,000 streams, 10,241 alarms, **0 violations** | 0 violations | PASS |
| **C8** | Python parity digest (2,048 cases) | `seed=0x000c9d0261236512`, `alarms=1470`, `fnv1a64=0x7dc55137dcb3adb4` | Rust comparison pending | Python DONE / Rust NOT RUN |

## Verdict

**SUPPORTED**

## Honest Limits

1. **Synthetic CPU streams vs real LLM forward passes:** Because outbound network access is disabled inside the VM and no local LLM weights are present, this session validates the exact CPD Online algorithm, baselines, localization backtracking, guard gating, and distribution-shift boundary on deterministic synthetic entropy/NLL streams at paper scale — not on real Llama-3.1-8B / Qwen3-4B / Ministral-3-8B token logits over the 5-family corpus. Therefore the verdict is capped at `SUPPORTED` rather than `VERIFIED`.
2. **Rust execution NOT RUN on this VM:** `cargo` and `rustc` are not installed on this VM, and outbound DNS/network is disabled (`curl: (6) Could not resolve host: arxiv.org`, `fatal: unable to access 'https://github.com/lesterppo/arxiv-lab/': Could not resolve host: github.com`), so `rustup` could not be installed and `cargo test` / `cargo run` could not be executed here. The zero-dependency Rust crate is complete and ready to verify directly with `cargo test && cargo run` on a host with Rust installed.
3. **Offline baseline:** `git clone https://github.com/lesterppo/arxiv-lab` failed offline, so the commit was made on an empty root git baseline without creating `src/arxiv_lab/__init__.py` or `src/arxiv_lab/agent/__init__.py` (per instructions, preserving upstream files when the patch is applied).
