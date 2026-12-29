# Preregistration — arXiv:2612.42768 ("Coverage, Not Ranking")

- **Lane:** Lane C — Gemini Task (`cyc236ha`)
- **Date:** 2026-12-29
- **Paper:** [arXiv:2612.42768](https://arxiv.org/abs/2612.42768) — *Coverage, Not Ranking: Re-examining KV-Staleness Signals for Block-Diffusion Language Models* (Dev Patel, Krrish Bhagat, Meet Purohit, Shis Maheta, 26 Dec 2026)
- **Track:** Deterministic CPU simulation (no live LLM / GPU inference)
- **Seed:** Fixed `seed = 20261229` (Python `random` / pure stdlib; Rust independent soak seed `0x5A17_2612_4276_8001`)

## Paper Anchor Numbers
From Table 1 (200 prompts, 25,600 tokens, LLaDA-8B-Instruct):
- Dwell time $E$ vs block-finalisation drift: Spearman $\rho = +0.610$
- `entropy`: raw $\rho = +0.515 \to$ residual (after projecting out $E, E^2$) $+0.098$ (-81%)
- `confidence`: raw $\rho = -0.506 \to$ residual $-0.100$
- `margin`: raw $\rho = -0.500 \to$ residual $-0.097$
- `d_i` (distance to nearest unresolved token): raw $\rho = -0.213 \to$ residual $-0.203$ (-4.7%)

From Table 5 (policy simulation at budget $f = 0.5$, 100 prompts):
- `rotate` (time-varying): agreement `0.644`, $\Delta$ vs random `+0.031 [-0.036, +0.099]`, $p=0.37$
- `oracle_dynamic` (time-varying): agreement `0.627`, $\Delta$ vs random `+0.014 [-0.055, +0.081]`, $p=0.70$
- `random` (time-varying): agreement `0.613`
- `d_i_rotate` (time-varying): agreement `0.595`, $\Delta$ vs random `-0.018 [-0.077, +0.038]`, $p=0.55$
- `entropy` (static): agreement `0.454`, $\Delta$ vs random `-0.160 [-0.229, -0.095]`, $p<0.0001$
- `d_i` (static): agreement `0.444`, $\Delta$ vs random `-0.169 [-0.239, -0.104]`, $p<0.0001$
- `oracle_static` (static): agreement `0.437`, $\Delta$ vs random `-0.176 [-0.242, -0.115]`, $p<0.0001$

From Table 6 (refresh-coverage replay):
- `rotate`: mean gap `1.84`, worst gap `2.2`, Gini `0.433`, agreement `0.644`
- `d_i_rotate`: mean gap `1.87`, worst gap `5.6`, Gini `0.428`, agreement `0.595`
- `random`: mean gap `4.40`, worst gap `12.4`, Gini `0.436`, agreement `0.613`
- `entropy`: mean gap `17.55`, worst gap `67.0`, Gini `0.564`, agreement `0.454`
- `d_i`: mean gap `17.55`, worst gap `67.0`, Gini `0.571`, agreement `0.444`
- `oracle_static`: mean gap `17.55`, worst gap `67.0`, Gini `0.560`, agreement `0.437`
- Across policies: Spearman $\rho(\text{worst gap}, \text{agreement}) = -0.88$.

## Preregistered Criteria (6 criteria)

1. **C1 — Dwell-time confounding & residualization collapse:**
   In a canonical 200-prompt synthetic dataset (25,600 tokens), Spearman $\rho(E, D) \ge 0.55$. After OLS residualization projecting out $[1, E, E^2]$, `entropy` loses $\ge 65\%$ of its $|\rho|$ while `d_i` loses $\le 15\%$ of its $|\rho|$.
2. **C2 — Static scoring loses to uniform random at budget 0.5:**
   Across 200 prompts at refresh budget fraction $f = 0.5$, every static-scoring policy (`entropy`, `d_i`, `oracle_static`) scores strictly below uniform `random` by $\Delta \le -0.05$ (including the true-drift `oracle_static`).
3. **C3 — Time-varying policies tie or beat uniform random:**
   At $f = 0.5$, every time-varying policy (`rotate`, `oracle_dynamic`, `d_i_rotate`) achieves mean score $\ge \text{random} - 0.03$, and pure `rotate` beats every static policy by $\ge +0.05$.
4. **C4 — Starvation gap horizon scaling & staleness-term penalty:**
   Under horizon scaling $T \in \{16, 32, 64, 128, 256\}$, static scoring worst starvation gap equals $T$ exactly (grows linearly without bound), pure `rotate` worst gap stays bounded at $\le \lceil 1/f \rceil + 1$, and adding a staleness term (`d_i_rotate`) strictly worsens worst starvation gap relative to pure `rotate` (at least $1.5\times$ worse at $f = 0.5$).
5. **C5 — Static-policy starvation invariance & starvation-agreement correlation:**
   For all three static policies (`entropy`, `d_i`, `oracle_static`), mean gap, worst gap, and refresh-gap Gini coefficient are identical within $10^{-9}$ (signal identity is irrelevant to coverage under static ranking). Across the 6 canonical policies (`rotate`, `d_i_rotate`, `random`, `entropy`, `d_i`, `oracle_static`), Spearman $\rho(\text{worst gap}, \text{agreement}) \le -0.75$.
6. **C6 — 10,000-case randomized invariant sweep:**
   Across 10,000 randomized `(N, T, k, seed)` cache configurations (plus deep grids over budget $f$, dwell skew, signal noise, and adversarial drift distributions), zero violations occur of:
   - Exact budget conservation: every step refreshes exactly $k$ entries.
   - Static starvation: when $0 < k < N$, static worst gap equals horizon $T$.
   - Rotation bound: pure `rotate` worst gap $\le \lceil N/k \rceil$ (for $k \ge 1$).
   - Coverage Gini ordering: pure `rotate` Gini $\le$ static Gini.

## Verdict Rule
- `SUPPORTED` (capped because no live LLaDA-8B-Instruct GPU run is performed in this CPU session) if 6/6 pass.
- `PARTIAL` if 4–5/6 pass.
- `NEGATIVE` if $\le 3/6$ pass.
- Any discrepancy between paper anchors and simulation is recorded faithfully without tuning thresholds.
