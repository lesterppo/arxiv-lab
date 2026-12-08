# TRSD：trust-region 約束改善 self-distillation fine-tuning 的持續學習 — arXiv 2612.08430

論文：https://arxiv.org/abs/2612.08430（Trust-region Constraint Improves
Continual Learning of Self-distillation Fine-tuning）

為何選（AGENT 2 / TUNE 5）：SDFT 以 demonstration-conditioned 的同一模型作
on-policy teacher 以減緩新域適應時的遺忘；論文指 teacher–student divergence
呈 heavy tail，高 divergence 樣本不成比例地造成遺忘，TRSD 以 sample-wise
trust-region 約束 teacher 分佈（f-divergence 家族）改善之。與
`soup-daily-finetune` / `hermes-gi-egtkg-finetune` 的每日 LoRA 持續適應
harness 直接相關：若成立，trust-region 蒸餾目標可直接移植到每日
fine-tune 以減少災難性遺忘。

## 實作（依 abstract 自行實作，未取用外部 code）

- Teacher = 同一 base model，prompt 含規則 + 6 個 demos；student prompt
  無規則/demos。Teacher 分佈預先計算一次（凍結 demo-conditioned base，
  top-128，coverage ≈ 1.000000）；student 側約束每步用當前 student 分佈。
  此為相對論文 per-step teacher forward 的已記錄簡化。
- 三臂 matched steps/data/order/LoRA init（每 seed 配對）：`sft`（one-hot
  gold）、`sdft`（soft CE 至 teacher 分佈）、`trsd`
  （q = argmin KL(q‖p_teacher) s.t. KL(q‖p_student) ≤ δ，解為幾何插值
  q_α ∝ p_teacher^(1−α)·p_student^α，α 逐樣本二分求解；reverse-KL 成員）。
  δ 預註冊為 0.5 × 初始 KL(teacher‖student) 中位數 = 3.276 nats。
- 任務（新域）：三個兩位數 triple 分類，A = 嚴格遞增，否則 B；train 512 /
  held-out 192，label 平衡。遺忘探針：40 題一般知識 MCQ（正確字母輪換
  平衡，letter argmax）+ 固定一般文本 NLL，訓練前/後量測。
- 模型：Qwen3-8B NF4 QLoRA（r=16, alpha=32, bf16, lr 2e-4 cosine,
  batch 32, 40 steps/臂, 2 seeds, answer-position-only loss）。
  未用 Qwen3.5-9B：昨日探針其 NF4 forward 3.325s（hybrid linear-attn
  fallback）且 ZO underfit；本設計 6 個 arm-seed + teacher 預計算在
  9B 上超出單 session 預算，Qwen3-8B 為已證明 fallback（step ~8.0s,
  peak VRAM 13.0–13.9GB, T4）。
- 預註冊判準：premise teacher ≥0.85 且 base ≤0.65；SUPPORTED = TRSD
  遺忘 < SDFT 且 task acc 在 SDFT 2pp 內；NEGATIVE = 同等 acc 下 TRSD
  遺忘 ≥ SDFT；INCONCLUSIVE = 無臂學會或 premise 失敗。

## 結果（Colab T4，session trsd-1208s1，account kyu009009，DONE，3550s）

Premise：teacher held-out acc **0.995**，base student **0.500**；
teacher gold prob 0.989 vs student 0.0058。KL(teacher‖student)：
mean 5.761 / median 6.551 / p90 7.154 / p99 7.411 / max 7.719；
top-decile 佔總 KL 僅 **12.8%** — 本設定 divergence 高但不 heavy-tailed
（分佈集中於高值），與論文 premise 的形狀不同。Base MCQ 1.000，
base text NLL 2.529。

| 臂 | seed | task acc | MCQ drop (pp) | ΔNLL | final loss | mean α / capped |
|---|---|---|---|---|---|---|
| sft | 0 | 1.000 | 2.5 | +0.051 | 0.0006 | — |
| sdft | 0 | 1.000 | 2.5 | +0.039 | 0.0347 | — |
| trsd | 0 | 1.000 | 2.5 | +0.060 | 0.0413 | 0.050 / 9.3% |
| sft | 1 | 1.000 | 2.5 | +0.087 | 0.0001 | — |
| sdft | 1 | 1.000 | 2.5 | +0.041 | 0.0439 | — |
| trsd | 1 | 1.000 | 2.5 | +0.079 | 0.0599 | 0.048 / 9.0% |
| **mean sft** | | **1.000** | **2.5** | **+0.069** | | |
| **mean sdft** | | **1.000** | **2.5** | **+0.040** | | |
| **mean trsd** | | **1.000** | **2.5** | **+0.069** | | |

SDFT 的 ΔNLL 兩 seed 均低於 SFT（+0.040 vs +0.069），方向與 SDFT
減遺忘主張一致。TRSD 在同等（天花板）task acc 下遺忘不低於 SDFT：
MCQ drop 相同，ΔNLL 兩 seed 均較高（+0.069 vs +0.040），與 SFT 持平。

**VERDICT: NEGATIVE**（依預註冊判準，於本半徑/本設計下）

## 誠實限制

- Trust region 幾乎未 binding：δ=3.276 nats 過寬，僅 ~9% 樣本被 cap，
  mean α≈0.05 — TRSD 目標幾乎等於 SDFT，測到的差異更像噪聲/二階效應。
  公平重測需更緊半徑（如 δ≈0.5–1.0 nats 或初始 KL 中位數的 ~10%）。
- 任務天花板：三臂 task acc 全 1.000、MCQ drop 全 2.5pp（base MCQ
  1.000 亦飽和），判別力只剩 ΔNLL 一個探針，seed 變異（SFT +0.051/
  +0.087）與臂間差異同量級。
- Divergence 非 heavy-tailed（top-decile 12.8%），論文的 down-weighting
  介入在此分佈形狀下本就預期效應小；單 token 分類、512 樣本、40 steps
  與論文的 tool use / QA / 醫學推理多 token 生成設定距離大。
- Teacher 分佈凍結預計算（非 per-step on-policy teacher），top-128 截斷
  （coverage ≈1.0，影響可忽略）。
- 嘗試紀錄：attempt 1 mod-3 規則 teacher acc 0.500（單 token 算術無
  CoT 過難，premise 失敗）；rule probe middle_largest 0.562、
  increasing 1.000 後選 increasing。期間多次 provision 失敗
  （kyu009009/cyc236ha/ppoppo205/cyc236es auth-expired/capacity 交替），
  最終 run 落 kyu009009（原 rotation 目標）DONE；中途 driver bug
  （sanity assert、batch wrap、alpha broadcast）各修一次後重跑，
  seed0 sft/sdft 數字在重跑中逐位重現。

檔案：`colab_trsd.py`（driver）、`trsd_metrics.csv`、`results.json`、
`train-*.log`（launch 紀錄）。
