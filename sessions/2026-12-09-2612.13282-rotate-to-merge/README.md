# R2M：旋轉奇異向量解決模型合併的子空間衝突 — arXiv 2612.13282

論文：https://arxiv.org/abs/2612.13282（Rotate to Merge: Uncovering and
Resolving Subspace Conflicts in Model Merging）

## 為何選（TUNE 5 / AGENT 2）

任務專屬模型合併正是 `soup-daily-finetune` 每日 LoRA 產出的下游問題：
多個領域 LoRA 若要合併成單一模型，跨任務干擾是主要失敗模式。論文主張
（摘要）：聚合的 task-vector 對齊掩蓋了個別奇異分量之間的局部衝突
（正/負交互作用互相抵消）；R2M 在奇異值加權對齊目標下聯合學習左右
奇異向量的正交旋轉（輸入/輸出兩側成對方向一致，於正交流形上優化），
再加能量感知聚合（降低高幅度更新的影響），在兩個 benchmark 達 SOTA。

## 做了什麼（Colab T4，session r2m-1209d，account cyc236ha，DONE，5102s）

模型 `Qwen/Qwen3.5-9B` NF4 QLoRA（r=16/α=32、7 個 linear、bf16、
transformers==5.20.2/peft==0.22.0；選它因為是現行世代 9B 級、此 workflow
已驗證可跑，fallback 為 Qwen3-8B，本次未用到）。兩個 cue 條件合成任務
（同分布三位數三元組、標籤平衡、512 train / 192 held-out、answer-token
loss、batch 16 × 80 steps、lr 2e-4、2 seeds、LoRA init 配對）：

- ALPHA：x<y<z（遞增）答 A，否則 B
- BETA：x>z 答 A，否則 B

每模組以 LoRA 因子 QR 做精確 thin SVD（rank-16 空間，128 個模組）；
旋轉 RaL/RaR/RbL/RbR 以 expm(反對稱矩陣) 參數化，Adam 300 steps 聯合
優化全部模組：loss = −對齊 + λ·保持，其中對齊 =
Σ_ij sa_i·sb_j·(Ua'ᵀUb')_ij·(Va'ᵀVb')_ij / (‖Δa‖‖Δb‖)（即摘要的奇異值
加權成對方向一致，兩側皆含），保持 = ½(‖Δa'−Δa‖²/‖Δa‖² + ‖Δb'−Δb‖²/‖Δb‖²)。
λ=1.0 為主臂（另有 0.5/2.0 敏感度臂）；摘要未提保持項——沒有它，對齊項
可把 delta 旋轉到任意遠離原任務函數的位置。旋轉精確保持每個 delta 的
行/列子空間與奇異值，只改變分量配對。能量感知聚合：逐模組
ca=(1/Ea)/(1/Ea+1/Eb)，E=‖Δ‖_F²。合併 delta 以 rank-32 LoRA 精確注入。
臂：base、A only、B only、naive_mean (0.5/0.5)、naive_sum (1/1)、
energy_only、r2m_rot、r2m_full、r2m_full λ0.5/λ2。

嘗試紀錄：attempt 1 死於 transformers<5.0 不識 qwen3_5（其 synthetic
檢查在 λ=0.5 下 distortion 0.67，據此主臂改 λ=1.0 並加敏感度臂——皆在
看到真實 delta 數據之前）；attempt 2 訓練前中止（共享三元組使 ALPHA
標籤 85/15，改逐任務平衡取樣）；attempt 3 batch 32 首步 OOM，改
batch 16×80 steps + logits_to_keep=1 + gradient checkpointing。

## 結果（2 seeds 平均，held-out）

| 臂 | ALPHA acc | BETA acc | avg acc | avg margin |
|---|---|---|---|---|
| base | 0.500 | 0.500 | 0.500 | −0.015 |
| alpha_only | 1.000 | 0.328 | — | — |
| beta_only | 0.216 | 1.000（s1 0.995） | — | — |
| naive_mean | 0.549 | 0.604 | 0.577 | 0.079 |
| naive_sum | 0.628 | 0.721 | 0.674 | 0.229 |
| energy_only | 0.557 | 0.638 | 0.598 | 0.085 |
| r2m_rot | 0.513 | 0.617 | 0.565 | 0.097 |
| r2m_full (λ=1) | 0.508 | 0.617 | 0.563 | 0.096 |
| r2m_full λ=0.5 | 0.505 | 0.628 | 0.566 | 0.093 |
| r2m_full λ=2 | 0.539 | 0.609 | 0.574 | 0.089 |

機制檢查（synthetic 構造對）：聚合 cosine +0.425，但加權奇異分量交互
作用有 25.7% 為負——「聚合對齊掩蓋局部衝突」在此構造下成立；同一
R2M 優化器把對齊 0.425→0.761（λ=1，distortion 0.47，正交誤差 6e-7）。

真實 LoRA delta：聚合對齊本就近乎零（seed0 0.031、seed1 0.017），
加權負交互作用占比 37.9% / 45.8%；旋轉後對齊升至 0.318 / 0.292
（128/128 模組皆改善，distortion ≈0.34，正交誤差 <7e-6）。

## VERDICT：INCONCLUSIVE

前提強成立（單任務 acc 1.000/0.997，naive_mean 合併 avg 0.577，
干擾 −42pp；對齊目標如論文所述可被旋轉大幅改善），但功能收益無法
判別：r2m_full avg acc 0.563，比 naive_mean 低 1.4pp（未達預註冊
SUPPORTED 的 +2pp、也超出「1pp 內」的 margin 條款），同時 avg margin
0.096 比 naive_mean 0.079 高 21%（未達預註冊 NEGATIVE 的 −2pp 且
margin 不更高）。seed 間 naive_mean 本身差 7.5pp，效應量小於噪聲；
且所有合併臂都貼近機會水準（0.54–0.67，naive_sum 最佳 0.674），
旋轉沒有把合併從災難性干擾中救回來。

誠實限制：(1) 本測試的衝突遠比論文設定極端——同輸入格式、僅靠 cue
區分、訓練到 loss≈0 且 margin 12–19 的飽和 LoRA；論文是真實任務的
full fine-tune 合併，保留率本就高得多，本結果不否定該 regime。
(2) 保持項與 λ、能量係數公式皆為依摘要的自有實作，非論文原式。
(3) 僅 2 seeds、單一模型、rank-16 LoRA delta（非 full FT 更新）。
後續若重測：降低訓練強度（早停/小 lr）使 naive 合併落在 0.75–0.9
區間、任務改用不同輸入分布，再比較旋轉收益。

檔案：`colab_r2m.py`（driver，含預註冊判準）、`r2m_metrics.csv`、
`r2m_results.json`、`train-run.json`（outcome DONE，account cyc236ha）。
