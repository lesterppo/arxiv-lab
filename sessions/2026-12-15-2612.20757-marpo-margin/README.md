# MARPO：決策邊界 margin 塑形獎勵（arXiv:2612.20757）

- 文章：https://arxiv.org/abs/2612.20757 — *Beyond Uniform Rewards:
  Shaping Margins at Decision Boundaries for Group Relative Policy
  Optimization*（MARPO）
- 日期：2026-12-15（training track，Colab T4，帳號 kyu008008，輪替池
  ppoppo205 → cyc236es → **kyu008008** → kyu009009 → cyc236ha）
- 模型：Qwen/Qwen3.5-9B NF4 QLoRA，手寫 LoRA（無 peft）r=16、alpha=32，
  targets q/k/v/o/gate/up/down（128 modules，29.1M trainable/adapter）

## 為何選這篇（repo fit）

RLVR 分類、有限標籤空間正是 `soup-daily-finetune` /
`hermes-gi-egtkg-finetune` 每日 LoRA 微調的形狀（分類式標籤、短
prompt）；若 binary reward 在此設定下真的缺乏鑑別力、margin-aware
reward + 邊界課程能救，機制可直接搬進每日微調 harness 的 RL 階段。

## 做了什麼（預先登記，見 `colab_marpo.py` docstring）

- 任務：4 類分類，單一標籤 token（" A"/" B"/" C"/" D"），label-logit
  評估（無生成），max prompt 60 tokens。
- 資料（合成但受控，揭露）：每類 4 個 nonce 訊號詞（共 16），
  signal→label 映射任意、必須學；文件含 6 個訊號 cue + 4 個 filler，
  標籤 = 多數 cue 類別。難度混合：easy 6-0（30%）、medium 4-2
  （40%）、hard 3-2-1 plurality（30%）——混合 cue 例按構造就在決策
  邊界附近。Train pool 1024（256/類），held-out 384（96/類），
  templates 與 filler 詞彙不重疊。
- 兩臂（同 LoRA init/seed/steps/batch/lr，只差 reward + 抽樣）：
  每 prompt 從 4 個標籤 logits 的 softmax 抽 G=8 個標籤，group 正規化
  advantage（std floor 0.1），REINFORCE loss = −mean(adv·logp(抽中
  標籤))，batch 8 prompts、96 steps/臂、lr 2e-4 AdamW。無 entropy
  bonus、無 KL（揭露的 GRPO 簡化）。
  - (a) binary-GRPO：uniform 抽 prompt；reward = 1（抽中 gold）/ 0。
  - (b) MARPO：margin-aware 課程（每步以 no-grad forward 評分 64 個
    候選 prompt，取 margin m = logp_gold − logp_top-incorrect 最小的
    8 個，附標籤多樣性 guard ≤3/標籤）+ margin-aware reward：
    r(gold) = 0.5 + 0.5·tanh(m/2)；
    r(y≠gold) = −(0.5 + 0.5·tanh((logp_y − logp_gold)/2))。
    設計關鍵：group-std 正規化下，任何二值 reward 都與 binary reward
    數學等價，所以 margin reward 必須在「錯誤標籤之間」分級（懲罰
    擊敗 gold 的競爭者最重、遠低於 gold 的標籤最輕）才有效——上述
    公式正是如此。
- 判準（預先登記）：SUPPORTED = MARPO acc ≥ binary + 3pp；
  NEGATIVE = ≤ binary − 3pp；INCONCLUSIVE = 之間，或天花板/地板
  （兩臂皆 ≥95%，或兩臂皆 ≤ base + 5pp）。

## 結果（held-out 384 筆）

| arm | acc | easy | medium | hard | mean margin | loss first5→last5 | p_gold first5→last5 |
|---|---|---|---|---|---|---|---|
| base | 0.2500 | 0.2500 | 0.2500 | 0.2500 | −1.1288 | — | — |
| binary-GRPO | 0.2500 | 0.2500 | 0.2500 | 0.2500 | −7.1317 | −0.0011 → 0.0000 | 0.2503 → 0.1750 |
| MARPO | **0.9583** | 1.0000 | 0.9808 | 0.8839 | **+3.7424** | 0.2835 → −0.2726 | 0.1649 → 0.6115 |

- binary 臂**熵崩塌**：entropy 由 1.2467（step 0）降至 0.0028
  （step 39）、末段 0.0004；預測分布全押 D（pred_dist
  [0, 0, 0, 1]），acc 停在隨機水準 0.25，mean margin 惡化至 −7.13。
  一旦分布塌陷，group 內抽樣全同標籤、advantage 全為零，梯度消失
  （grad_norm 0.0），無法自救——正是論文所述 binary reward 鑑別力
  不足的失效模式。
- MARPO 臂 entropy 末段 0.7305（未塌陷），課程選入 batch 的平均
  margin 由 −1.45 升至 +0.5719（邊界樣本被逐步攻克），held-out acc
  0.9583，hard 子集 0.8839。
- 速度：binary 11.24 s/step（牆鐘 1055s/臂）；MARPO 約 40.7 s/step
  （3903s/臂）——候選評分 forward 比預登記的 1.5× 估計貴得多
  （實際約 3.6×），pace 投影 56.1 min 低估，driver 總牆鐘 5735s。
  這是揭露的計算不對稱：MARPO 每步多做一次 64-prompt no-grad
  forward（無梯度流經）。
- 執行備註：監控程序在約 85 分鐘被 SIGTERM（outcome null、未下載），
  以 `--watch-only` 兩次回收 session `train-1215-0423` 的增量結果檔。
  Driver 在兩臂與全部評估完成、數字已增量落盤後，於最後 verdict
  彙總因 `evals[None]` 被 JSON 記為 `"null"` 鍵而 KeyError，未印
  TRAIN_DONE；verdict 依預登記判準由落盤數字事後計算，driver 已修正
  該 bug（見 `colab_marpo.py` 註解），未重跑。

## VERDICT: SUPPORTED

MARPO held-out acc 0.9583 ≥ binary 0.2500 + 3pp（差距 +70.8pp）；
非天花板（binary 遠低於 95%）、非地板（MARPO 遠高於 base + 5pp）。
論文核心主張在此有界操作化下方向性成立且效應巨大：binary reward
在此有限標籤空間設定下熵崩塌、完全學不起來；margin-aware reward +
邊界課程學到 95.8%。

## 誠實限制

- 合成 nonce 任務、單 seed；signal→label 映射任意，效應量不可外推
  到真實分類基準。
- Label-token REINFORCE 操作化，非完整生成式 GRPO（無 KL、無
  entropy bonus、無 importance ratio/clipping）。binary 臂的崩塌可能
  部分源於無 entropy bonus + lr 2e-4 的設定；論文的 GRPO baseline
  在其設定下未必全塌——本檢定證明的是「在此 harness 下 binary
  失效、MARPO 救回」，不是「binary GRPO 普遍失效」。
- MARPO 臂計算量約 3.6× binary 臂（候選評分 forward）；同牆鐘比較
  下 binary 可跑更多 steps，但其梯度在 step ~39 後已歸零，多跑無益
  ——此點支持結論，但計算不對稱仍須揭露。
- Reward 公式為忠於論文 gist 的自製分級形式（tanh 壓縮、錯誤標籤
  間分級），非論文原式逐字復刻；課程與 reward 兩成分未做消融，
  無法歸因各自貢獻。
- Verdict 由落盤數字事後計算（driver 尾段 bug，見上）；數字本身
  來自增量寫入的 `marpo_metrics.csv` / `marpo_results.json`，未經
  重跑驗證。
