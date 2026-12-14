# SROT：Semi-Relaxed Optimal Transport for Targeted Instruction Data Selection

- 論文：[arXiv:2612.18543](https://arxiv.org/abs/2612.18543)
- 日期：2026-12-14（training track，Colab T4）
- 主張：semi-relaxed OT（target marginal 完整覆蓋、source marginal 放寬為
  上界）透過全域競爭產生 selection weights，選出的子集冗餘顯著較低、
  覆蓋較高，下游表現較佳。

## 為何選這篇（AGENT 2 / TUNE 5）

每日 LoRA 微調（`soup-daily-finetune` 財經、`hermes-gi-egtkg-finetune`
醫療）都需要從異質指令池中挑一小批對齊目標域的資料；獨立打分
（top-K 相似度）會挑到近重複樣本正是已知痛點。SROT 的 coupling 機制
可直接移植到該資料選擇步驟。

## 設計（預註冊，寫在 `colab_srot.py` docstring，launch 前固定）

- 任務：指令分類，單一 label token（` A` / ` B`），prompt ≤96 tokens
  （實測 max 54），以 label-token loglikelihood 評估（batched forwards，
  無生成）。
- 資料池（synthetic-but-controlled，已揭露）：2400 筆異質樣本。目標域
  8 個子主題，各有 nonce context 詞彙與 8 個 nonce signal 詞
  （4→A、4→B，映射任意、須從選出的資料學）。注入冗餘：2 個 hub
  子主題各 300 筆近重複（固定 core context、80% 只用 4/8 signals、
  2 種模板）；其餘 6 子主題各 100 筆多樣樣本。Off-target：1200 筆
  8 個無關 nonce 子主題。Selection scoring 用的乾淨 target set
  200 筆（25/子主題）；held-out 評估 480 筆（60/子主題），模板與
  filler/entities 與訓練不重疊，signal 映射相同。
- Selection embeddings：driver 內計算的 TF-IDF（已揭露；受測機制是
  coupling，不是 embedding 來源）。
- Arms（K=256、steps/batch/lr/seed、LoRA init、shuffle seed 全相同，
  只差選出的子集）：
  (a) SROT：semi-relaxed OT coupling，kernel `exp(-(1-cos)/0.05)`，
  alternating Bregman projections；target marginal 精確
  （每點 1/200），source row mass ≤ cap 0.004；以 row mass 取 top-K。
  (b) Top-K 相似度：獨立打分，score = 與 target set 的平均 cosine。
  (c) Random（seed 123）。另測 base model。
- 模型：Qwen/Qwen3.5-9B NF4 QLoRA，manual LoRA（無 peft）r=16、
  alpha=32，targets q/k/v/o/gate/up/down_proj（128 modules，
  29,097,984 trainable/adapter），batch 8、64 steps/arm、lr 2e-4。
  選型理由：現行世代 8–9B 中最新且 T4 可行，2026-12-12/13 已 GREEN；
  昨日 batch16/長 prompt 為 24.3 s/step，今日 batch 8/短 prompt。
  預註冊 pace rule：實測第一 arm 11.11 s/step、投影總時 47.1 分鐘
  （<75），未觸發 shrink，amendments 為空。
- 判準（預註冊）：SUPPORTED = SROT 冗餘 < top-K 且覆蓋 > top-K 且
  held-out acc ≥ top-K + 3pp 且 ≥ random；NEGATIVE = SROT acc
  ≤ top-K − 3pp；INCONCLUSIVE = 介於兩者之間或 ceiling
  （全 arm ≥95% 或 base ≥90%）。

## 結果

| arm | held-out acc | pred A 率 | 冗餘（mean pairwise cos） | 覆蓋（mean max-sim） | 選中 target 數 | loss first5→last5 |
|---|---|---|---|---|---|---|
| base | 0.5333 | 1.000 | – | – | – | – |
| srot | 0.5875 | 0.475 | 0.1273 | 0.6463 | 256/256 | 0.7564 → 0.6828 |
| topk | 0.5979 | 0.7396 | 0.4480 | 0.4167 | 256/256 | 0.9363 → 0.0460 |
| random | 0.5417 | 0.850 | 0.1248 | 0.5426 | 120/256 | 0.7495 → 0.6157 |

Selection 組成：top-K 256 筆全是 2 個 hub 子主題的近重複
（129 + 127）；SROT 涵蓋全部 8 子主題（hub 17/24、其餘 34–39/子主題）
且零 off-target；random 只有 120/256 是 target。OT 收斂：
target marginal max err 3.5e-18、source row max = cap 0.004、
32 筆 source 在 cap、top-K 承載總 mass 0.592。

下游：SROT acc 0.5875 比 top-K 0.5979 低 1.0pp（未達 NEGATIVE 的
−3pp），比 random 高 4.6pp。Top-K 把 hub 重複背下來
（loss →0.046，hub 子主題 acc 0.70/0.70），其餘子主題靠 A 偏置
（pred A 0.74）拿到接近機會水準；SROT 的多樣子集在 64 steps ×
batch 8、lr 2e-4 下 loss 幾乎沒降（0.756→0.683），64 個任意
signal 映射學不起來，各子主題 acc 0.50–0.67 均勻但低。

## VERDICT: INCONCLUSIVE

Selection 層面的主張強力成立（冗餘 0.127 vs 0.448、覆蓋 0.646 vs
0.417、組成全覆蓋 vs 全 hub 重複），但預註冊的下游判準未過：
SROT acc 未達 top-K + 3pp。失敗模式是下游檢定力不足——固定預算下
多樣子集比可背誦的近重複子集更難學——不是 SROT 選得更差的證據
（亦未達 NEGATIVE）。要判別下游主張需更長訓練/更高 lr 或
signal 映射較易學的任務，屬後續重跑設計，非本次預註冊範圍。

## 誠實限制

- Synthetic nonce 池：映射任意、無語意遷移；真實指令資料的
  embedding 結構與可學性不同。
- TF-IDF embeddings，非論文可能的模型 embeddings；受測的是
  coupling 機制本身。
- 單一 seed、單一任務、單一 K/cap/eps；下游預算（64 steps）對
  多樣子集明顯不足（見上），acc 差異 1pp 在 480 筆上約為噪聲量級。
- Held-out label A 佔 53.3%（60/子主題的 signal 循環），base 全預測
  A 得 0.5333；A 偏置 arm 因此有小幅先天優勢，已在表中揭露
  pred A 率。

## 執行紀錄

- Colab T4，帳號 cyc236es（輪替：2026-12-13 ppoppo205 → 今日
  cyc236es），隔離 registry；driver wall 2922s，peak VRAM 12.98GB，
  outcome DONE，結果檔已下載，session 已拆除並驗證無殘留。
- 本機 runtime 重啟一度中斷監控程序；遠端 driver 未受影響，
  以 `--watch-only --pid 2038` 重新接上監控至 DONE（未重跑、
  未再 rotate）。無 fallback、無 reclaim。
- 檔案：`colab_srot.py`（含預註冊與 `--local-check` selection
  驗證）、`srot_metrics.csv`、`srot_results.json`、`train-run.json`。
