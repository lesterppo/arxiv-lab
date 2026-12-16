# 合併 RL 專家：技能相加、漂移複合？（arXiv:2612.24751）

- 文章：https://arxiv.org/abs/2612.24751 — *Merging RL Experts:
  Skills Add, Drifts Compound*
- 日期：2026-12-16（training track，Colab T4，帳號 kyu009009，輪替池
  ppoppo205 → cyc236es → kyu008008 → **kyu009009** → cyc236ha；
  TUNE 5 / AGENT 2）
- 模型：Qwen/Qwen3.5-9B NF4 QLoRA，手寫 LoRA（無 peft）r=16、
  alpha=32，targets q/k/v/o/gate/up/down（128 modules，B 座標共
  16,515,072）。選它因為是最新一代、可行地塞進免費 T4 的 8–9B 級
  模型，且 2026-12-12..15 已多次 GREEN 證明；Qwen3-8B 是上一代，
  只作 BLOCKED 時的一次性 fallback（本次未需要）。

## 為何選這篇（repo fit）

`soup-daily-finetune`（金融）與 `hermes-gi-egtkg-finetune`（醫療）
每天各訓一個 LoRA adapter；若兩者能直接相加合併成一個模型而技能
不掉、且漂移可控，部署可由兩個 adapter 變一個。論文主張：合併
獨立訓練的 RL 專家大致保留技能，但產生超加性漂移（merged KL 為
個別 KL 總和的 1.21–1.97 倍）；漂移集中在少數 base 模型下高度
敏感、且專家間大致共享的參數座標；把這些座標還原回 base 值、
其餘更新保持全強度，可減漂移 60–80%，在等參數位移下勝過均勻
縮放，同時大致保留合併後能力。

## 做了什麼（預先登記，見 `colab_merge_experts.py` docstring）

- 兩位專家由**同一 LoRA A init**（同 seed）獨立訓練，B 零初始化；
  A 凍結、只訓 B——共享 A 之下合併恰好是 B_A + B_B，還原／縮放
  各臂在 B 座標空間有嚴格定義（揭露：與論文全權重合併的差異）。
- 專家 A 訓 nonce 4 類分類任務 A（自有訊號詞彙／templates／
  filler），專家 B 訓不相交的任務 B（不同訊號詞彙／templates／
  filler，同一組標籤 token " A".." D"）。每任務每類 4 個訊號詞，
  文件 = 6 個訊號 cue + 4 個 filler，標籤 = 多數 cue 類別；難度
  混合 easy 6-0（30%）、medium 4-2（40%）、hard 3-2-1（30%）。
  Train pool 1024/任務，held-out 256/任務（templates 與 filler
  不重疊）。Label-logit CE 訓練，batch 16、80 steps/專家、
  lr 2e-4 AdamW。
- 臂：base、expertA、expertB、merged（B_A+B_B）、reverted5
  （merged B 中最敏感 5% 座標歸零還原 base）、uniform5（merged B
  乘 s，使位移 ‖B_scaled−B_merged‖_F 等於 reverted5 的位移，等
  參數位移）、reverted1（前 1%，次要）。敏感度 proxy（揭露，非
  論文的 base 模型敏感度）：共享座標分數 min(|B_A|,|B_B|)，符號
  一致才計，否則 0；門檻為全部 B 座標的全局門檻。
- 指標：held-out 任務 A／B 技能 acc（label-logit argmax，各
  256 筆）；漂移 = 64 條通用英文 prompt（與兩任務無關）上
  mean KL(base ‖ arm)，全 next-token 詞彙、fp32 log_softmax。
- 判準（預先登記）：(i) merged 保留技能（兩任務 acc 距各自專家
  ≤10pp）；(ii) 超加性漂移 KL(merged)/(KL(A)+KL(B)) > 1.10；
  (iii) 還原減漂移 ≥30%、技能跌 ≤5pp（兩任務）、且等位移下
  KL(reverted5) < KL(uniform5)。三者全過為 SUPPORTED；(i)+(ii)
  過而 (iii) 不過為 PARTIAL；專家有學會而漂移比 ≤1.0 或技能
  崩塌為 NEGATIVE；專家沒學會或漂移小到比值無意義為
  INCONCLUSIVE。

## 結果（held-out 各 256 筆；KL 為 64 條通用 prompt 平均）

| arm | acc 任務A | acc 任務B | KL drift（mean） | KL median |
|---|---|---|---|---|
| base | 0.2500 | 0.2539 | 0 | 0 |
| expertA | **0.7812** | 0.3047 | 0.007646 | 0.007634 |
| expertB | 0.2617 | **0.9375** | 0.006140 | 0.004729 |
| merged | 0.7734 | 0.9062 | 0.012439 | 0.009609 |
| reverted5 | 0.7148 | 0.8789 | 0.008499 | 0.006563 |
| uniform5（s=0.4853） | 0.6367 | 0.8047 | **0.003614** | 0.002804 |
| reverted1 | 0.7422 | 0.9023 | 0.011585 | 0.009575 |

- **(i) 技能保留：過。** merged 距 expertA 只跌 0.78pp
  （0.7734 vs 0.7812）、距 expertB 跌 3.13pp（0.9062 vs
  0.9375）——「技能相加」在此設定成立。兩專家跨任務幾乎無
  遷移（expertA 在任務 B 0.3047、expertB 在任務 A 0.2617），
  合併不是靠遷移湊數。
- **(ii) 超加性漂移：不過，而且是次加性。** KL(merged)=0.012439，
  KL(A)+KL(B)=0.013786，比值 **0.9023**，遠低於論文的
  1.21–1.97，也低於 1.0。診斷數字解釋了原因：cosine(B_A,B_B)
  只有 0.063、符號一致率 52.6%——兩位專家的更新近乎正交，
  Fisher 加權的交叉項甚至略負，漂移自然次加性。共享座標確實
  存在但弱：top-5% |B| 集合 Jaccard 0.0477（獨立隨機期望
  0.0256，約 1.9 倍）、top-1% Jaccard 0.0194（期望 0.005，
  約 3.9 倍）。
- **(iii) 座標還原：不過。** reverted5 減漂移 31.7%（≥30%
  勉強過線，遠不及論文 60–80%），但任務 A 技能跌 5.86pp
  （>5pp 上限），且等位移下 KL 0.008499 遠高於 uniform5 的
  0.003614。關鍵在位移量：前 5% 共享座標（825,753 個）的位移
  範數 7.10，相當於 merged B 範數 13.80 的 51%——等位移的
  uniform 因此是把整個 merged B 砍到 s=0.4853，漂移按近平方
  律掉到 29%。換言之在此 proxy 下漂移並不集中於共享座標：
  拿掉 51% 位移範數只換來 32% 漂移下降，其餘座標承載了大部
  分漂移。reverted1 更弱：減漂移僅 6.9%，技能跌 3.1pp／
  0.4pp。
- 但 tradeoff 前沿要講全：uniform5 漂移最低，技能卻最差
  （0.6367／0.8047）；reverted5 在技能保留上明顯勝 uniform5
  （0.7148／0.8789），只是漂移較高。等位移比漂移 uniform 勝，
  等技能比漂移則還原勝——兩者互不支配，論文「還原在等位移下
  勝過均勻縮放」在此操作化下不成立。
- 速度與執行：19.75 s/step（batch 16），pace 投影 81.3 min
  未觸發縮步，兩專家各跑滿 80 steps，driver 牆鐘 5040s，
  peak VRAM 9.49GB，outcome DONE，session 已拆除。執行備註：
  首次啟動在 base eval 發現 KL 儲存 bug（只存第一個 chunk，
  其餘與未初始化記憶體比較，base KL 爆炸至 ~4e6），於
  expertA step 0 即停機修正、以同一帳號重跑；當時尚無任何
  adapter 結果，修正版 base KL=0 驗證通過，bug 與修正已寫入
  driver 註解。

## VERDICT: NEGATIVE

專家確實學會（任務 A 0.7812、任務 B 0.9375，base 約 0.25），
合併技能保留（判準 i 過），但核心主張在此公平檢定下不成立：
漂移比 0.9023 ≤ 1.0，是次加性而非論文的 1.21–1.97 倍超加性；
座標還原減漂移僅 31.7%、技能跌幅超限、且等位移下漂移輸給
均勻縮放（判準 ii、iii 皆不過）。「技能相加」成立，「漂移
複合」與「還原勝縮放」在此設定下不成立。

## 誠實限制

- 專家是 CE 監督微調、非 RL 訓練；論文的超加性可能源於 RL
  專家較大的漂移量與共享的敏感座標結構。本次漂移量很小
  （KL 0.006–0.012 nats），屬小漂移 regime，比值結論不可
  外推到大漂移的 RL 專家。
- A 凍結、只訓 B 的 LoRA 合併，非全權重合併；B 座標空間的
  「敏感座標」與全權重空間未必對應。
- 敏感度是共享座標 proxy（min(|B_A|,|B_B|) 且符號一致），
  不是論文的 base 模型敏感度（Fisher 類）；還原失敗可能部分
  源於 proxy 選錯座標，而非還原想法本身錯誤。
- 合成 nonce 任務、單 seed；兩任務難度不對稱（expertA 0.78
  vs expertB 0.94），效應量不可外推到真實金融／醫療 adapter。
- k=5% 的 B 座標位移範數佔 merged 的 51%，等位移 uniform
  （s=0.4853）是劇烈縮放；論文的等位移比較若在較小 k 或
  全權重空間進行，結論可能不同。
- KL 只量 64 條通用 prompt 的 next-token 分布，非生成層級
  漂移；技能只量 label-logit argmax。
