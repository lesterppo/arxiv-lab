# ClosurePlan：可執行且最小權限的工具行動空間編譯（arXiv:2612.24421）

文章：https://arxiv.org/abs/2612.24421 — "ClosurePlan: Executable and
Least-Privilege Action-Space Compilation for Multi-Step Tool Planning
via AND-OR Precondition Closure"。
AGENT 5 / TUNE 2，agent track，2026-12-16。

## 為何選這篇

規劃前只按相關性挑工具會破壞兩個不變量：傳遞性前置條件被漏掉、計畫
根本無法執行；破壞性操作在有更安全替代者時仍被暴露。ClosurePlan 把
這件事形式化為 token 預算下的行動空間編譯——選出同時滿足「可執行」
（AND-OR 前置條件閉包：每個被選工具的每個前置事實至少有一個被選的
提供者，提供者本身的前置條件亦然）與「最小權限」（風險感知）的工具
集合，論文報告 AppWorld 完成率 0.0% → 8.9–29.8%、高風險暴露比配對的
貪婪閉包少 7.4–8.2% 且完成率不劣、prompt-injection 暴露
63.2% → 29.2%。這是可直接重用於本機 agent harness 工具選擇的機制，
arxiv-lab 機制庫是它的自然歸宿；核心主張（閉包不變量、完成率與風險
暴露的 Pareto 關係）可在 CPU 上以確定性合成目錄完整檢驗。

## 建了什麼

- `src/arxiv_lab/agent/closureplan.py` — 畢業模組（純 stdlib）：
  `Tool`（token 成本、risk ∈ [0,1]、utility、provides 事實、
  prereqs 事實 AND、每事實 OR 提供者）；三個求解器
  `greedy_relevance`（utility/cost 填預算，忽略前置條件與風險）、
  `greedy_closure`（相關性排序 + 最便宜提供者傳遞閉包，風險盲）、
  `exact_closure`（branch-and-bound 精確最佳化
  utility − 1.5·risk，約束為預算 + AND-OR 閉包；分數背包上界、
  貪婪閉包 incumbent、閉包可行性剪枝）；`metrics`（可執行 utility、
  completion = 可執行 utility / 目錄總 utility、missing_prereqs
  直接缺失對數、高風險（risk ≥ 0.7）數量/占比、token 成本）。
  CPU 測試 `tests/test_agent_closureplan_cpu.py`（含小目錄
  brute-force oracle 對照）。
- `experiment.py` — 預先登記的 300 任務掃描（判準寫在 docstring，
  執行前固定）：每任務 24 個工具（8 個需要 1–3 個事實的目標工具、
  6 個事實各有安全/高風險提供者且 35% 帶鏈式前置條件、4 個高風險
  誘餌工具），token 預算 700，三求解器跑同一批種子目錄。
- `gen_parity.py` + `rust/` — Rust 第二階段：移植 + verify binary +
  單元/性質測試 + Python parity 掃描（見 `rust/README.md`）。

## 結果（300 任務平均）

| 求解器 | completion | missing_prereqs 總數 | 高風險數量 | 高風險占比 | token 成本 | 選入數 |
|---|---|---|---|---|---|---|
| greedy_relevance | 0.1406 | 2766（300/300 任務皆有） | 2.937 | 0.381 | 677.3 | 7.57 |
| greedy_closure | 0.4133 | 0 | 6.367 | 0.703 | 674.2 | 9.02 |
| exact_closure | **0.4322** | **0** | **3.830** | **0.479** | 687.0 | 7.84 |

- exact 對 greedy_relevance：completion **+29.16pp**，且缺失前置
  條件由每任務平均 9.22 個降為 0——相關性排序系統性餓死低直接
  utility 的提供者，選入的目標工具大多不可執行，與論文的失敗模式
  一致。
- exact 對 greedy_closure：completion **+1.89pp**（非劣、實為更優），
  高風險暴露 **−39.8%**（相對）——最便宜提供者在生成器中系統性是
  高風險者，貪婪閉包因此暴露最多破壞性操作；精確求解改選安全提供者
  並捨棄部分誘餌工具，同時把預算用得更滿（687.0/700）。
- Rust 腿：verify 全過（自有 RNG 的 300 任務掃描同方向：exact
  completion 0.4385 vs relevance 0.1364、greedy_closure 0.4234；
  高風險 3.810 vs 6.293）；28 工具 soak 200 任務同判準通過；
  brute-force oracle 300 小目錄、8 執行緒一致性、property 掃描
  500 目錄全過；Python-vs-Rust parity 250 案例 × 3 求解器，
  **0 mismatches**（選入集合完全一致）；`cargo test` 7/7。

## VERDICT: SUPPORTED

預先登記的 SUPPORTED 門檻全數達成：exact 在 300 任務中
missing_prereqs = 0、completion ≥ greedy_relevance + 15pp（實測
+29.16pp）、高風險暴露 ≤ greedy_closure（實測 −39.8%）且
completion 非劣於 greedy_closure − 2pp（實測 +1.89pp）。

## 誠實限制

僅合成目錄：無 AppWorld 重播、無 LLM planner、無 prompt-injection
實測，故最高 SUPPORTED、非 VERIFIED。生成器內建論文的失敗模式假設
（提供者直接 utility 低、安全提供者較貴而高風險提供者較便宜、存在
高風險誘餌），因此高風險降幅（−39.8%）遠大於論文的 7.4–8.2%，
量級不可直接比較；可比的是方向與 Pareto 關係。utility 與 risk 被
假設為已知真值，實務上相關性分數與風險標籤本身有噪聲。exact 為
指數級 branch-and-bound：24 工具約 70ms/任務（Python），34 工具
soak 在部分種子節點數爆炸（>110s 未完成，實測後降為 28 工具），
與論文以 MIP/LP 證書處理規模的動機一致——本實作未做 lazily-cut
MIP 或 LP-certified packing。completion 分母為目錄總 utility，
非任務成功率。
