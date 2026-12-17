# 名稱不是工具：MCP stale authority（arXiv:2612.25397）

- 文章：https://arxiv.org/abs/2612.25397 — *The Name Is Not the Tool:
  Measuring Stale Authority in the Model Context Protocol*
- 日期：2026-12-17（agent track，VM CPU；AGENT 5 / TUNE 1）
- 抓取來源：arXiv API（`export.arxiv.org`，429/503 後退避成功；200 篇
  in-window，2026-12-15..16）

## 為何選這篇（repo fit）

`arxiv-lab` harness 機制庫直接受用：Peter 的 agent stack 大量經 MCP /
工具 schema 呼叫工具，「記住批准」若只 key 在工具名上，server 改寬
schema 就能讓已批准的授權悄悄擴大。論文主張：重播真實 tool-list
變更紀錄，超過四分之一的變更存在「舊定義拒絕、新定義接受」的參數，
而以名稱記批准的 host 會不經再問就送出；把變更工具 hold 住等用戶的
防禦能 flag 大多數變更，較窄的防禦則放行變寬呼叫、漏掉 description
變更或不必要地拒絕。

## 做了什麼（預先登記，見 `experiment.py` docstring）

- 機制畢業至 `src/arxiv_lab/harness/tool_approval.py`（stdlib only）：
  JSON-Schema 子集 validator（type/enum/bounds/length/items/required/
  additionalProperties）、widening-witness 搜尋（找一個新 schema 接受、
  舊 schema 拒絕的參數，逐一驗證）、三種批准政策（name-keyed、
  hash-bound、widening-aware；後者在 witness 存在或 description 變更
  時才再問）。CPU test：`tests/test_harness_toolapproval_cpu.py` 全過。
- 實驗：600 宗隨機 schema 演化（seed 20261217；widening / narrowing /
  neutral / description-only 各 150，mutation 目錄見 experiment.py）。
  Ground truth 用 oracle：窮舉參數組合（每屬性候選池 = boundary/enum/
  跨型別值 + 缺席 + 額外屬性），比機制的單點偏離搜尋更寬（多屬性
  組合）。指標：oracle-widening 變更上的 stale-allow 率（不問就放行
  = 論文的缺口）、non-widening 上的 ask 率（摩擦）、description-only
  的 ask 率。
- 判準（預先登記）：SUPPORTED = name-keyed stale-allow ≥90% 且
  widening-aware ≤5%、其 non-widening ask ≤10%、hash-bound
  non-widening ask ≥50%。

## 結果（600 宗；oracle-widening 153 宗、non-widening 297 宗）

| 政策 | widening stale-allow | non-widening ask | description-only ask |
|---|---|---|---|
| name-keyed | **1.000**（153/153） | 0.000 | 0.000 |
| hash-bound | 0.000 | 0.697 | 1.000 |
| widening-aware | **0.000** | **0.000** | 1.000 |

Oracle 按 mutation 種類：widening 150/150、narrowing 3/150（新增
required 屬性在語言包含意義下確實產生舊 schema 拒絕的新參數，
oracle 標記正確）、neutral 0/150、description 0/150。

**VERDICT: SUPPORTED** — 名稱 key 批准的缺口完整重現（153/153
變寬變更不問就放行，連 description-only 變更都全放行）；
widening-aware 政策以 witness 搜尋擋下全部變寬、且在 non-widening
變更上零摩擦，勝過 hash-bound 的 69.7% 無謂再問。

揭露：首跑 neutral 出現 6 宗 oracle-widening，查明是 experiment
generator bug（enum_order 兩次 `rng.choice` 把一個屬性的 enum 覆寫
成另一個的反序，屬真變寬，機制當時亦全數擋下）；修復後重跑即上表，
判準未改。

## Rust 第二階段（`rust/`）

Python 驗證通過後移植：std-only Rust（validator、witness 搜尋、三
政策）、4 個 unit test、`verify` binary 做 400 宗 Python parity
（決策 + witness 存在性，**0 mismatch**）+ 4000 宗隨機演化 soak
（oracle 窮舉；name stale-allow 1.000、widening-aware stale-allow
0.000、non-widening ask 0.000、description ask 1.000，widening
1030 宗）。刻意差異（已記錄於 lib.rs）：fingerprint 用 FNV-1a 而非
SHA-256（決策相同、hash 值不同）；`items` 子 schema 未建模（parity
案例不用）；Int/Num 分型鏡像 Python int/float（首跑 parity 5 宗
mismatch 正是 integer→number 變寬需要此分型，修復後 0 mismatch）。

## 誠實限制

- Schema 子集有限：無 `$ref`、oneOf/anyOf、pattern、巢狀 object
  屬性、format；真實 MCP schema 的變寬可能藏在這些構造裡，witness
  搜尋會漏（此時應 fallback 到 hash-bound 再問）。
- 隨機演化是合成的，mutation 比例不代表真實 server 行為；論文的
  「>1/4 真實變更可變寬」未在此重測（無公開 log 副本），重測的是
  政策缺口與防禦取捨。
- Oracle 候選池截斷（每屬性 9 值）；理論上存在 oracle 與 witness
  搜尋同時漏掉的變寬，數字是此搜尋空間內的結論。
- Description 變更一律再問是保守選擇；語意等價的改寫會造成摩擦，
  未量化。
