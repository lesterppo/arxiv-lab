# Rust 第二階段 — ClosurePlan（arXiv:2612.24421）

`src/arxiv_lab/agent/closureplan.py` 的移植：三個求解器
（greedy_relevance / greedy_closure / exact_closure branch-and-bound）
+ metrics。求解器語意（排序、最便宜提供者閉包、branch-and-bound 的
分支順序/分數背包上界/greedy incumbent/平手規則）與 Python 版逐項
對齊，parity 案例的選入集合完全一致。唯一刻意分歧：Rust 端合成目錄
的 RNG（xorshift64*，Python 為 Mersenne Twister）——只影響 Rust soak
抽到哪些目錄，不影響任一給定目錄上的求解行為。

Live extensive test（`cargo run --release --bin verify --
parity_cases.txt`，另加 `cargo test --release` 7 個單元/性質測試）：

- 單元斷言鏡像 Python CPU 測試（閉包破壞/安全提供者偏好/傳遞鏈/
  不可滿足事實）：通過
- 300 任務掃描（Rust RNG 目錄）：exact completion 0.4385、
  missing 0、高風險 3.810；greedy_relevance 0.1364 / missing 2787；
  greedy_closure 0.4234 / 高風險 6.293——SUPPORTED 判準通過
- brute-force oracle：300 個小目錄 exact 目標值與窮舉一致
- soak：28 工具、預算 800、200 任務，exact completion 0.4240 vs
  relevance 0.1085、greedy_closure 0.4019，高風險 3.925 vs 6.800，
  missing 0（34 工具版本在部分種子 branch-and-bound 節點爆炸，
  >110s 未完成，實測後縮至 28 工具並記錄於此）
- 執行緒一致性：8 執行緒 × 40 目錄，選入集合完全相同
- property 掃描：500 目錄 exact 目標值 ≥ greedy_closure 且恆閉包、
  不超預算
- Python-vs-Rust parity：250 案例 × 3 求解器（`parity_cases.txt`，
  由 `../gen_parity.py` 生成），選入集合完全一致、metrics 誤差
  < 1e-6，0 mismatches

結果在 `results.json`（verify 執行時寫入）。純 std、離線可建；
不提交 `target/` 或 binary。
