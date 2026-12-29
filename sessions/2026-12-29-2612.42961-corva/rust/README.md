# corva_rs — Zero-dependency Rust Second Stage (`arXiv:2612.42961`)

Mirrors `src/arxiv_lab/agent/corva.py` for:
- Geometry / half-scale inverse mapping (`BBox`, `box_l_inf_residual`, `box_iou`)
- All-or-nothing Profile array admission (`validate_array`)
- Deterministic Budget selection with checker reserve & lexicographic ranking (`select_budget`, Eq. 5, Appendix D)
- Exact once-only cost debiting (`c_bud = 0`, Eq. 11) and accept-vs-reuse separation (Eq. 12)
- `SplitMix64` + 64-bit `FNV-1a` parity digest (`parity_digest(20261229, 2000) == "6c0990ad72cce684"`)
- Independent-seed soak (`25,000` cases, seed `9_988_776_655`, `0` violations)

```bash
cargo test
cargo run --release
```
