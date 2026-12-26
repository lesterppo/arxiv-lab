# MO-GEPA Rust Verification Stage (arXiv:2612.41428)

Zero-dependency Rust 2021 port of the MO-GEPA core mechanisms (`dominates`,
`accepts_minibatch`, `pareto_front`, `compute_minmax_bounds`, `rms_distance`,
`near_duplicate_fraction`, `DiversityArchive`, `hypervolume_2d_min`, and
`fnv1a_64`).

## Reproduce

```bash
cargo test
cargo run --release
```

## Results

- `cargo test`: **6/6 passed** (`tests/mo_gepa_tests.rs`).
- Independent-seed soak (`seed = 0x9E3779B97F4A7C15`): **25,000 cases**
  - `dom_violations`: `0`
  - `coverage_violations`: `0`
  - `dist_violations`: `0`
  - `dominated_rejections`: `128604/128604`
- Python-vs-Rust parity (2,000 seed-generated cases, LCG seed `0x517CC1B727220A95`):
  - FNV-1a 64-bit digest: `daed0ffc32f1b999` (exact match with Python `experiment.py`)
