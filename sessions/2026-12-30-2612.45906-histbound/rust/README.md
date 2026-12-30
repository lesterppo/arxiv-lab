# Rust port — HistBound (arXiv:2612.45906)

Zero-dependency port of the mechanism core (seeded case generator,
four monitor families, fixed-key vs owner-scoped bindings, full-history
oracle, FNV-1a parity digest). The contract checker and transactional
gate are Python-only; no deliberate divergences in the ported logic.

Run in the Antigravity VM (Lane B): `cargo test --release` 4/4 pass;
binary soak 25,000 cases / 166,675 decisions, HistBound 0 false allows
/ 0 false denials vs oracle, session-keyed 33,799 false allows,
principal-keyed 31,223 false denials. Parity digest over 2,500 shared
seeded cases: 17690918141088328301, identical to Python (0 mismatches
implied by digest equality over family + three bindings' decisions).
Output in results.json. No target/ committed.
