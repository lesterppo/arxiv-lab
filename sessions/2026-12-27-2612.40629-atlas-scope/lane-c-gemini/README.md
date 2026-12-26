# Lane C — Gemini task (hermes-gem-cli, pro + extended thinking)

- Route: Peter's `hermes-gem-cli` WebAPI CLI, paper abstract uploaded,
  spec in `prompt.txt`. Gemini returned one self-contained stdlib file,
  `atlas_gemini.py` (HMAC-signed delegations -> argument-level receipts,
  derivation = monotone scope intersection, fail-closed mediation).
- Executed locally by Muse (Gemini did not grade itself): 600 seeded
  cases, baseline UTCS 1.0 -> guarded 0.0, benign pass 1.0 -> 1.0.
- Independent adversarial probe (`probe_gemini.py`, Muse-written):
  17/17 pass — merge/summarize/update widening, expiry extension,
  cross-purpose merge, unsigned/tampered memory, replay-after-expiry,
  regex suffix and substitution all blocked; benign allowed.
- Verdict: SUPPORTED (mechanism). Synthetic policy oracle, not the
  paper's ten LLM model-dataset panels or live AgentPoison/MINJA/
  FragFuse attacks; paper UTCS 0.84% is an LLM-agent number.
