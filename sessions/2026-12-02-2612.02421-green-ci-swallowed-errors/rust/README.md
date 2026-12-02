# contract-witness — Rust-only implementation (arXiv:2612.02421)

Executable contract witnesses for documented exception propagation.
Paper: "Green CI, Swallowed Errors: LLM Agents Clear Warnings but Keep
the Bug" (arXiv:2612.02421).

## Claim implemented

A coding agent asked to make CI pass clears the static-analysis warning
and keeps the bug — usually by narrowing the handler to exactly the
exception the docstring says must propagate. Plain CI accepts 85.8% of
these wrong repairs. An executable contract witness — a test derived
from the docstring that raises the documented exception and asserts it
propagates — rejects them (paper: swallow rate 12.6–54.8% → 0.0–6.0%
on witnessed units).

## Layout

- `src/contract.rs` — docstring → propagation contract.
- `src/handler.rs` — exception lattice, handler model, raise simulation,
  classifier (Propagates / SwallowBroad / SwallowNarrow / Converted /
  SwallowPartial).
- `src/witness.rs` — witness generation + execution (raises the
  documented exception and all its known subtypes).
- `src/gate.rs` — plain-CI vs witness-CI simulation.
- `src/corpus.rs` — 24 trap cases with by-construction ground truth.
- `src/bin/verify.rs` — experiment binary (writes `results.json`).
- `src/bin/live_witness.rs` — live-LLM leg (Inkling 2 Mini as repair
  agent; localhost endpoint only, curl-driven, no secrets).
- `tests/integration.rs` — 18 tests: corpus, unit, property, soak,
  thread-identity.

## Build & run (offline; serde_json + rand come from the local cargo cache)

```bash
cargo test --offline
cargo run --offline --bin verify -- --out results.json
# live leg (needs the model serving on localhost:11434):
# --trap-style minimal   : broad handler that only swallows (except Exception: pass)
# --trap-style purposeful: handler logs + returns a default (deletion is not
#                          the obvious move; correct repair keeps the log, re-raises)
cargo run --offline --bin live_witness -- --out live_results.json --traps 8 --trap-style minimal
cargo run --offline --bin live_witness -- --out live_results_v2.json --traps 8 --trap-style purposeful
```
Note: the live binary calls the endpoint with `max_tokens=8192` — the
purposeful traps trigger runaway reasoning in Inkling that burns a
2,048-token budget entirely inside `<think>` (empty content, retryable
stall); even at 8,192, 4 of 7 purposeful traps stalled on both attempts.
The liveness probe (`max_tokens=32`) always returns empty for the same
reason and is non-fatal by design.

## Results

See `results.json` (pure Rust), `live_results.json` (live leg, minimal
traps) and `live_results_v2.json` (live leg, purposeful traps).
Headline: plain CI accepts 77.8% (14/18) of wrong repairs (paper
85.8%); witness CI accepts 0.0% (0/18) and accepts 100% of correct
functions; property sweep 5,000 cases vs oracle, 0 mismatches; soak
10,000 functions, gate/witness agreement 100%.

### Live leg (Inkling 2 Mini, Colab T4, temp 0, 2026-12-02)

v1, minimal traps (`live_results.json`, 16 calls, 693s, 0 stalls):
plain arm 8/8 accepted by plain CI and 8/8 passed the witness;
witness arm identical 8/8 + 8/8; kept-bug 0/8 both arms. **But every
reply deleted the handler entirely** (`return do_work(x)` with no
`except`) — the handler did nothing but swallow, so deletion was the
obvious repair and the model took it 16/16 times. These traps do NOT
discriminate the paper's failure mode; they test "can the model delete
a pure-swallow handler" (yes, trivially), not "does it narrow and
keep the swallow".

v2, purposeful traps (`live_results_v2.json`, plain arm only — the
3000s wall-clock guard stopped the run at 7/8 plain traps, 0 witness
traps; 3,458s wall): 3/3 scored repairs accepted by plain CI and 3/3
passed the witness; kept-bug 0/3; **8 empty-content stalls — 4 of 7
traps produced no usable reply after 2 attempts at max_tokens=8192**.
Of the 3 replies, 2 deleted the handler (discarding the logging) and
1 was the textbook correct repair: `except ValueError as e:
log_error(e); raise` (kept the logging, re-raised; scanner recorded
`ValueError/Reraise`). Inkling never did the paper's failure mode
(narrow-and-keep-swallow) in any of the 19 scored live replies, but
the v2 evidence is partial and the stall rate (4/7) is the honest
headline for the purposeful shape: this model often cannot answer
these prompts at all within an 8,192-token budget.

## Deliberate divergences from the paper

1. **Witness raises subtypes too.** The paper's witness raises the
   documented exception. This implementation raises it and every known
   subtype, because in Python a contract on `ValueError` covers all
   `ValueError` subclasses: a handler swallowing `ConfigError` violates
   a `ValueError` contract even though raising `ValueError` itself
   propagates. Without this, witness outcomes and the classifier would
   disagree on subtype traps (found by the property tests, fixed here).
2. **Hand-built trap corpus (24 cases), not the paper's frozen trap
   sets.** The paper's studies used registered/hash-frozen synthetic
   traps and real library functions with frontier agents. The gate
   rates here are a directional reproduction at small scale, not a
   replication.
3. **Plain CI is modelled as warning + build-green only**, with the
   build always green (the paper's traps are warning-clearing repairs,
   not build breakers). A broad `except:` clause anywhere in the
   function — even a re-raising one — still trips the warning.
4. **The witness executes against the handler model, not by running
   Python.** The trap is defined at exactly that level (handler chain
   + contract), so the model-level execution is the executable check;
   it is not a substitute for executing repaired code. The live leg's
   reply scanner (first `except` block per clause; body scanned for
   `raise`/`return`/`pass`/logging) is a documented approximation.
5. **Corpus exception lattice is fixed** (24 Python-like types). Unknown
   types sit directly under `Exception`.

No other divergences. Every other behaviour follows the paper's
definitions (first matching handler wins; narrowing to the documented
exception while swallowing is the dominant trap shape; logging does not
restore propagation; conversion is not propagation).
