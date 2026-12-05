# Fine-Tuning Large Models on Smaller GPUs: Does Layer-Streamed QLoRA Match Standard QLoRA?

- **Article:** [arXiv:2612.03585](https://arxiv.org/abs/2612.03585) —
  "Fine-Tuning Large Models on Smaller GPUs: Does Streaming the Model One
  Layer at a Time (Layer-Streamed QLoRA) Match Standard QLoRA?"
- **Date:** 2026-12-05 · **Track:** training · **Verdict: BLOCKED**
- **Fetch source:** arXiv API (422 papers in 3-day window, newest
  2026-12-03T18:59:57Z — Saturday, no new batch; this pick is the
  2026-12-03 run's TUNE-5 near-miss, "candidate for a dedicated day").

## Why picked (AGENT 1, TUNE 5)

The most T4-relevant paper in the window: keep only a subset of layers
resident on GPU, stream the rest CPU↔GPU during forward/backward.
Paper (12 configs, Phi-3/Qwen3/Qwen3.5 0.6B–32B, Dolly-15k): benchmark
gaps ≤0.0099 GSM8K / 0.0026 MMLU with no consistent direction, final
eval-loss relative differences <0.003, peak GPU memory lower in **every**
configuration, training 1.05–4.99× longer. Repo fit:
`soup-daily-finetune` / `hermes-gi-egtkg-finetune` daily 8B NF4-QLoRA
on free T4 — streaming is exactly the headroom lever for larger models.

## What was built

Two-arm driver (identical LoRA init seed, data order, optimizer, steps;
standard = all layers GPU-resident, streamed = embed + first 8 decoder
layers resident, rest CPU-resident via accelerate offload hooks):
`colab_layer_streamed_qlora.py` (attempt 1) and
`colab_layer_streamed_qlora_fb.py` (fallback). Synthetic instruction SFT
generated in-driver, batch 4, 40 steps/arm, NF4 QLoRA r=16/a=32,
pre/post held-out eval loss + greedy exact-match + peak VRAM + logits.
Pre-registered SUPPORTED criteria: streamed peak VRAM < standard,
eval-loss rel diff ≤0.01, exact gap ≤0.10, both arms learn.

## Results — both attempts blocked on the streamed arm

**Attempt 1 — Qwen3.5-9B** (session `stream-1205`, account kyu009009,
`train-1205-out/`): standard arm DONE — pre eval_loss 0.6991, post
5.8e-07, exact 0.15, **peak VRAM 8.311 GB**, train 188.4 s/40 steps
(loss saturated by step ~10 on the easy arithmetic data). Streamed arm
**failed at load**: bitsandbytes 4-bit refuses CPU dispatch —
`ValueError: Some modules are dispatched on the CPU or the disk... set
llm_int8_enable_fp32_cpu_offload=True`. Driver verdict BLOCKED.

**Fallback attempt — Qwen3-8B** (automatic fallback rule: different
model + fix; session `stream-1205b`, same account/day,
`train-1205b-out/`; harder two-step data, LR 1e-4,
`llm_int8_enable_fp32_cpu_offload=True` on the streamed arm):
standard arm DONE — pre eval_loss 0.8990, post 0.00243, exact 0.05,
**peak VRAM 6.783 GB**, train 250.8 s/40 steps (6.27 s/step).
Streamed arm **loaded** with 8/36 layers resident: **VRAM alloc after
load 3.08 GB vs 5.67 GB standard (−46%)** — the paper's memory claim
directionally visible at load. But it never finished pre-training
eval: the fp32 CPU-offload path keeps offloaded layers in fp32 and
re-reads them from disk every forward. Measured live on the VM:
`read_bytes` 405 GB → 432 GB in ~107 s (~250 MB/s, D-state thrash),
i.e. ~24 GB disk read per forward, ~96 s per generation token;
the sequential 20-prompt generation eval alone projected to ~13 h.
Terminated after ~27 min in pre-eval with partial results downloaded;
session torn down. Per the fallback rule, no further automatic
attempts today.

## Verdict: BLOCKED

No fair streamed-vs-standard training comparison was possible with the
accelerate fp32-offload operationalization: attempt 1 was refused by
bitsandbytes, the fallback's offload path is disk-bound by two orders
of magnitude beyond the paper's 1.05–4.99× time range. What *was*
measured: both standard arms train cleanly on T4 (Qwen3.5-9B peak
8.311 GB; Qwen3-8B peak 6.783 GB), and streamed residency cuts
load-time VRAM alloc by 46% (3.08 vs 5.67 GB, Qwen3-8B). Eval-loss
equivalence, exact-match gap, and time ratio remain unmeasured —
not refuted, untested. Exact-match stayed low in both standard arms
(0.15 / 0.05) despite near-zero eval loss; generation-format mismatch
in the synthetic eval, noted as an eval-design limit.

## Resume state

Faithful streaming must move **NF4-quantized** layers (~110 MB/layer),
not fp32 offload copies: load all-GPU, move layers ≥K to CPU as
`Params4bit`, register forward-pre hooks that move each layer to GPU
for its compute and evict after (backward hooks likewise), LoRA params
follow their layer. Drop sequential generation eval (batched eval-loss
+ logits only), sweep resident K ∈ {4, 8, 16}. Drivers staged in this
session; rotation next account after kyu009009 is cyc236ha.
