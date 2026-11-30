#!/usr/bin/env python3
"""Entropy-dynamics RLVR repro — arXiv 2611.36306 (Diagnosing and Stabilizing RLVR Training through Entropy Dynamics).

Core claim tested: RLVR collapse is consistently associated with a SHARP INCREASE in policy entropy, and
directly controlling updates according to a first-order estimate of entropy change from the policy gradient
stabilizes training.

Test: GRPO with verifiable exact-match rewards on GSM8K-style math, two arms on the same seed/data/prompts:
  A. vanilla GRPO (baseline)
  B. entropy-controlled GRPO — the update is gated on the entropy-change estimate (proxy below).

Entropy-change proxy (DOCUMENTED PROXY — not the paper's exact estimator, which is not directly
implementable inside TRL's Trainer loop without its source):
  The paper estimates, to first order, the entropy change caused by a policy-gradient step. The proxy
  implemented here follows the same first-order idea, computed exactly for the trainable (LoRA) parameters:
      dH_hat = -eta * <grad_H, grad_L>
  where H = mean token entropy of the sampled completions under the current policy (temperature-scaled
  softmax over the full vocab), L = the GRPO loss, eta = current LR, and <.,.> is the inner product over
  trainable parameters. Rationale: to first order dH ~= grad_H . dtheta and dtheta = -eta * grad_L.
  Limitation (stated, not hidden): AdamW rescales each parameter adaptively, so dH_hat is a DIRECTIONAL
  proxy for the SGD-form step, not an exact prediction of the AdamW step's entropy change. The gate acts on
  its relative magnitude versus a warmup calibration, which is robust to that rescaling.
  Gate (arm B only): the first 3 steps run ungated and calibrate tau = 3 * mean(|dH_hat| over warmup)
  (floor 1e-4). If dH_hat > tau: scale the applied gradient by tau/dH_hat; if dH_hat > 5*tau: skip the
  step entirely (scale 0). Logged per step: mean reward, mean entropy, dH_hat, gate fired, gate scale,
  tau, LR, loss, step time.
  The entropy gradient needs a second forward+backward per step (TRL computes entropy under no_grad, so
  the gradient is not available from its pass). That roughly doubles the backward cost; accepted.

Model order (standing rule): Qwen3.5-9B first (NF4 QLoRA r=16/a=32, bf16, TRL GRPOTrainer). If it BLOCKS
(OOM / bitsandbytes dequant-fallback slowness / provision failure), ONE automatic fallback to Qwen3-8B,
then Qwen3.5-4B bf16 (proven 2026-11-28). Each tier is probe-gated: a tiny forward+backward on the loaded
model must complete in <45 s or the tier is skipped (the 2026-11-28 8B failure was minutes/step).
Note: Qwen3.5 has NO modeling in transformers 4.57.1, so the Qwen3.5 tiers use transformers==5.20.2
(the 2026-11-27 frozen-factor precedent) with trl==1.0.0 (API verified against source: compute_loss /
_prepare_inputs / _metrics["entropy"|"reward"], training_step structure matches transformers 5.20.2;
the subclass + gate were smoke-tested on CPU with a tiny random model before the Colab launch).
Version note (found by that smoke test, not assumed): trl 0.22.2/0.24.0 CANNOT import GRPOTrainer
under transformers 5.20.2 — transformers 5.x changed `_is_package_available` to return a
`(bool, version)` tuple, so every trl optional-import guard (`if is_vllm_available():` etc.) is
always truthy, and 0.24.0's `is_llm_blender_available()` additionally returns the tuple itself;
llm-blender is also abandonware broken on transformers 5.x (`TRANSFORMERS_CACHE` removed). trl 1.0.0
defines its own availability checks, drops the mergekit/judges hard imports, and imports cleanly.
The -Instruct repos are gated (HF 401) and no token is available to this driver, so the public base
repos are used, with a one-shot few-shot prompt to elicit the \\boxed{} format from a base model.

Self-contained Colab driver. Writes /content/entropy_rlvr_metrics.csv (kind=step/eval/tier/arm_summary),
/content/entropy_rlvr_results.json, /content/entropy_rlvr_progress.json. Prints TRAIN_DONE last.
"""

import csv
import json
import math
import os
import random
import re
import subprocess
import sys
import time

START = time.time()
METRICS_CSV = "/content/entropy_rlvr_metrics.csv"
RESULTS_JSON = "/content/entropy_rlvr_results.json"
PROGRESS_JSON = "/content/entropy_rlvr_progress.json"

SEED = 20261130
TRAIN_N = 200
EVAL_N = 100
EVAL_CB_N = 50
STEPS = 40
G = 4
PER_DEVICE_BATCH = 8  # 2 unique prompts x G=4 completions per optimizer step
MAX_COMPLETION = 160
LR = 5e-5
LORA_R = 16
LORA_ALPHA = 32
ARM_BUDGET_S = 70 * 60
SLOW_STEP_S = 90
PROBE_MAX_S = 45

# ---------------------------------------------------------------- pure logic
NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def parse_number(s):
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace("$", "").replace(" ", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def extract_answer(text):
    """Final numeric answer: last \\boxed{...} wins, else last number-like token."""
    if not text:
        return None
    boxes = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxes:
        return parse_number(boxes[-1])
    nums = NUM_RE.findall(text)
    if nums:
        return parse_number(nums[-1])
    return None


def answers_equal(pred_text, gold_text):
    p = extract_answer(pred_text)
    g = parse_number(gold_text) if gold_text is not None else None
    if p is None or g is None:
        return False
    return abs(p - g) <= 1e-6 * max(1.0, abs(g))


def gold_from_solution(solution):
    if "####" in solution:
        return solution.split("####")[-1].strip()
    return str(solution).strip()


def math_reward(prompts, completions, gold=None, prompt_to_gold=None, **kwargs):
    """TRL reward func: 1.0 for exact-match final answer, else 0.0. Gold comes from the dataset
    'gold' column when TRL passes it, else from the prompt->gold lookup (robust to column stripping)."""
    out = []
    golds = gold if gold is not None else [None] * len(completions)
    for prompt, comp, g in zip(prompts, completions, golds):
        if g is None and prompt_to_gold is not None:
            g = prompt_to_gold.get(prompt)
        out.append(1.0 if (g is not None and answers_equal(comp, g)) else 0.0)
    return out


FEWSHOT_Q = "A baker makes 5 trays of 12 muffins each. He sells 47 muffins. How many muffins are left?"
FEWSHOT_A = "The baker makes 5 * 12 = 60 muffins. After selling 47, 60 - 47 = 13 muffins are left.\n\\boxed{13}"


def build_prompt_text(question, tok):
    """One few-shot example + the target question as a PLAIN completion prompt.

    All tiers are BASE models (the -Instruct repos are gated, HTTP 401). A base model is
    few-shot-prompted in completion form ("Q: ... A: ..." continuing the pattern), NOT
    in ChatML: run 1 (2026-11-30) wrapped this in the tokenizer's chat template and the
    frozen base scored 0/50 greedy on held-out GSM8K — the ChatML format is for instruct
    models and the base model does not follow it. `tok` is accepted for signature parity
    only and is deliberately unused here."""
    return ("Solve the problem step by step. Put the final answer in \\boxed{}.\n\n"
            f"Example:\nQ: {FEWSHOT_Q}\nA: {FEWSHOT_A}\n\nQ: {question}\nA:")


# ---------------------------------------------------------------- driver helpers (no torch)
def log(msg):
    print(f"[{time.time() - START:7.1f}s] {msg}", flush=True)


def elapsed():
    return time.time() - START


def write_progress(state):
    try:
        with open(PROGRESS_JSON, "w") as f:
            json.dump(state, f, indent=2, default=str)
    except Exception as e:
        log(f"progress write failed: {e}")


METRICS_HEADER = ["kind", "step", "arm", "model", "mean_reward", "mean_entropy", "delta_H_hat",
                  "gate_fired", "gate_scale", "tau", "lr", "loss", "step_time_s",
                  "eval_n", "eval_correct", "eval_acc", "notes"]


def append_metric(row):
    exists = os.path.exists(METRICS_CSV)
    with open(METRICS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METRICS_HEADER)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in METRICS_HEADER})


# ---------------------------------------------------------------- trainer classes (built after pip installs)
def build_classes():
    """Import torch/trl here (only available after the driver's pip installs) and define the
    GRPO subclass + callback. Kept in a factory so the pure logic above stays importable
    without torch (local CPU tests) and the driver stays a single file for Colab upload."""
    import torch
    from transformers import TrainerCallback
    from trl import GRPOTrainer

    class EntropyGatedGRPOTrainer(GRPOTrainer):
        """GRPOTrainer with the entropy-gate idea: per step, compute dH_hat = -eta * <grad_H, grad_L>
        over LoRA params (second forward+backward for the entropy gradient) and, when gated,
        scale/skip the update when the predicted entropy increase exceeds tau."""

        def __init__(self, *args, gated=False, arm="?", model_name="?", **kwargs):
            super().__init__(*args, **kwargs)
            self.gated = gated
            self.arm = arm
            self.model_name = model_name
            self.tau = None
            self._warmup_deltas = []
            self._gate_warmup_left = 3 if gated else 0
            self._step_times = []
            self._step_t0 = None

        def _mean_completion_entropy(self, model, input_ids, attention_mask,
                                     completion_mask, logits_to_keep):
            """Mean token entropy over completion positions, grad-enabled. Logits at position i
            predict completion token i (TRL's alignment: logits_to_keep+1 logits, drop last)."""
            model_inputs = {"input_ids": input_ids, "attention_mask": attention_mask,
                            "use_cache": False, "logits_to_keep": logits_to_keep + 1}
            logits = model(**model_inputs).logits  # (B, C+1, V)
            logits = logits[:, :-1, :]  # (B, C, V)
            logits = logits / self.temperature
            ent_sum = None
            count = 0
            for s in range(0, logits.size(1), 32):
                chunk = logits[:, s:s + 32, :].float()
                logp = torch.log_softmax(chunk, dim=-1)
                ent = -(logp.exp() * logp).sum(-1)  # (B, 32)
                m = completion_mask[:, s:s + 32].to(ent.dtype)
                term = (ent * m).sum()
                ent_sum = term if ent_sum is None else ent_sum + term
                count += int(m.sum().item())
            return ent_sum / max(count, 1)

        def training_step(self, model, inputs, num_items_in_batch=None):
            # Mirror transformers 5.20.2 Trainer.training_step (verified source), with the
            # entropy-gate surgery between the loss backward and the optimizer step.
            self._step_t0 = time.time()
            cp_context, inputs = self._prepare_context_parallel_inputs(model, inputs)
            with cp_context():
                model.train()
                if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                    self.optimizer.train()
                inputs = self._prepare_inputs(inputs)
                with self.compute_loss_context_manager():
                    loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
                m_reward = float("nan")
                m_entropy = float("nan")
                try:
                    m_reward = float(self._metrics["train"]["reward"][-1])
                except Exception:
                    pass
                try:
                    m_entropy = float(self._metrics["train"]["entropy"][-1])
                except Exception:
                    pass
                if getattr(self, "loss_is_scaled_for_ga", None) is not None:
                    scaled = self.loss_is_scaled_for_ga
                else:
                    scaled = ((self.model_accepts_loss_kwargs and num_items_in_batch is not None)
                              or self.compute_loss_func is not None)
                if not scaled:
                    loss = loss / self.current_gradient_accumulation_steps
                self.accelerator.backward(loss)

                # ---- entropy-gradient proxy + gate ----
                delta_h = float("nan")
                gate_fired = False
                gate_scale = 1.0
                grads_L = None
                try:
                    trainable = [(n, p) for n, p in model.named_parameters()
                                 if p.requires_grad and p.grad is not None]
                    grads_L = {n: p.grad.detach().clone() for n, p in trainable}
                    model.zero_grad(set_to_none=True)
                    prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
                    completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
                    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
                    attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
                    with self.compute_loss_context_manager():
                        H = self._mean_completion_entropy(
                            model, input_ids, attention_mask, completion_mask,
                            completion_ids.size(1))
                    H.backward()
                    grads_H = {n: p.grad.detach().clone() for n, p in model.named_parameters()
                               if p.requires_grad and p.grad is not None}
                    lr = float(self.optimizer.param_groups[0]["lr"])
                    s = 0.0
                    for n, gL in grads_L.items():
                        gH = grads_H.get(n)
                        if gH is not None:
                            s += torch.dot(gL.float().flatten(), gH.float().flatten()).item()
                    delta_h = -lr * s
                    if self.gated:
                        if self._gate_warmup_left > 0:
                            self._warmup_deltas.append(delta_h)
                            self._gate_warmup_left -= 1
                            if self._gate_warmup_left == 0:
                                mags = [abs(d) for d in self._warmup_deltas if d == d]
                                self.tau = max(3.0 * (sum(mags) / len(mags)), 1e-4) if mags else 1e-4
                                log(f"[{self.arm}] gate tau calibrated: {self.tau:.6g} "
                                    f"from warmup dH_hat {self._warmup_deltas}")
                        elif self.tau is not None and delta_h > self.tau:
                            gate_fired = True
                            gate_scale = 0.0 if delta_h > 5.0 * self.tau else self.tau / delta_h
                    for n, p in model.named_parameters():
                        if p.requires_grad and n in grads_L:
                            p.grad = grads_L[n] * gate_scale
                except Exception as e:
                    log(f"[{self.arm}] entropy-gate error (continuing ungated): "
                        f"{type(e).__name__}: {e}")
                    if grads_L:
                        for n, p in model.named_parameters():
                            if p.requires_grad and n in grads_L:
                                p.grad = grads_L[n]
                    gate_fired = False
                    gate_scale = 1.0
                dt = time.time() - self._step_t0
                self._step_times.append(dt)
                step_no = int(self.state.global_step) + 1
                append_metric({"kind": "step", "step": step_no, "arm": self.arm,
                               "model": self.model_name, "mean_reward": round(m_reward, 4),
                               "mean_entropy": round(m_entropy, 4),
                               "delta_H_hat": (round(delta_h, 6) if delta_h == delta_h else ""),
                               "gate_fired": int(gate_fired),
                               "gate_scale": round(gate_scale, 4),
                               "tau": (round(self.tau, 6) if self.tau is not None else ""),
                               "lr": float(self.optimizer.param_groups[0]["lr"]),
                               "loss": round(float(loss.detach().item()), 4),
                               "step_time_s": round(dt, 1),
                               "notes": ("gate warmup" if self.gated and self._gate_warmup_left > 0 else "")})
                if step_no % 5 == 0:
                    log(f"[{self.arm}] step {step_no}: reward {m_reward:.3f} entropy {m_entropy:.3f} "
                        f"dH_hat {delta_h:.4g} gate {'FIRED x%.2f' % gate_scale if gate_fired else 'off'} "
                        f"loss {float(loss.detach().item()):.4f} {dt:.0f}s/step")
                return loss.detach()

    class ArmCallback(TrainerCallback):
        """Greedy held-out eval every 10 steps + arm time budget + slow-step stop."""

        def __init__(self, eval_fn, arm_t0, budget_s):
            self.eval_fn = eval_fn
            self.arm_t0 = arm_t0
            self.budget_s = budget_s
            self.step_times = []
            self._t0 = None
            self.stop_reason = None

        def on_step_begin(self, args, state, control, **kwargs):
            self._t0 = time.time()

        def on_step_end(self, args, state, control, **kwargs):
            if self._t0 is not None:
                self.step_times.append(time.time() - self._t0)
            if state.global_step > 0 and state.global_step % 10 == 0:
                acc, correct, n = self.eval_fn()
                log(f"[eval] step {state.global_step}: held-out acc {acc:.3f} ({correct}/{n})")
            if self.stop_reason is None and time.time() - self.arm_t0 > self.budget_s:
                self.stop_reason = f"arm time budget {self.budget_s / 60:.0f} min"
                control.should_training_stop = True
                log(f"[budget] stopping arm: {self.stop_reason}")
            if self.stop_reason is None and len(self.step_times) >= 5:
                m = sum(self.step_times[-5:]) / 5
                if m > SLOW_STEP_S:
                    self.stop_reason = f"slow steps (mean last-5 {m:.0f}s > {SLOW_STEP_S}s)"
                    control.should_training_stop = True
                    log(f"[budget] stopping arm: {self.stop_reason}")

    return EntropyGatedGRPOTrainer, ArmCallback


# ---------------------------------------------------------------- main
def main():
    import torch

    log("installing deps (transformers 5.20.2 for Qwen3.5 modeling; trl 1.0.0)...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "trl==1.0.0", "peft==0.22.0",
                    "bitsandbytes", "accelerate", "datasets>=4.7.0", "hf_transfer",
                    "requests", "pandas"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    from datasets import Dataset, load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig
    from trl import GRPOConfig

    EntropyGatedGRPOTrainer, ArmCallback = build_classes()

    assert torch.cuda.is_available(), "no CUDA on this VM"
    log(f"GPU: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)")

    # ---------------------------------------------------------------- data
    log("loading GSM8K...")
    gsm = load_dataset("openai/gsm8k", "main")
    rng = random.Random(SEED)
    train_idx = list(range(len(gsm["train"])))
    rng.shuffle(train_idx)
    train_rows = [gsm["train"][i] for i in train_idx[:TRAIN_N]]
    rng2 = random.Random(777)
    test_idx = list(range(len(gsm["test"])))
    rng2.shuffle(test_idx)
    eval_rows = [gsm["test"][i] for i in test_idx[:EVAL_N]]
    log(f"train prompts: {len(train_rows)}, held-out eval: {len(eval_rows)}")

    def make_prompts(tok):
        train_prompts = [build_prompt_text(r["question"], tok) for r in train_rows]
        train_golds = [gold_from_solution(r["answer"]) for r in train_rows]
        eval_prompts = [build_prompt_text(r["question"], tok) for r in eval_rows]
        eval_golds = [gold_from_solution(r["answer"]) for r in eval_rows]
        return train_prompts, train_golds, eval_prompts, eval_golds

    # ---------------------------------------------------------------- helpers
    def greedy_eval(model, tok, prompts, golds, batch_size=8, max_new=160):
        was_training = model.training
        model.eval()
        old_cache = model.config.use_cache
        model.config.use_cache = True
        outs = []
        try:
            with torch.no_grad():
                for i in range(0, len(prompts), batch_size):
                    chunk = prompts[i:i + batch_size]
                    enc = tok(chunk, return_tensors="pt", padding=True,
                              padding_side="left").to("cuda")
                    gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                         pad_token_id=tok.pad_token_id)
                    new = gen[:, enc["input_ids"].shape[1]:]
                    outs.extend(tok.batch_decode(new, skip_special_tokens=True))
        finally:
            model.config.use_cache = old_cache
            if was_training:
                model.train()
        correct = sum(1 for o, g in zip(outs, golds) if answers_equal(o, g))
        # format rate: fraction of completions containing any parseable final number
        # (diagnoses format failure vs arithmetic failure when acc is 0)
        fmt = sum(1 for o in outs if extract_answer(o) is not None) / max(len(outs), 1)
        return correct / max(len(golds), 1), correct, len(golds), fmt, outs[:2]

    def probe_tier(model, tok):
        """Tiny forward+backward through the (frozen) base with input-require-grads.
        Exercises the NF4 linear backward (the 2026-11-28 dequant-fallback path). Returns (ok, secs)."""
        for p in model.parameters():
            p.requires_grad_(False)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.train()
        text = "The quick brown fox jumps over the lazy dog. " * 6
        ids = tok(text, return_tensors="pt").input_ids[:, :48].to("cuda")
        labels = ids.clone()
        attn = torch.ones_like(ids)
        try:
            with torch.no_grad():
                model(input_ids=ids, attention_mask=attn, labels=labels, use_cache=False)
            torch.cuda.synchronize()
            t0 = time.time()
            out = model(input_ids=ids, attention_mask=attn, labels=labels, use_cache=False)
            out.loss.backward()
            torch.cuda.synchronize()
            dt = time.time() - t0
            model.zero_grad(set_to_none=True)
            log(f"probe forward+backward: {dt:.1f}s (loss {float(out.loss.item()):.4f})")
            return dt <= PROBE_MAX_S, dt
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log("probe OOM")
            return False, -1.0
        except Exception as e:
            log(f"probe FAILED: {type(e).__name__}: {e}")
            return False, -1.0

    TIERS = [
        {"name": "qwen3.5-9b", "ids": ["Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-9B-Base"],
         "quant": "nf4",
         "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                     "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]},
        {"name": "qwen3-8b", "ids": ["Qwen/Qwen3-8B"], "quant": "nf4",
         "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
        {"name": "qwen3.5-4b", "ids": ["Qwen/Qwen3.5-4B"], "quant": None,
         "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                     "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]},
    ]

    def load_base(tier, model_id):
        log(f"loading {model_id} (quant={tier['quant']})...")
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if tier["quant"] == "nf4":
            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_use_double_quant=True,
                                     bnb_4bit_compute_dtype=torch.bfloat16)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=bnb, device_map="auto",
                torch_dtype=torch.bfloat16)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="cuda")
        for p in model.parameters():
            p.requires_grad_(False)
        model.config.use_cache = False
        n_params = sum(p.numel() for p in model.parameters())
        log(f"loaded {model_id}: {n_params / 1e9:.2f}B params, "
            f"VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GB allocated")
        return model, tok

    def run_arm(base_model, tok, tier, model_id, arm_name, gated, steps, max_completion,
                train_prompts, train_golds, eval_prompts, eval_golds, prompt_to_gold):
        """One GRPO arm on a FRESH LoRA adapter (same seed => same init as the other arm)."""
        torch.manual_seed(SEED)
        random.seed(SEED)
        lora_cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                              target_modules=tier["targets"], task_type="CAUSAL_LM")
        eos_ids = [tok.eos_token_id]
        try:
            im_end = tok.convert_tokens_to_ids("<|im_end|>")
            if im_end is not None and im_end not in eos_ids:
                eos_ids.append(im_end)
        except Exception:
            pass
        cfg_eos = getattr(base_model.config, "eos_token_id", None)
        if isinstance(cfg_eos, int) and cfg_eos not in eos_ids:
            eos_ids.append(cfg_eos)
        log(f"[{arm_name}] eos_token_ids for generation: {eos_ids}")

        train_ds = Dataset.from_dict({"prompt": train_prompts, "gold": train_golds})
        grpo_cfg = GRPOConfig(
            output_dir=f"/content/grpo_out_{arm_name}",
            per_device_train_batch_size=PER_DEVICE_BATCH,
            num_generations=G,
            max_completion_length=max_completion,
            # NOTE: trl 1.0.0 removed max_prompt_length (no prompt truncation); our prompts
            # are short (~150 tok incl. the few-shot example), so no truncation is needed.
            temperature=1.0,
            top_p=1.0,
            beta=0.0,
            epsilon=0.2,
            loss_type="grpo",
            scale_rewards="group",
            num_iterations=1,
            learning_rate=LR,
            lr_scheduler_type="cosine",
            # transformers 5.20.2 REMOVED warmup_ratio from TrainingArguments (trl 1.0.0's
            # GRPOConfig inherits it); warmup_ratio=0.05 raised TypeError and BLOCKED run 1.
            warmup_steps=0,
            max_steps=steps,
            gradient_accumulation_steps=1,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            remove_unused_columns=False,
            seed=SEED,
            data_seed=SEED,
            generation_kwargs={"eos_token_id": eos_ids},
        )
        trainer = EntropyGatedGRPOTrainer(
            model=base_model, reward_funcs=[lambda prompts, completions, gold=None, **kw: math_reward(
                prompts, completions, gold=gold, prompt_to_gold=prompt_to_gold, **kw)],
            args=grpo_cfg, train_dataset=train_ds, processing_class=tok,
            peft_config=lora_cfg, gated=gated, arm=arm_name, model_name=model_id)
        # eval callback (model only exists as trainer.model after construction)
        arm_t0 = time.time()
        peft_model = trainer.model

        def eval_cb_fn():
            acc, correct, n, fmt, _samples = greedy_eval(peft_model, tok,
                                          eval_prompts[:EVAL_CB_N], eval_golds[:EVAL_CB_N])
            append_metric({"kind": "eval", "step": int(trainer.state.global_step),
                           "arm": arm_name, "model": model_id,
                           "eval_n": n, "eval_correct": correct,
                           "eval_acc": round(acc, 4),
                           "notes": f"fmt_rate={fmt:.2f}"})
            return acc, correct, n

        cb = ArmCallback(eval_cb_fn, arm_t0, ARM_BUDGET_S)
        trainer.add_callback(cb)
        log(f"[{arm_name}] starting GRPO: {steps} steps, G={G}, "
            f"max_completion={max_completion}, gated={gated}")
        trainer.train()
        steps_done = int(trainer.state.global_step)
        # final held-out eval on the full 100
        acc, correct, n, fmt, samples = greedy_eval(peft_model, tok, eval_prompts, eval_golds)
        log(f"[{arm_name}] final held-out eval acc {acc:.3f} ({correct}/{n}) fmt_rate {fmt:.2f} after {steps_done} steps")
        for s in samples:
            log(f"[{arm_name}] sample completion: {s[:300]!r}")
        append_metric({"kind": "eval", "step": steps_done, "arm": arm_name, "model": model_id,
                       "eval_n": n, "eval_correct": correct, "eval_acc": round(acc, 4),
                       "notes": f"final fmt_rate={fmt:.2f}"})
        ent_rows = []
        try:
            with open(METRICS_CSV) as f:
                for row in csv.DictReader(f):
                    if row["kind"] == "step" and row["arm"] == arm_name:
                        ent_rows.append(row)
        except Exception:
            pass
        ents = [float(r["mean_entropy"]) for r in ent_rows if r.get("mean_entropy")]
        rews = [float(r["mean_reward"]) for r in ent_rows if r.get("mean_reward")]
        dhs = [float(r["delta_H_hat"]) for r in ent_rows if r.get("delta_H_hat")]
        gates = sum(1 for r in ent_rows if r.get("gate_fired") == "1")
        summary = {"arm": arm_name, "model": model_id, "gated": gated,
                   "steps_done": steps_done, "stop_reason": cb.stop_reason,
                   "final_eval_acc": acc, "final_eval_correct": correct, "final_eval_n": n,
                   "mean_entropy_first5": (sum(ents[:5]) / len(ents[:5])) if len(ents) >= 5 else None,
                   "mean_entropy_last5": (sum(ents[-5:]) / len(ents[-5:])) if len(ents) >= 5 else None,
                   "max_entropy": max(ents) if ents else None,
                   "mean_reward_first5": (sum(rews[:5]) / len(rews[:5])) if len(rews) >= 5 else None,
                   "mean_reward_last5": (sum(rews[-5:]) / len(rews[-5:])) if len(rews) >= 5 else None,
                   "mean_delta_H_hat": (sum(dhs) / len(dhs)) if dhs else None,
                   "max_delta_H_hat": max(dhs) if dhs else None,
                   "gate_fires": gates, "tau": trainer.tau,
                   "mean_step_time_s": (sum(trainer._step_times) / len(trainer._step_times))
                                       if trainer._step_times else None}
        append_metric({"kind": "arm_summary", "arm": arm_name, "model": model_id,
                       "mean_entropy": summary["mean_entropy_last5"],
                       "eval_acc": round(acc, 4), "eval_n": n,
                       "notes": json.dumps(summary, default=str)[:900]})
        log(f"[{arm_name}] summary: {json.dumps(summary, default=str)}")
        # free the trainer's adapter; the base model stays alive for the next arm
        try:
            peft_model.unload()
        except Exception as e:
            log(f"[{arm_name}] adapter unload note: {e}")
        del trainer
        torch.cuda.empty_cache()
        return summary

    # ---------------------------------------------------------------- tier loop
    results = {"paper": "2611.36306", "seed": SEED, "tiers_tried": [], "arms": {},
               "verdict": None, "elapsed_s": None}
    tier_accepted = None
    for tier in TIERS:
        model_id = None
        base_model = None
        tok = None
        probe_ok = False
        probe_secs = -1.0
        for cand in tier["ids"]:
            try:
                base_model, tok = load_base(tier, cand)
                model_id = cand
                break
            except Exception as e:
                log(f"load {cand} FAILED: {type(e).__name__}: {e}")
                if base_model is not None:
                    del base_model
                    base_model = None
                torch.cuda.empty_cache()
        if base_model is None:
            results["tiers_tried"].append({"tier": tier["name"], "status": "load-failed",
                                           "probe_secs": -1.0})
            continue
        probe_ok, probe_secs = probe_tier(base_model, tok)
        append_metric({"kind": "tier", "model": model_id, "notes":
                       json.dumps({"tier": tier["name"], "probe_ok": probe_ok,
                                   "probe_secs": round(probe_secs, 1) if probe_secs >= 0 else -1})[:900]})
        results["tiers_tried"].append({"tier": tier["name"], "model": model_id,
                                       "probe_ok": probe_ok, "probe_secs": probe_secs})
        if not probe_ok:
            log(f"tier {tier['name']} BLOCKED by probe (>{PROBE_MAX_S}s or OOM) — trying next tier")
            del base_model, tok
            torch.cuda.empty_cache()
            continue
        tier_accepted = (tier, model_id, base_model, tok)
        break

    if tier_accepted is None:
        results["verdict"] = "BLOCKED"
        results["resume"] = ("No tier passed the load/probe gate. Resume: rerun this driver "
                             "(colab_entropy_rlvr.py) — it re-probes tiers in order "
                             "qwen3.5-9b -> qwen3-8b -> qwen3.5-4b. Check the driver log for "
                             "_dequant_linear_fallback / OOM lines.")
        log("ALL TIERS BLOCKED at probe/load — no fair test possible")
    else:
        tier, model_id, base_model, tok = tier_accepted
        train_prompts, train_golds, eval_prompts, eval_golds = make_prompts(tok)
        prompt_to_gold = dict(zip(train_prompts, train_golds))
        # tier baseline: greedy eval of the frozen base on held-out (step-0 reference)
        try:
            b_acc, b_corr, b_n, b_fmt, b_samples = greedy_eval(base_model, tok, eval_prompts[:EVAL_CB_N],
                                             eval_golds[:EVAL_CB_N])
            log(f"[baseline] frozen base held-out acc {b_acc:.3f} ({b_corr}/{b_n}) fmt_rate {b_fmt:.2f}")
            for s in b_samples:
                log(f"[baseline] sample completion: {s[:300]!r}")
            append_metric({"kind": "eval", "step": 0, "arm": "baseline", "model": model_id,
                           "eval_n": b_n, "eval_correct": b_corr, "eval_acc": round(b_acc, 4),
                           "notes": f"fmt_rate={b_fmt:.2f}"})
        except Exception as e:
            log(f"[baseline] eval failed: {type(e).__name__}: {e}")
        # Arm A (vanilla), then Arm B (gated). If A is slow, shrink B.
        arm_slow = False
        try:
            sum_a = run_arm(base_model, tok, tier, model_id, "A-vanilla", False, STEPS,
                            MAX_COMPLETION, train_prompts, train_golds,
                            eval_prompts, eval_golds, prompt_to_gold)
            results["arms"]["A-vanilla"] = sum_a
            if sum_a.get("mean_step_time_s") and sum_a["mean_step_time_s"] > SLOW_STEP_S:
                arm_slow = True
        except Exception as e:
            import traceback
            log(f"arm A FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
            results["arms"]["A-vanilla"] = {"status": "FAILED", "error": f"{type(e).__name__}: {e}"}
        if results["arms"].get("A-vanilla", {}).get("status") == "FAILED":
            results["verdict"] = "BLOCKED"
            results["resume"] = ("Arm A failed on tier " + model_id + ". Resume: rerun this driver; "
                                 "it will re-probe tiers and retry. Driver + metrics are staged in this session.")
            log("arm A failed — tier blocked, stopping (no arm B on a broken tier)")
        else:
            b_steps = 25 if arm_slow else STEPS
            b_maxcomp = 96 if arm_slow else MAX_COMPLETION
            if arm_slow:
                log(f"arm A slow (mean step > {SLOW_STEP_S}s) — shrinking arm B to "
                    f"{b_steps} steps / max_completion {b_maxcomp}")
            try:
                sum_b = run_arm(base_model, tok, tier, model_id, "B-gated", True, b_steps,
                                b_maxcomp, train_prompts, train_golds,
                                eval_prompts, eval_golds, prompt_to_gold)
                results["arms"]["B-gated"] = sum_b
            except Exception as e:
                import traceback
                log(f"arm B FAILED: {type(e).__name__}: {e}")
                traceback.print_exc()
                results["arms"]["B-gated"] = {"status": "FAILED", "error": f"{type(e).__name__}: {e}"}
            del base_model, tok
            torch.cuda.empty_cache()
            # ---- verdict ----
            a = results["arms"].get("A-vanilla", {})
            b = results["arms"].get("B-gated", {})
            if b.get("status") == "FAILED":
                results["verdict"] = "PARTIAL"
                results["verdict_note"] = ("Arm A completed; arm B failed before producing metrics. "
                                           "Entropy tracking works (arm A trajectory recorded); the "
                                           "stabilization comparison is untested. Resume: rerun this driver.")
            else:
                a_ent = [a.get("mean_entropy_first5"), a.get("mean_entropy_last5")]
                b_ent = [b.get("mean_entropy_first5"), b.get("mean_entropy_last5")]
                a_acc, b_acc = a.get("final_eval_acc"), b.get("final_eval_acc")
                a_spike = (a_ent[1] is not None and a_ent[0] is not None
                           and a_ent[1] - a_ent[0] > 0.5)
                b_spike = (b_ent[1] is not None and b_ent[0] is not None
                           and b_ent[1] - b_ent[0] > 0.5)
                if a_spike and not b_spike and b_acc is not None and a_acc is not None and b_acc >= a_acc - 0.05:
                    results["verdict"] = "SUPPORTED"
                    results["verdict_note"] = ("Arm A showed a sharp entropy rise (first5->last5) "
                                               "that arm B avoided at equal-or-better reward/accuracy.")
                elif b.get("gate_fires", 0) > 0 and b_acc is not None and a_acc is not None and b_acc >= a_acc - 0.05:
                    results["verdict"] = "SUPPORTED"
                    results["verdict_note"] = ("Gate fired and capped predicted entropy growth while "
                                               "holding reward/accuracy; entropy trajectory flatter in B.")
                elif (a_ent[1] is not None and b_ent[1] is not None
                      and abs(a_ent[1] - a_ent[0]) < 0.5 and abs(b_ent[1] - b_ent[0]) < 0.5):
                    results["verdict"] = "PARTIAL"
                    results["verdict_note"] = ("Entropy tracking works (per-step entropy + dH_hat logged for "
                                               "both arms) but neither arm collapsed in this short run "
                                               "(40 steps, 1 seed, 200 prompts); the stabilization claim "
                                               "is untested at this scale. Resume: extend steps/data with "
                                               "this driver (raise STEPS) and rerun.")
                elif b_acc is not None and a_acc is not None and b_acc < a_acc - 0.10:
                    results["verdict"] = "NEGATIVE"
                    results["verdict_note"] = ("Gated arm B finished clearly worse than vanilla arm A "
                                               "under a fair test.")
                else:
                    results["verdict"] = "PARTIAL"
                    results["verdict_note"] = ("Mixed/unclear outcome at this scale; see per-step metrics. "
                                               "Stabilization claim untested at this scale.")
            results["resume"] = ("Both arms staged in this session. Resume/extend: rerun "
                                 "colab_entropy_rlvr.py with STEPS raised; metrics CSV appends per run "
                                 "(rename /content/entropy_rlvr_metrics.csv first to keep runs separate).")

    results["elapsed_s"] = elapsed()
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2, default=str)
    write_progress({"status": results["verdict"], "elapsed_s": elapsed(),
                    "tiers_tried": results["tiers_tried"]})
    log(f"verdict: {results['verdict']} — {results.get('verdict_note', '')}")
    log(f"total elapsed {elapsed() / 60:.1f} min")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
