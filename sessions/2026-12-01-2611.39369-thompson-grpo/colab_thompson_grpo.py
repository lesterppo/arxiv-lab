#!/usr/bin/env python3
"""Thompson-Sampled Curriculum (TSC) for GRPO — arXiv 2611.39369.

Core claim tested: in GRPO ~half of rollouts fall in zero-variance groups (all rewards equal)
and produce no gradient. TSC predicts before generation which prompts will produce varied
rewards, updates the prediction during training, and: increases the accuracy gain from
training by ~32% while removing 55-96% of zero-variance groups without extra rollouts;
DAPO needs ~2x the rollouts of TSC for the same accuracy; on code it reaches uniform
sampling's best held-out accuracy with 63% of rollouts.

Test: GRPO with verifiable exact-match rewards on GSM8K-style math, two arms on the same
seed/data/prompts, each on a FRESH LoRA adapter (same init):
  A. uniform sampling (TRL default RepeatSampler — prompts in shuffled order)
  B. Thompson-sampled curriculum (TSC) — prompts chosen by Thompson sampling over a
     per-prompt Beta posterior on P(prompt yields a varied-reward group).

TSC implementation (this driver, exact mechanism — not a proxy):
  - One Beta(alpha, beta) posterior per train prompt, prior Beta(1, 1).
  - Before each generation step, Thompson-sample a score ~ Beta(a_i, b_i) for every prompt
    and select the top-k (k = unique prompts/step) prompts. Selection happens lazily
    inside a torch Sampler (ThompsonSampler) that mirrors trl's RepeatSampler yield
    pattern (each chosen index repeated G times consecutively), so TRL's group
    structure (consecutive groups of G completions per prompt) is preserved.
  - After generation, the reward function records each group's rewards; the sampler
    consumes them on the next batch pull (the DataLoader is synchronous, num_workers=0,
    so the sampler resumes only after the previous optimizer step) and updates the
    posterior: varied group (not all rewards equal) -> alpha += 1, flat group -> beta += 1.
  - Logged per step: chosen prompt indices, sampled scores, posterior means, varied
    flags, zero-variance group fraction; cumulative zero-variance fraction per arm.

Scale shrink (standing rule: shrink the EXPERIMENT, never the model): 6 steps/arm,
G=4, 2 unique prompts/step, max_completion_length 128, TRAIN_N=60 prompts (a 60-prompt
pool lets the 12 prompt-observations/arm actually move the posterior; a 200-prompt
pool would leave the curriculum unlearned in 6 steps). Both arms see the SAME 60-prompt
pool, same seed, same prompts order source, same max_completion (yesterday's arms
differed in max_completion — a confound this run removes).

Measured per arm: zero-variance group fraction (cumulative over the run), held-out
exact-match accuracy (same 100-prompt held-out set as 2026-11-30, seed 20261130 data
split), accuracy gain per rollout (rollouts = steps * prompts/step * G).

Stack (verified 2026-11-30, REUSED): Qwen3.5-9B NF4 QLoRA r=16/a=32 bf16 (tier probe
1.5 s, VRAM ~14.6-14.9 GB); transformers==5.20.2 + trl==1.0.0 (trl 0.22.2/0.24.0
cannot import GRPOTrainer under transformers 5.x); `!pip uninstall -y torchao` right
after pip installs (Colab ships torchao 0.10, peft needs >0.16); base model does NOT
follow ChatML — plain "Q:/A:" few-shot prompt (ChatML scored 0/50 on 2026-11-30);
-Instruct repos are gated (HF 401), use public base repos; LoRA targets for Qwen3.5
include DeltaNet projections, conv1d excluded. GRPO steps are SLOW (~243 s/step at
max_completion 160, G=4, 2 prompts/step on 2026-11-30) — hence 6 steps/arm here.

Self-contained Colab driver. Writes /content/thompson_grpo_metrics.csv
(kind=step/eval/tier/arm_summary/tsc), /content/thompson_grpo_results.json,
/content/thompson_grpo_progress.json. Prints TRAIN_DONE last.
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
METRICS_CSV = "/content/thompson_grpo_metrics.csv"
RESULTS_JSON = "/content/thompson_grpo_results.json"
PROGRESS_JSON = "/content/thompson_grpo_progress.json"

SEED_DATA = 20261130      # data split seed — SAME held-out 100 as 2026-11-30 (comparability)
SEED_TRAIN = 20261201     # training/sampler seed for this run
TRAIN_N = 60
EVAL_N = 100
EVAL_CB_N = 50
STEPS = 6
G = 4
PROMPTS_PER_STEP = 2      # unique prompts per optimizer step (batch = 2 x G = 8)
PER_DEVICE_BATCH = 8
MAX_COMPLETION = 128
LR = 5e-5
LORA_R = 16
LORA_ALPHA = 32
ARM_BUDGET_S = 75 * 60
SLOW_STEP_S = 600         # effectively off; arm time budget is the stop (steps are ~200 s)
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
    in ChatML: 2026-11-30 run 1 wrapped this in the tokenizer's chat template and the
    frozen base scored 0/50 greedy on held-out GSM8K. `tok` is accepted for signature
    parity only and is deliberately unused here."""
    return ("Solve the problem step by step. Put the final answer in \\boxed{}.\n\n"
            f"Example:\nQ: {FEWSHOT_Q}\nA: {FEWSHOT_A}\n\nQ: {question}\nA:")


# ---------------------------------------------------------------- Thompson-sampled curriculum (pure logic, no torch)
def thompson_select(alpha, beta, k, rng):
    """Thompson-sample one score per prompt ~ Beta(a_i, b_i); return the top-k indices
    (highest sampled score first) and the full sampled-score list."""
    scores = [rng.betavariate(a, b) for a, b in zip(alpha, beta)]
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return ranked[:k], scores


def beta_update_group(alpha, beta, idx, rewards):
    """Update the Beta posterior for one prompt from one observed group of rewards.
    Returns 1 if the group was varied (not all rewards equal), else 0."""
    varied = 1 if len(set(rewards)) > 1 else 0
    alpha[idx] += varied
    beta[idx] += (1 - varied)
    return varied


def record_groups(sh, groups):
    """Record one step's observed groups (called by the reward function, BOTH arms):
    cumulative zero-variance counters + per-step group log. This is the single source
    of truth for the zero-variance metric — it runs for every step in both arms,
    including the final step (the sampler never pulls a batch after the last step,
    so sampler-side accounting alone would lose it)."""
    n_zero = sum(1 for _idx, r in groups if len(set(r)) <= 1)
    sh["cum_zero_var_groups"] = sh.get("cum_zero_var_groups", 0) + n_zero
    sh["cum_groups"] = sh.get("cum_groups", 0) + len(groups)
    sh["last_step_zero_var"] = n_zero / max(len(groups), 1)
    sh.setdefault("group_log", []).append({
        "step": sh.get("step", 0),
        "prompts": [idx for idx, _ in groups],
        "varied": [1 if len(set(r)) > 1 else 0 for _idx, r in groups]})
    return n_zero


def update_posterior_from_last_groups(sh):
    """Apply the Beta posterior updates for the groups in sh['last_groups'] (TSC arm
    only; called by ThompsonSampler before each next batch, and once after training
    ends so the final step's groups update the posterior too). Clears the buffer;
    does NOT touch the counters — those are owned by record_groups."""
    groups = sh.get("last_groups") or []
    for idx, rewards in groups:
        if idx is None:
            continue
        beta_update_group(sh["alpha"], sh["beta"], idx, rewards)
    sh["last_groups"] = []


try:
    from torch.utils.data import Sampler as _SamplerBase
except Exception:
    _SamplerBase = object  # local CPU smoke tests: torch absent; Colab always has torch


class ThompsonSampler(_SamplerBase):
    """torch Sampler mirroring trl's RepeatSampler yield pattern, but the unique prompts
    in each batch are chosen by Thompson sampling over a shared Beta posterior.

    The sampler is a lazy generator: the DataLoader (num_workers=0, synchronous) pulls
    one batch of indices at a time, and only resumes this generator for the NEXT batch
    after the previous training step (generation + reward + optimizer step) has
    completed. So when __iter__ resumes for batch k+1, shared['last_groups'] already
    holds step k's observed group rewards (recorded by the reward function during
    compute_loss), and the posterior update below is correctly sequenced. Each batch
    yields PROMPTS_PER_STEP unique indices, each repeated G times consecutively —
    exactly the group structure TRL's _prepare_inputs expects.

    shared dict keys (created per arm in run_arm):
      alpha/beta: per-prompt Beta posterior params (lists, len = pool size)
      rng: random.Random for Thompson sampling
      last_groups: [(prompt_idx, [rewards...]), ...] from the last completed step
      last_selection: {'chosen': [...], 'scores': [...], 'posterior_means': [...]}
      selections: list of per-step selection records (appended here)
      cum_zero_var_groups / cum_groups: cumulative zero-variance counters
      last_step_zero_var: zero-variance fraction of the last completed step
    """

    def __init__(self, data_source, mini_repeat_count, batch_size, n_batches, shared):
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.n_batches = n_batches
        self.shared = shared
        self.num_samples = len(data_source)

    def __iter__(self):
        sh = self.shared
        for _batch in range(self.n_batches):
            # 1. consume last step's observed groups -> posterior update (counters and
            # group log are owned by the reward function via record_groups, both arms)
            update_posterior_from_last_groups(sh)
            # 2. Thompson-sample the next batch of unique prompts
            chosen, scores = thompson_select(sh["alpha"], sh["beta"], self.batch_size, sh["rng"])
            post_means = [a / (a + b) for a, b in zip(sh["alpha"], sh["beta"])]
            sh["last_selection"] = {"chosen": list(chosen), "scores": [scores[i] for i in chosen],
                                    "posterior_means": [post_means[i] for i in chosen]}
            sh["selections"].append({"batch": len(sh["selections"]),
                                     "chosen": list(chosen),
                                     "sampled_scores": [round(scores[i], 4) for i in chosen],
                                     "posterior_means": [round(post_means[i], 4) for i in chosen]})
            # 3. yield each chosen index mini_repeat_count times consecutively
            for idx in chosen:
                for _ in range(self.mini_repeat_count):
                    yield idx

    def __len__(self):
        return self.n_batches * self.batch_size * self.mini_repeat_count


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


METRICS_HEADER = ["kind", "step", "arm", "model", "mean_reward", "mean_entropy", "zero_var_frac",
                  "cum_zero_var_frac", "chosen_prompts", "varied_flags", "lr", "loss",
                  "step_time_s", "eval_n", "eval_correct", "eval_acc", "notes"]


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
    TSC GRPO subclass + callback. Kept in a factory so the pure logic above stays importable
    without torch (local CPU tests) and the driver stays a single file for Colab upload."""
    import torch
    from transformers import TrainerCallback
    from trl import GRPOTrainer

    class TSCGRPOTrainer(GRPOTrainer):
        """GRPOTrainer with Thompson-sampled curriculum prompt selection (arm B) or the
        default uniform RepeatSampler (arm A). No training_step surgery: step metrics are
        logged by the callback from _metrics + the shared TSC state."""

        def __init__(self, *args, tsc=False, tsc_shared=None, arm="?", model_name="?", **kwargs):
            super().__init__(*args, **kwargs)
            self.tsc = tsc
            self.tsc_shared = tsc_shared
            self.arm = arm
            self.model_name = model_name
            self._step_times = []

        def _get_train_sampler(self, dataset=None):
            if not self.tsc:
                return super()._get_train_sampler(dataset)
            if dataset is None:
                dataset = self.train_dataset
            return ThompsonSampler(
                data_source=dataset,
                mini_repeat_count=self.num_generations,
                batch_size=self.args.generation_batch_size // self.num_generations,
                n_batches=self.args.max_steps,
                shared=self.tsc_shared)

    class ArmCallback(TrainerCallback):
        """Per-step metric logging (reward/entropy from _metrics + TSC state), a mid-run
        held-out eval at step 3, arm time budget, slow-step stop."""

        def __init__(self, eval_fn, arm_t0, budget_s, trainer_ref, shared, arm_name, model_id):
            self.eval_fn = eval_fn
            self.arm_t0 = arm_t0
            self.budget_s = budget_s
            self.trainer_ref = trainer_ref  # set after trainer construction (needs .model/_metrics)
            self.shared = shared
            self.arm_name = arm_name
            self.model_id = model_id
            self.step_times = []
            self._t0 = None
            self.stop_reason = None

        def on_step_begin(self, args, state, control, **kwargs):
            self._t0 = time.time()

        def on_step_end(self, args, state, control, **kwargs):
            if self._t0 is not None:
                self.step_times.append(time.time() - self._t0)
            step_no = int(state.global_step)
            m_reward = float("nan")
            m_entropy = float("nan")
            loss = float("nan")
            lr = float("nan")
            try:
                m_reward = float(self.trainer_ref._metrics["train"]["reward"][-1])
            except Exception:
                pass
            try:
                m_entropy = float(self.trainer_ref._metrics["train"]["entropy"][-1])
            except Exception:
                pass
            try:
                loss = float(self.trainer_ref._metrics["train"]["loss"][-1])
            except Exception:
                pass
            try:
                lr = float(self.trainer_ref.optimizer.param_groups[0]["lr"])
            except Exception:
                pass
            sh = self.shared
            sel = sh.get("last_selection") or {}
            # varied flags for THIS step: from the reward func's groups, not yet consumed
            # by the sampler (consumption happens on the next batch pull).
            cur_varied = [1 if len(set(r)) > 1 else 0
                          for _i, r in (sh.get("last_groups") or [])]
            cum_zv = (sh.get("cum_zero_var_groups", 0) / sh["cum_groups"]
                      if sh.get("cum_groups") else "")
            append_metric({"kind": "step", "step": step_no, "arm": self.arm_name,
                           "model": self.model_id,
                           "mean_reward": round(m_reward, 4) if m_reward == m_reward else "",
                           "mean_entropy": round(m_entropy, 4) if m_entropy == m_entropy else "",
                           "zero_var_frac": (round(sh["last_step_zero_var"], 4)
                                             if sh.get("last_step_zero_var") is not None else ""),
                           "cum_zero_var_frac": (round(cum_zv, 4) if cum_zv != "" else ""),
                           "chosen_prompts": json.dumps(sel.get("chosen", [])),
                           "varied_flags": json.dumps(cur_varied),
                           "lr": lr if lr == lr else "",
                           "loss": round(loss, 4) if loss == loss else "",
                           "step_time_s": round(self.step_times[-1], 1) if self.step_times else ""})
            log(f"[{self.arm_name}] step {step_no}: reward {m_reward:.3f} entropy {m_entropy:.3f} "
                f"zero_var {sh.get('last_step_zero_var')} cum_zero_var {cum_zv} "
                f"chosen {sel.get('chosen')} loss {loss:.4f} "
                f"{self.step_times[-1]:.0f}s/step" if self.step_times else "")
            if step_no == 3:
                acc, correct, n = self.eval_fn()
                log(f"[eval] step {step_no}: held-out acc {acc:.3f} ({correct}/{n})")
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

    return TSCGRPOTrainer, ArmCallback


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

    TSCGRPOTrainer, ArmCallback = build_classes()

    assert torch.cuda.is_available(), "no CUDA on this VM"
    log(f"GPU: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)")

    # ---------------------------------------------------------------- data
    log("loading GSM8K...")
    gsm = load_dataset("openai/gsm8k", "main")
    rng = random.Random(SEED_DATA)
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

    def make_reward_fn(shared, prompt_to_idx, prompt_to_gold):
        """Reward func that ALSO records each step's group rewards into the shared TSC
        state (consumed by ThompsonSampler on the next batch pull) and the per-step
        zero-variance counters. Grouping: TRL passes completions in sampler order —
        consecutive blocks of G belong to one prompt."""
        def reward_fn(prompts, completions, gold=None, **kwargs):
            rewards = math_reward(prompts, completions, gold=gold,
                                  prompt_to_gold=prompt_to_gold, **kwargs)
            groups = []
            for i in range(0, len(completions), G):
                ptxt = prompts[i] if i < len(prompts) else None
                idx = prompt_to_idx.get(ptxt) if ptxt is not None else None
                groups.append((idx, list(rewards[i:i + G])))
            shared["step"] = shared.get("step", 0) + 1
            shared["last_groups"] = groups
            record_groups(shared, groups)
            log(f"[reward] step {shared['step']}: groups={len(groups)} "
                f"zero_var={shared['last_step_zero_var']:.2f} "
                f"mean_reward={sum(rewards) / max(len(rewards), 1):.3f}")
            return rewards
        return reward_fn

    def run_arm(base_model, tok, tier, model_id, arm_name, tsc, steps, max_completion,
                train_prompts, train_golds, eval_prompts, eval_golds, prompt_to_gold,
                prompt_to_idx):
        """One GRPO arm on a FRESH LoRA adapter (same seed => same init as the other arm)."""
        torch.manual_seed(SEED_TRAIN)
        random.seed(SEED_TRAIN)
        shared = {"alpha": [1.0] * len(train_prompts), "beta": [1.0] * len(train_prompts),
                  "rng": random.Random(SEED_TRAIN), "last_groups": [],
                  "last_selection": None, "selections": [],
                  "cum_zero_var_groups": 0, "cum_groups": 0,
                  "last_step_zero_var": None, "step": 0}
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
        log(f"[{arm_name}] eos_token_ids for generation: {eos_ids} tsc={tsc}")

        train_ds = Dataset.from_dict({"prompt": train_prompts, "gold": train_golds})
        grpo_cfg = GRPOConfig(
            output_dir=f"/content/grpo_out_{arm_name}",
            per_device_train_batch_size=PER_DEVICE_BATCH,
            num_generations=G,
            max_completion_length=max_completion,
            temperature=1.0,
            top_p=1.0,
            beta=0.0,
            epsilon=0.2,
            loss_type="grpo",
            scale_rewards="group",
            num_iterations=1,
            learning_rate=LR,
            lr_scheduler_type="cosine",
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
            seed=SEED_TRAIN,
            data_seed=SEED_TRAIN,
            generation_kwargs={"eos_token_id": eos_ids},
        )
        trainer = TSCGRPOTrainer(
            model=base_model,
            reward_funcs=[make_reward_fn(shared, prompt_to_idx, prompt_to_gold)],
            args=grpo_cfg, train_dataset=train_ds, processing_class=tok,
            peft_config=lora_cfg, tsc=tsc, tsc_shared=shared,
            arm=arm_name, model_name=model_id)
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

        cb = ArmCallback(eval_cb_fn, arm_t0, ARM_BUDGET_S, trainer, shared, arm_name, model_id)
        trainer.add_callback(cb)
        log(f"[{arm_name}] starting GRPO: {steps} steps, G={G}, "
            f"max_completion={max_completion}, tsc={tsc}")
        trainer.train()
        steps_done = int(trainer.state.global_step)
        # Finalize: the last step's groups were never consumed by the sampler (no batch
        # is pulled after the final step) — apply their Beta updates now (TSC arm).
        # Counters/group log are already complete (recorded by the reward function).
        update_posterior_from_last_groups(shared)
        acc, correct, n, fmt, samples = greedy_eval(peft_model, tok, eval_prompts, eval_golds)
        log(f"[{arm_name}] final held-out eval acc {acc:.3f} ({correct}/{n}) fmt_rate {fmt:.2f} after {steps_done} steps")
        for s in samples:
            log(f"[{arm_name}] sample completion: {s[:300]!r}")
        append_metric({"kind": "eval", "step": steps_done, "arm": arm_name, "model": model_id,
                       "eval_n": n, "eval_correct": correct, "eval_acc": round(acc, 4),
                       "notes": f"final fmt_rate={fmt:.2f}"})
        # per-step rows for this arm
        step_rows = []
        try:
            with open(METRICS_CSV) as f:
                for row in csv.DictReader(f):
                    if row["kind"] == "step" and row["arm"] == arm_name:
                        step_rows.append(row)
        except Exception:
            pass
        ents = [float(r["mean_entropy"]) for r in step_rows if r.get("mean_entropy")]
        rews = [float(r["mean_reward"]) for r in step_rows if r.get("mean_reward")]
        zv = [float(r["zero_var_frac"]) for r in step_rows if r.get("zero_var_frac") != ""]
        cum_zv = (shared["cum_zero_var_groups"] / shared["cum_groups"]
                  if shared.get("cum_groups") else None)
        summary = {"arm": arm_name, "model": model_id, "tsc": tsc,
                   "steps_done": steps_done, "stop_reason": cb.stop_reason,
                   "final_eval_acc": acc, "final_eval_correct": correct, "final_eval_n": n,
                   "train_rollouts": steps_done * PROMPTS_PER_STEP * G,
                   "cum_zero_var_frac": cum_zv,
                   "zero_var_frac_per_step": zv,
                   "mean_entropy": (sum(ents) / len(ents)) if ents else None,
                   "mean_reward": (sum(rews) / len(rews)) if rews else None,
                   "mean_step_time_s": (sum(cb.step_times) / len(cb.step_times))
                                       if cb.step_times else None,
                   "selections": shared["selections"],
                   "group_log": shared.get("group_log", []),
                   "observed_prompts": len({i for s in shared["selections"] for i in s["chosen"]}),
                   "posterior_means_final": [round(a / (a + b), 3)
                                             for a, b in zip(shared["alpha"], shared["beta"])]}
        append_metric({"kind": "arm_summary", "arm": arm_name, "model": model_id,
                       "cum_zero_var_frac": (round(cum_zv, 4) if cum_zv is not None else ""),
                       "eval_acc": round(acc, 4), "eval_n": n,
                       "notes": json.dumps(summary, default=str)[:900]})
        log(f"[{arm_name}] summary: {json.dumps(summary, default=str)[:2000]}")
        try:
            peft_model.unload()
        except Exception as e:
            log(f"[{arm_name}] adapter unload note: {e}")
        del trainer
        torch.cuda.empty_cache()
        return summary

    # ---------------------------------------------------------------- tier loop
    results = {"paper": "2611.39369", "seed_data": SEED_DATA, "seed_train": SEED_TRAIN,
               "tiers_tried": [], "arms": {}, "verdict": None, "elapsed_s": None}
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
                             "(colab_thompson_grpo.py) — it re-probes tiers in order "
                             "qwen3.5-9b -> qwen3-8b -> qwen3.5-4b. Check the driver log for "
                             "_dequant_linear_fallback / OOM lines.")
        log("ALL TIERS BLOCKED at probe/load — no fair test possible")
    else:
        tier, model_id, base_model, tok = tier_accepted
        train_prompts, train_golds, eval_prompts, eval_golds = make_prompts(tok)
        prompt_to_gold = dict(zip(train_prompts, train_golds))
        prompt_to_idx = {p: i for i, p in enumerate(train_prompts)}
        baseline_acc = None
        try:
            b_acc, b_corr, b_n, b_fmt, b_samples = greedy_eval(base_model, tok, eval_prompts[:EVAL_CB_N],
                                             eval_golds[:EVAL_CB_N])
            baseline_acc = b_acc
            log(f"[baseline] frozen base held-out acc {b_acc:.3f} ({b_corr}/{b_n}) fmt_rate {b_fmt:.2f}")
            for s in b_samples:
                log(f"[baseline] sample completion: {s[:300]!r}")
            append_metric({"kind": "eval", "step": 0, "arm": "baseline", "model": model_id,
                           "eval_n": b_n, "eval_correct": b_corr, "eval_acc": round(b_acc, 4),
                           "notes": f"fmt_rate={b_fmt:.2f}"})
        except Exception as e:
            log(f"[baseline] eval failed: {type(e).__name__}: {e}")
        # Arm A (uniform), then Arm B (TSC). Same steps / max_completion for both arms.
        try:
            sum_a = run_arm(base_model, tok, tier, model_id, "A-uniform", False, STEPS,
                            MAX_COMPLETION, train_prompts, train_golds,
                            eval_prompts, eval_golds, prompt_to_gold, prompt_to_idx)
            results["arms"]["A-uniform"] = sum_a
        except Exception as e:
            import traceback
            log(f"arm A FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
            results["arms"]["A-uniform"] = {"status": "FAILED", "error": f"{type(e).__name__}: {e}"}
        if results["arms"].get("A-uniform", {}).get("status") == "FAILED":
            results["verdict"] = "BLOCKED"
            results["resume"] = ("Arm A failed on tier " + model_id + ". Resume: rerun this driver; "
                                 "it will re-probe tiers and retry. Driver + metrics are staged in this session.")
            log("arm A failed — tier blocked, stopping (no arm B on a broken tier)")
        else:
            try:
                sum_b = run_arm(base_model, tok, tier, model_id, "B-tsc", True, STEPS,
                                MAX_COMPLETION, train_prompts, train_golds,
                                eval_prompts, eval_golds, prompt_to_gold, prompt_to_idx)
                results["arms"]["B-tsc"] = sum_b
            except Exception as e:
                import traceback
                log(f"arm B FAILED: {type(e).__name__}: {e}")
                traceback.print_exc()
                results["arms"]["B-tsc"] = {"status": "FAILED", "error": f"{type(e).__name__}: {e}"}
            del base_model, tok
            torch.cuda.empty_cache()
            # ---- verdict ----
            a = results["arms"].get("A-uniform", {})
            b = results["arms"].get("B-tsc", {})
            results["baseline_acc"] = baseline_acc
            if b.get("status") == "FAILED":
                results["verdict"] = "PARTIAL"
                results["verdict_note"] = ("Arm A (uniform) completed; arm B (TSC) failed before "
                                           "producing metrics. The uniform-vs-TSC comparison is "
                                           "untested. Resume: rerun this driver.")
            else:
                zv_a, zv_b = a.get("cum_zero_var_frac"), b.get("cum_zero_var_frac")
                acc_a, acc_b = a.get("final_eval_acc"), b.get("final_eval_acc")
                if baseline_acc is not None and acc_a is not None and acc_b is not None:
                    gain_a = (acc_a - baseline_acc) / max(a.get("train_rollouts", 1), 1)
                    gain_b = (acc_b - baseline_acc) / max(b.get("train_rollouts", 1), 1)
                else:
                    gain_a = gain_b = None
                results["accuracy_gain_per_rollout"] = {"A-uniform": gain_a, "B-tsc": gain_b}
                reduction = None
                if zv_a is not None and zv_b is not None and zv_a > 0:
                    reduction = (zv_a - zv_b) / zv_a
                results["zero_var_reduction_rel"] = reduction
                if (reduction is not None and reduction >= 0.30
                        and acc_b is not None and acc_a is not None and acc_b >= acc_a - 0.05):
                    results["verdict"] = "SUPPORTED"
                    results["verdict_note"] = (f"TSC cut the zero-variance group fraction by "
                                               f"{reduction:.0%} relative to uniform "
                                               f"({zv_b:.2f} vs {zv_a:.2f}) while holding held-out "
                                               f"accuracy ({acc_b:.2f} vs {acc_a:.2f}) at the same "
                                               f"rollout count — the paper's efficiency claim in "
                                               f"direction and scale at this short horizon.")
                elif (acc_b is not None and acc_a is not None and acc_b < acc_a - 0.10
                      and (reduction is None or reduction < 0.30)):
                    results["verdict"] = "NEGATIVE"
                    results["verdict_note"] = ("TSC finished clearly worse than uniform on accuracy "
                                               "without removing zero-variance groups under a fair test.")
                elif zv_a is not None and zv_a == 0 and zv_b == 0:
                    results["verdict"] = "INCONCLUSIVE"
                    results["verdict_note"] = ("No zero-variance groups occurred in either arm at this "
                                               "scale, so the curriculum's target phenomenon was absent "
                                               "and the claim could not be discriminated.")
                else:
                    results["verdict"] = "PARTIAL"
                    results["verdict_note"] = ("Both arms completed, but 6 steps/arm over a 60-prompt "
                                               "pool (12 prompt-observations/arm) is too short for the "
                                               "Beta posterior to separate the arms cleanly; see "
                                               "zero-variance fractions and accuracies. Resume: extend "
                                               "STEPS and rerun this driver.")
            results["resume"] = ("Both arms staged in this session. Resume/extend: rerun "
                                 "colab_thompson_grpo.py with STEPS raised; metrics CSV appends per run "
                                 "(rename /content/thompson_grpo_metrics.csv first to keep runs separate).")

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
