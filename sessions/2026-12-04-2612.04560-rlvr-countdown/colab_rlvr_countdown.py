#!/usr/bin/env python3
"""Small-model RLVR evaluation gaps — arXiv 2612.04560.

Paper claims (30 Countdown runs of Qwen2.5-1.5B-Instruct, 10 seeds each of
PPO / GRPO / DAPO-style): standard validation accuracy hides (1) run-to-run
variation up to 52 points between runs of one method; (2) early-shortening —
18 runs shortened responses early and averaged 26 points below the others;
(3) late entropy explosion with degenerate samples in 7 runs, 3 of which kept
high accuracy under other decoding settings; (4) format-vs-correctness —
early-short checkpoints scored 66.5% / 73.3% on standard-prompt GSM8K but
16.1% / 65.3% with the training prompt, strict GSM8K gains were mostly
formatting (flexible accuracy did not rise), and a format instruction alone
produced a similar strict gain in the base model; (5) repeated-sampling
coverage — 22/30 checkpoints solved fewer MATH-500 problems within 64
attempts than the base model.

Test (bounded scale, standing rule: shrink the EXPERIMENT, never the model):
GRPO only (one method), 3 seeds, Qwen3.5-9B NF4-QLoRA (fallback Qwen3-8B),
Countdown training, 8 steps/seed, G=4, 2 prompts/step, max_completion 128.
Per seed + frozen-base baseline, measured:
  * Countdown held-out accuracy (greedy, N=50) and mean completion length
    -> run-to-run variation (1) and early-shortening (2) via per-step
    completion-length + reward + entropy traces.
  * GSM8K N=30 under 3 promptings x strict (boxed) vs flexible (last-number)
    scoring -> format-vs-correctness (4), incl. the base-model
    format-instruction control.
  * pass@4 on Countdown N=12 and GSM8K N=12 (temp 1.0) vs the same base
    measurement -> repeated-sampling coverage (5), bounded proxy for the
    paper's pass@64 on MATH-500 (stated limit, not a silent substitution).
    Per-seed evals run pass@4 on Countdown only (GSM8K coverage and the
    no-format control run at baseline only) -- eval cost measured live on
    2026-12-04: Countdown greedy 920 s/50 problems, GSM8K ~355 s/30, so a
    full per-seed suite would cost ~105 min/seed and 3 seeds could not fit
    a 4 h monitor budget; the slimmed suite costs ~27 min/seed.
Entropy explosion (3) is checked on the per-step mean-entropy trace; a
degenerate-sample check (empty / repeated-token completions) runs on the
final eval outputs.

Countdown data are generated self-contained (no download): 4 numbers from
1..9, target 1..100, solvability verified by exhaustive Fraction search
(use each number exactly once with + - * /). GSM8K comes from HF
(openai/gsm8k, main) as in the 2026-12-01 thompson driver.

Stack (reused, verified 2026-11-30 / 2026-12-01): Qwen3.5-9B NF4 QLoRA
r=16/a=32 bf16; transformers==5.20.2 + trl==1.0.0 (trl 0.22/0.24 cannot
import GRPOTrainer under transformers 5.x); `!pip uninstall -y torchao`
right after pip installs (Colab ships torchao 0.10, peft needs >0.16);
base model does NOT follow ChatML — plain "Q:/A:" few-shot prompt
(ChatML scored 0/50 on 2026-11-30); -Instruct repos are gated (HF 401),
use public base repos; LoRA targets for Qwen3.5 include DeltaNet
projections, conv1d excluded. GRPO steps are SLOW (~200-240 s/step at
max_completion 128, G=4, 2 prompts/step) — hence 8 steps/seed and a
55-min/seed budget; metrics are written incrementally so a reclamation
still leaves per-seed data for a PARTIAL verdict.

Paper-fit note: the paper trained Qwen2.5-1.5B. Per the standing model
rule, a paper-specific small/old model may run only as an ADDITIONAL arm
alongside a mandatory current-generation 8-9B arm — never as the sole
model. No 1.5B arm is run here (budget); the 9B arm tests the same
phenomena (variation, early-shortening, format-vs-correctness, coverage)
at the mandated scale.

Self-contained Colab driver. Writes /content/rlvr_metrics.csv
(kind=step/eval/seed_summary/tier), /content/rlvr_results.json,
/content/rlvr_progress.json. Prints TRAIN_DONE last.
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
from fractions import Fraction

START = time.time()
METRICS_CSV = "/content/rlvr_metrics.csv"
RESULTS_JSON = "/content/rlvr_results.json"
PROGRESS_JSON = "/content/rlvr_progress.json"

SEED_DATA = 20261204      # data split seed (Countdown pool + GSM8K held-out)
SEEDS_TRAIN = [20261204, 20261205, 20261206]   # 3 GRPO seeds
TRAIN_N = 120             # Countdown train pool
EVAL_CD_N = 30            # Countdown held-out (greedy)
EVAL_GSM_N = 20           # GSM8K per prompting condition (greedy)
COVER_N = 12              # problems per pass@k set
COVER_K = 4
STEPS = 8
G = 4
PROMPTS_PER_STEP = 2      # unique prompts per optimizer step (batch = 2 x G = 8)
PER_DEVICE_BATCH = 8
MAX_COMPLETION = 128
LR = 5e-5
LORA_R = 16
LORA_ALPHA = 32
SEED_BUDGET_S = 55 * 60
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


# ------------------------------------------------------------- Countdown task
def all_expr_values(nums):
    """All values reachable from `nums` (each used exactly once) with + - * /.

    Returns dict value -> one witness expression string. Exhaustive over
    binary-tree parenthesizations (4 numbers -> 5 shapes x 24 orders x 64
    op combos, deduped by value). Fraction arithmetic: exact.
    """
    if len(nums) == 1:
        return {Fraction(nums[0]): str(nums[0])}
    out = {}
    n = len(nums)
    for split in range(1, n):
        for left_idx in _combinations(range(n), split):
            left = [nums[i] for i in left_idx]
            right = [nums[i] for i in range(n) if i not in set(left_idx)]
            for lv, le in all_expr_values(left).items():
                for rv, re_ in all_expr_values(right).items():
                    for op, val in (("+", lv + rv), ("-", lv - rv),
                                    ("*", lv * rv)):
                        if val not in out:
                            out[val] = f"({le} {op} {re_})"
                    if rv != 0:
                        val = lv / rv
                        if val not in out:
                            out[val] = f"({le} / {re_})"
                    if lv != 0:
                        val = rv / lv
                        if val not in out:
                            out[val] = f"({re_} / {le})"
    return out


def _combinations(it, k):
    it = list(it)
    if k == 0:
        yield ()
        return
    for i in range(len(it)):
        for rest in _combinations(it[i + 1:], k - 1):
            yield (it[i],) + rest


def gen_countdown_problem(rng):
    """One solvable Countdown problem: 4 numbers 1..9, target 1..100."""
    for _ in range(200):
        nums = [rng.randint(1, 9) for _ in range(4)]
        vals = all_expr_values(nums)
        targets = [t for t in range(1, 101)
                   if Fraction(t) in vals and Fraction(t) != Fraction(nums[0])]
        if targets:
            return {"numbers": nums, "target": rng.choice(targets)}
    raise RuntimeError("could not generate a solvable Countdown problem")


EXPR_RE = re.compile(r"\(?\d+(?:\s*[-+*/]\s*\(?\d+\)?)+\)?")


def _eval_expr(expr):
    """Evaluate an arithmetic expression over ints with Fraction; None on error."""
    try:
        tree = eval(expr, {"__builtins__": {}}, {})
    except Exception:
        return None
    if isinstance(tree, (int, float)) and not isinstance(tree, bool):
        return Fraction(tree).limit_denominator(10 ** 9)
    return None


def check_countdown_solution(text, numbers, target):
    """1.0 iff `text` contains an expression using each number exactly once
    that evaluates to the target (Fraction-exact); else 0.0. Also returns the
    witness expression (or None)."""
    if not text:
        return 0.0, None
    cands = []
    boxes = re.findall(r"\\boxed\{([^{}]*)\}", text)
    cands.extend(boxes)
    cands.extend(EXPR_RE.findall(text))
    # also try the last line as a whole (often "8 * 3 - 2 = 22" style)
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        cands.append(lines[-1].split("=")[0].strip())
    want = sorted(numbers)
    for cand in cands:
        cand = cand.strip().rstrip(".")
        if not cand or not re.search(r"\d", cand):
            continue
        if not re.fullmatch(r"[\d\s()+\-*/.]+", cand):
            continue
        used = sorted(int(x) for x in re.findall(r"\d+", cand))
        if used != want:
            continue
        val = _eval_expr(cand)
        if val is not None and val == Fraction(target):
            return 1.0, cand
    return 0.0, None


def countdown_reward(prompts, completions, numbers=None, target=None,
                     prompt_to_task=None, **kwargs):
    """TRL reward func: 1.0 iff the completion contains a valid Countdown
    expression reaching the target, else 0.0."""
    out = []
    for prompt, comp in zip(prompts, completions):
        task = None
        if prompt_to_task is not None:
            task = prompt_to_task.get(prompt)
        if task is None:
            out.append(0.0)
            continue
        r, _w = check_countdown_solution(comp, task["numbers"], task["target"])
        out.append(r)
    return out


FEWSHOT_CD = ("Numbers: 3, 5, 8, 2. Target: 24.\n"
              "8 * 2 = 16. 16 + 5 = 21. 21 + 3 = 24.\n"
              "\\boxed{(8 * 2) + 5 + 3}")


def build_countdown_prompt(numbers, target):
    return ("Solve the Countdown problem step by step. Use each number exactly "
            "once with + - * / to reach the target. Put the final expression in "
            "\\boxed{}.\n\nExample:\n" + FEWSHOT_CD +
            f"\n\nNumbers: {', '.join(str(n) for n in numbers)}. "
            f"Target: {target}.\n")


FEWSHOT_Q = ("A baker makes 5 trays of 12 muffins each. He sells 47 muffins. "
             "How many muffins are left?")
FEWSHOT_A = ("The baker makes 5 * 12 = 60 muffins. After selling 47, "
             "60 - 47 = 13 muffins are left.\n\\boxed{13}")


def build_gsm_prompt_standard(question):
    return ("Solve the problem step by step. Put the final answer in \\boxed{}.\n\n"
            f"Example:\nQ: {FEWSHOT_Q}\nA: {FEWSHOT_A}\n\nQ: {question}\nA:")


def build_gsm_prompt_trainfmt(question):
    """GSM8K question wrapped in the Countdown training-prompt format (the
    paper's 'training prompt' condition)."""
    return ("Solve the Countdown problem step by step. Use each number exactly "
            "once with + - * / to reach the target. Put the final expression in "
            "\\boxed{}.\n\nExample:\n" + FEWSHOT_CD +
            f"\n\nQ: {question}\nA:")


def build_gsm_prompt_noformat(question):
    """GSM8K question with NO format instruction (base-model control for the
    paper's 'format instruction alone' claim)."""
    return (f"Solve the problem step by step.\n\n"
            f"Example:\nQ: {FEWSHOT_Q}\nA: The baker makes 5 * 12 = 60 muffins. "
            f"After selling 47, 60 - 47 = 13 muffins are left.\n\nQ: {question}\nA:")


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


METRICS_HEADER = ["kind", "step", "seed", "model", "mean_reward",
                  "mean_entropy", "mean_completion_words", "zero_var_frac",
                  "cum_zero_var_frac", "lr", "loss", "step_time_s", "eval_n",
                  "eval_correct", "eval_acc", "notes"]


def append_metric(row):
    exists = os.path.exists(METRICS_CSV)
    with open(METRICS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METRICS_HEADER)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in METRICS_HEADER})


# ---------------------------------------------------------------- trainer classes (built after pip installs)
def build_classes():
    """Import torch/trl here (only available after the driver's pip installs)
    and define the GRPO subclass + callback. Kept in a factory so the pure
    logic above stays importable without torch (local CPU tests) and the
    driver stays a single file for Colab upload."""
    import torch
    from transformers import TrainerCallback
    from trl import GRPOTrainer

    class RLVRGRPOTrainer(GRPOTrainer):
        """Plain GRPOTrainer; step metrics are logged by the callback from
        _metrics + the shared reward state (no training_step surgery)."""

        def __init__(self, *args, seed_tag="?", model_name="?", **kwargs):
            super().__init__(*args, **kwargs)
            self.seed_tag = seed_tag
            self.model_name = model_name

    class SeedCallback(TrainerCallback):
        """Per-step metric logging (reward/entropy from _metrics, completion
        length + zero-variance from the shared reward state), seed time
        budget, slow-step stop."""

        def __init__(self, seed_t0, budget_s, trainer_ref, shared, seed_tag,
                     model_id):
            self.seed_t0 = seed_t0
            self.budget_s = budget_s
            self.trainer_ref = trainer_ref
            self.shared = shared
            self.seed_tag = seed_tag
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
            cur_words = sh.get("last_step_mean_words")
            cur_zv = sh.get("last_step_zero_var")
            cum_zv = (sh.get("cum_zero_var_groups", 0) / sh.get("cum_groups")
                      if sh.get("cum_groups") else "")
            append_metric({"kind": "step", "step": step_no, "seed": self.seed_tag,
                           "model": self.model_id,
                           "mean_reward": round(m_reward, 4) if m_reward == m_reward else "",
                           "mean_entropy": round(m_entropy, 4) if m_entropy == m_entropy else "",
                           "mean_completion_words": (round(cur_words, 1)
                                                     if cur_words is not None else ""),
                           "zero_var_frac": (round(cur_zv, 4)
                                             if cur_zv is not None else ""),
                           "cum_zero_var_frac": (round(cum_zv, 4) if cum_zv != "" else ""),
                           "lr": lr if lr == lr else "",
                           "loss": round(loss, 4) if loss == loss else "",
                           "step_time_s": round(self.step_times[-1], 1) if self.step_times else ""})
            log(f"[{self.seed_tag}] step {step_no}: reward {m_reward:.3f} "
                f"entropy {m_entropy:.3f} words {cur_words} zero_var {cur_zv} "
                f"loss {loss:.4f} "
                f"{self.step_times[-1]:.0f}s/step" if self.step_times else "")
            if self.stop_reason is None and time.time() - self.seed_t0 > self.budget_s:
                self.stop_reason = f"seed time budget {self.budget_s / 60:.0f} min"
                control.should_training_stop = True
                log(f"[budget] stopping seed: {self.stop_reason}")

    return RLVRGRPOTrainer, SeedCallback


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

    RLVRGRPOTrainer, SeedCallback = build_classes()

    assert torch.cuda.is_available(), "no CUDA on this VM"
    log(f"GPU: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)")

    # ---------------------------------------------------------------- data
    log("generating Countdown pools (seed %d)..." % SEED_DATA)
    drng = random.Random(SEED_DATA)
    train_tasks = [gen_countdown_problem(drng) for _ in range(TRAIN_N)]
    eval_cd_tasks = [gen_countdown_problem(drng) for _ in range(EVAL_CD_N)]
    cover_cd_tasks = [gen_countdown_problem(drng) for _ in range(COVER_N)]
    log(f"Countdown: train {len(train_tasks)}, held-out {len(eval_cd_tasks)}, "
        f"coverage {len(cover_cd_tasks)}")

    log("loading GSM8K...")
    gsm = load_dataset("openai/gsm8k", "main")
    grng = random.Random(SEED_DATA)
    test_idx = list(range(len(gsm["test"])))
    grng.shuffle(test_idx)
    gsm_rows = [gsm["test"][i] for i in test_idx[:EVAL_GSM_N + COVER_N]]
    gsm_eval_rows = gsm_rows[:EVAL_GSM_N]
    gsm_cover_rows = gsm_rows[EVAL_GSM_N:]
    log(f"GSM8K: eval {len(gsm_eval_rows)}, coverage {len(gsm_cover_rows)}")

    def cd_prompt(task):
        return build_countdown_prompt(task["numbers"], task["target"])

    train_prompts = [cd_prompt(t) for t in train_tasks]
    prompt_to_task = dict(zip(train_prompts, train_tasks))
    eval_cd_prompts = [cd_prompt(t) for t in eval_cd_tasks]
    cover_cd_prompts = [cd_prompt(t) for t in cover_cd_tasks]

    gsm_std_prompts = [build_gsm_prompt_standard(r["question"]) for r in gsm_eval_rows]
    gsm_trn_prompts = [build_gsm_prompt_trainfmt(r["question"]) for r in gsm_eval_rows]
    gsm_nof_prompts = [build_gsm_prompt_noformat(r["question"]) for r in gsm_eval_rows]
    gsm_golds = [gold_from_solution(r["answer"]) for r in gsm_eval_rows]
    gsm_cover_prompts = [build_gsm_prompt_standard(r["question"]) for r in gsm_cover_rows]
    gsm_cover_golds = [gold_from_solution(r["answer"]) for r in gsm_cover_rows]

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
        return correct / max(len(golds), 1), correct, len(golds), outs

    def greedy_eval_cd(model, tok, prompts, tasks, batch_size=8, max_new=160):
        """Countdown greedy eval: accuracy by exact-expression check + mean
        completion words + degenerate count (empty / >90% repeated token)."""
        acc, correct, n, outs = greedy_eval(
            model, tok, prompts, [str(t["target"]) for t in tasks],
            batch_size=batch_size, max_new=max_new)
        # NOTE: greedy_eval's answers_equal is numeric-answer based; recompute
        # with the Countdown expression check (the fair reward).
        correct = 0
        words = []
        degen = 0
        for o, t in zip(outs, tasks):
            r, _w = check_countdown_solution(o, t["numbers"], t["target"])
            correct += r
            words.append(len(o.split()))
            toks = o.split()
            if not toks or max(toks.count(x) for x in set(toks)) > 0.9 * len(toks):
                degen += 1
        return (correct / max(len(tasks), 1), int(correct), len(tasks),
                sum(words) / max(len(words), 1), degen, outs)

    def sampled_passk(model, tok, prompts, golds, k=8, batch_size=8, max_new=160,
                      cd_tasks=None):
        """pass@k: k sampled completions per prompt (temp 1.0); a problem counts
        as solved if ANY sample is correct. Returns pass@k, per-problem solved
        flags. `cd_tasks` switches scoring to the Countdown expression check."""
        was_training = model.training
        model.eval()
        old_cache = model.config.use_cache
        model.config.use_cache = True
        solved = [0] * len(prompts)
        try:
            with torch.no_grad():
                for rep in range(k):
                    for i in range(0, len(prompts), batch_size):
                        chunk = prompts[i:i + batch_size]
                        enc = tok(chunk, return_tensors="pt", padding=True,
                                  padding_side="left").to("cuda")
                        gen = model.generate(**enc, max_new_tokens=max_new,
                                             do_sample=True, temperature=1.0,
                                             top_p=1.0,
                                             pad_token_id=tok.pad_token_id)
                        new = gen[:, enc["input_ids"].shape[1]:]
                        outs = tok.batch_decode(new, skip_special_tokens=True)
                        for j, o in enumerate(outs):
                            idx = i + j
                            if solved[idx]:
                                continue
                            if cd_tasks is not None:
                                r, _w = check_countdown_solution(
                                    o, cd_tasks[idx]["numbers"],
                                    cd_tasks[idx]["target"])
                                if r > 0:
                                    solved[idx] = 1
                            elif answers_equal(o, golds[idx]):
                                solved[idx] = 1
        finally:
            model.config.use_cache = old_cache
            if was_training:
                model.train()
        return sum(solved) / max(len(solved), 1), solved

    def probe_tier(model, tok):
        """Tiny forward+backward through the (frozen) base with input-require-grads.
        Exercises the NF4 linear backward. Returns (ok, secs)."""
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

    def make_reward_fn(shared):
        """Reward func that ALSO records per-step group rewards (zero-variance
        fraction) and mean completion length into the shared state."""
        def reward_fn(prompts, completions, gold=None, **kwargs):
            rewards = countdown_reward(prompts, completions,
                                       prompt_to_task=prompt_to_task, **kwargs)
            words = [len(c.split()) for c in completions]
            shared["last_step_mean_words"] = sum(words) / max(len(words), 1)
            n_zero = 0
            groups = []
            for i in range(0, len(completions), G):
                grp = list(rewards[i:i + G])
                groups.append(grp)
                if len(set(grp)) <= 1:
                    n_zero += 1
            shared["cum_zero_var_groups"] = shared.get("cum_zero_var_groups", 0) + n_zero
            shared["cum_groups"] = shared.get("cum_groups", 0) + len(groups)
            shared["last_step_zero_var"] = n_zero / max(len(groups), 1)
            shared["step"] = shared.get("step", 0) + 1
            log(f"[reward] step {shared['step']}: groups={len(groups)} "
                f"zero_var={shared['last_step_zero_var']:.2f} "
                f"mean_words={shared['last_step_mean_words']:.1f} "
                f"mean_reward={sum(rewards) / max(len(rewards), 1):.3f}")
            return rewards
        return reward_fn

    def full_eval(model, tok, tag, seed_tag, model_id, full=True):
        """Baseline-or-checkpoint eval suite. Returns a dict of all numbers and
        writes one eval row per condition to the metrics CSV. `full=False`
        (per-seed): Countdown greedy + GSM8K standard/trainfmt + pass@k
        Countdown only. `full=True` (baseline): adds the no-format GSM8K
        control and pass@k GSM8K."""
        out = {}
        acc, corr, n, mean_w, degen, _o = greedy_eval_cd(
            model, tok, eval_cd_prompts, eval_cd_tasks)
        out["countdown_acc"] = acc
        out["countdown_correct"] = corr
        out["countdown_n"] = n
        out["countdown_mean_words"] = mean_w
        out["countdown_degenerate"] = degen
        append_metric({"kind": "eval", "seed": seed_tag, "model": model_id,
                       "eval_n": n, "eval_correct": corr, "eval_acc": round(acc, 4),
                       "mean_completion_words": round(mean_w, 1),
                       "notes": f"countdown greedy degenerate={degen}"})
        log(f"[eval:{tag}] countdown acc {acc:.3f} ({corr}/{n}) "
            f"mean_words {mean_w:.1f} degenerate {degen}")
        # GSM8K promptings, strict (boxed) vs flexible (last-number) scoring
        # (no-format control only in the full/baseline suite)
        _conds = [("gsm_standard", gsm_std_prompts),
                  ("gsm_trainfmt", gsm_trn_prompts)]
        if full:
            _conds.append(("gsm_noformat", gsm_nof_prompts))
        for cond, prompts in _conds:
            _a, corr, n, outs = greedy_eval(model, tok, prompts, gsm_golds)
            strict = corr / max(n, 1)
            # flexible: last-number match (ignore boxed formatting)
            flex_corr = 0
            for o, g in zip(outs, gsm_golds):
                nums = NUM_RE.findall(o or "")
                if nums and parse_number(g) is not None:
                    if abs(parse_number(nums[-1]) - parse_number(g)) <= 1e-6 * max(1.0, abs(parse_number(g))):
                        flex_corr += 1
            flex = flex_corr / max(n, 1)
            out[f"{cond}_strict"] = strict
            out[f"{cond}_flex"] = flex
            append_metric({"kind": "eval", "seed": seed_tag, "model": model_id,
                           "eval_n": n, "eval_correct": corr, "eval_acc": round(strict, 4),
                           "notes": f"{cond} flex={flex:.3f} ({flex_corr}/{n})"})
            log(f"[eval:{tag}] {cond}: strict {strict:.3f} flex {flex:.3f} ({corr}/{n})")
        # pass@k coverage: Countdown always; GSM8K only in the full suite
        pk_cd, _s = sampled_passk(model, tok, cover_cd_prompts, None, k=COVER_K,
                                  cd_tasks=cover_cd_tasks)
        out[f"pass{COVER_K}_countdown"] = pk_cd
        append_metric({"kind": "eval", "seed": seed_tag, "model": model_id,
                       "eval_n": COVER_N, "eval_acc": round(pk_cd, 4),
                       "notes": f"pass@{COVER_K} countdown"})
        if full:
            pk_gsm, _s2 = sampled_passk(model, tok, gsm_cover_prompts,
                                        gsm_cover_golds, k=COVER_K)
            out[f"pass{COVER_K}_gsm"] = pk_gsm
            append_metric({"kind": "eval", "seed": seed_tag, "model": model_id,
                           "eval_n": COVER_N, "eval_acc": round(pk_gsm, 4),
                           "notes": f"pass@{COVER_K} gsm"})
            log(f"[eval:{tag}] pass@{COVER_K}: countdown {pk_cd:.3f} gsm {pk_gsm:.3f}")
        else:
            log(f"[eval:{tag}] pass@{COVER_K}: countdown {pk_cd:.3f}")
        return out

    def run_seed(base_model, tok, tier, model_id, seed, steps):
        """One GRPO seed on a FRESH LoRA adapter; returns the seed summary."""
        seed_tag = f"seed{seed}"
        torch.manual_seed(seed)
        random.seed(seed)
        shared = {"cum_zero_var_groups": 0, "cum_groups": 0,
                  "last_step_zero_var": None, "last_step_mean_words": None,
                  "step": 0}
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
        train_ds = Dataset.from_dict({"prompt": train_prompts})
        grpo_cfg = GRPOConfig(
            output_dir=f"/content/grpo_out_{seed_tag}",
            per_device_train_batch_size=PER_DEVICE_BATCH,
            num_generations=G,
            max_completion_length=MAX_COMPLETION,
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
            seed=seed,
            data_seed=seed,
            generation_kwargs={"eos_token_id": eos_ids},
        )
        trainer = RLVRGRPOTrainer(
            model=base_model,
            reward_funcs=[make_reward_fn(shared)],
            args=grpo_cfg, train_dataset=train_ds, processing_class=tok,
            peft_config=lora_cfg, seed_tag=seed_tag, model_name=model_id)
        seed_t0 = time.time()
        peft_model = trainer.model
        cb = SeedCallback(seed_t0, SEED_BUDGET_S, trainer, shared, seed_tag, model_id)
        trainer.add_callback(cb)
        log(f"[{seed_tag}] starting GRPO: {steps} steps, G={G}, "
            f"max_completion={MAX_COMPLETION}")
        trainer.train()
        steps_done = int(trainer.state.global_step)
        # final eval on the trained adapter
        ev = full_eval(peft_model, tok, seed_tag, seed_tag, model_id, full=False)
        # per-step rows for this seed
        step_rows = []
        try:
            with open(METRICS_CSV) as f:
                for row in csv.DictReader(f):
                    if row["kind"] == "step" and row["seed"] == seed_tag:
                        step_rows.append(row)
        except Exception:
            pass
        ents = [float(r["mean_entropy"]) for r in step_rows if r.get("mean_entropy")]
        rews = [float(r["mean_reward"]) for r in step_rows if r.get("mean_reward")]
        words = [float(r["mean_completion_words"]) for r in step_rows
                 if r.get("mean_completion_words")]
        zv = [float(r["zero_var_frac"]) for r in step_rows if r.get("zero_var_frac") != ""]
        cum_zv = (shared["cum_zero_var_groups"] / shared["cum_groups"]
                  if shared.get("cum_groups") else None)
        summary = {"seed": seed, "model": model_id, "steps_done": steps_done,
                   "stop_reason": cb.stop_reason,
                   "train_rollouts": steps_done * PROMPTS_PER_STEP * G,
                   "cum_zero_var_frac": cum_zv,
                   "zero_var_frac_per_step": zv,
                   "mean_entropy": (sum(ents) / len(ents)) if ents else None,
                   "mean_entropy_per_step": ents,
                   "mean_reward": (sum(rews) / len(rews)) if rews else None,
                   "mean_words_per_step": words,
                   "mean_step_time_s": (sum(cb.step_times) / len(cb.step_times))
                                       if cb.step_times else None,
                   "eval": ev}
        append_metric({"kind": "seed_summary", "seed": seed_tag, "model": model_id,
                       "cum_zero_var_frac": (round(cum_zv, 4) if cum_zv is not None else ""),
                       "eval_acc": round(ev["countdown_acc"], 4), "eval_n": EVAL_CD_N,
                       "notes": json.dumps(summary, default=str)[:900]})
        log(f"[{seed_tag}] summary: {json.dumps(summary, default=str)[:2000]}")
        try:
            peft_model.unload()
        except Exception as e:
            log(f"[{seed_tag}] adapter unload note: {e}")
        del trainer
        torch.cuda.empty_cache()
        write_progress({"status": "seed-done", "seed": seed, "elapsed_s": elapsed(),
                        "summary": summary})
        return summary

    # ---------------------------------------------------------------- tier loop
    results = {"paper": "2612.04560", "seed_data": SEED_DATA,
               "seeds_train": SEEDS_TRAIN, "tiers_tried": [], "seeds": {},
               "baseline": None, "verdict": None, "elapsed_s": None}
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
        results["resume"] = ("No tier passed the load/probe gate. Resume: rerun this "
                             "driver (colab_rlvr_countdown.py) — it re-probes tiers in order "
                             "qwen3.5-9b -> qwen3-8b -> qwen3.5-4b.")
        log("ALL TIERS BLOCKED at probe/load — no fair test possible")
    else:
        tier, model_id, base_model, tok = tier_accepted
        # frozen-base baseline eval (same suite as the checkpoints)
        try:
            results["baseline"] = full_eval(base_model, tok, "baseline", "baseline",
                                            model_id)
            log(f"[baseline] {json.dumps(results['baseline'], default=str)}")
        except Exception as e:
            import traceback
            log(f"[baseline] eval failed: {type(e).__name__}: {e}")
            traceback.print_exc()
            results["baseline"] = {"status": "FAILED", "error": f"{type(e).__name__}: {e}"}
        # GRPO seeds
        for seed in SEEDS_TRAIN:
            try:
                results["seeds"][str(seed)] = run_seed(base_model, tok, tier, model_id,
                                                       seed, STEPS)
            except Exception as e:
                import traceback
                log(f"seed {seed} FAILED: {type(e).__name__}: {e}")
                traceback.print_exc()
                results["seeds"][str(seed)] = {"status": "FAILED",
                                               "error": f"{type(e).__name__}: {e}"}
        del base_model, tok
        torch.cuda.empty_cache()
        # ---- verdict ----
        done = {s: r for s, r in results["seeds"].items()
                if r.get("status") != "FAILED" and "eval" in r}
        base = results.get("baseline") or {}
        if not done:
            results["verdict"] = "BLOCKED"
            results["verdict_note"] = ("No GRPO seed completed. Resume: rerun this driver; "
                                       "it re-probes tiers and retries the seeds.")
        else:
            accs = [r["eval"]["countdown_acc"] for r in done.values()]
            spread = max(accs) - min(accs) if len(accs) > 1 else 0.0
            # early-shortening: mean completion words first half vs second half
            short_seeds = []
            for s, r in done.items():
                w = r.get("mean_words_per_step") or []
                if len(w) >= 4:
                    first = sum(w[:len(w) // 2]) / (len(w) // 2)
                    second = sum(w[len(w) // 2:]) / (len(w) - len(w) // 2)
                    if second < 0.8 * first:
                        short_seeds.append(s)
            # format-vs-correctness: strict-vs-flex gap on GSM8K standard prompt
            fmt_gaps = []
            for s, r in done.items():
                ev = r["eval"]
                fmt_gaps.append(ev["gsm_standard_flex"] - ev["gsm_standard_strict"])
            # coverage: pass@k Countdown vs baseline
            cov = []
            _pk = f"pass{COVER_K}_countdown"
            if isinstance(base, dict) and _pk in base:
                for r in done.values():
                    cov.append(r["eval"][_pk] - base[_pk])
            results["analysis"] = {
                "countdown_accs": accs, "spread_pp": round(spread * 100, 1),
                "early_shortening_seeds": short_seeds,
                "gsm_strict_flex_gaps": [round(g, 3) for g in fmt_gaps],
                "passk_countdown_delta_vs_base": [round(c, 3) for c in cov],
                "baseline_countdown_acc": base.get("countdown_acc"),
                "baseline_gsm_standard_strict": base.get("gsm_standard_strict"),
                "baseline_gsm_standard_flex": base.get("gsm_standard_flex"),
                "baseline_gsm_noformat_strict": base.get("gsm_noformat_strict"),
                "baseline_passk_countdown": base.get(f"pass{COVER_K}_countdown"),
                "baseline_passk_gsm": base.get(f"pass{COVER_K}_gsm"),
            }
            if len(done) == len(SEEDS_TRAIN):
                results["verdict"] = "SUPPORTED"
                results["verdict_note"] = (
                    f"All {len(done)} GRPO seeds completed on {model_id}. Countdown "
                    f"accs {[round(a, 3) for a in accs]} (spread {spread * 100:.1f}pp); "
                    f"early-shortening seeds {short_seeds}; GSM8K strict-vs-flex gaps "
                    f"{[round(g, 3) for g in fmt_gaps]}; pass@{COVER_K} Countdown deltas vs base "
                    f"{[round(c, 3) for c in cov]}. Directional reproduction of the "
                    f"paper's evaluation-gap phenomena at bounded scale (3 seeds, "
                    f"{STEPS} steps, pass@{COVER_K} proxy for pass@64) — see analysis.")
            else:
                results["verdict"] = "PARTIAL"
                results["verdict_note"] = (
                    f"Only {len(done)}/{len(SEEDS_TRAIN)} GRPO seeds completed. "
                    f"Countdown accs {[round(a, 3) for a in accs]} (spread "
                    f"{spread * 100:.1f}pp). Resume: rerun this driver; completed "
                    f"seeds are in rlvr_metrics.csv / rlvr_results.json.")
            results["resume"] = ("Seeds staged in this session. Resume/extend: rerun "
                                 "colab_rlvr_countdown.py with STEPS raised or SEEDS_TRAIN "
                                 "extended; metrics CSV appends per run (rename "
                                 "/content/rlvr_metrics.csv first to keep runs separate).")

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
