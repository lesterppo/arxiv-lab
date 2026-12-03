#!/usr/bin/env python3
"""What Predicts Forgetting in LoRA Fine-Tuning Across Optimizers — arXiv 2612.02912
(training track, 2026-12-03).

Core claim tested: which property of a fine-tuning update determines how much
a language model forgets? The paper's answer: NOT the KL divergence from the
base model on the new task, NOT weight distance — the predictor that transfers
across optimizers is the K-FAC form of the Fisher-weighted update size on
general text, tr(dW^T G dW Sigma), combining the second moment Sigma of each
layer's inputs with the second moment G of the loss gradient at its outputs.
It predicts held-out optimizers with R^2 0.55-0.79; KL and weight distance fit
in-sample but predict held-out optimizers no better than a constant (R^2<=0.11):
at equal KL, optimizers whose updates differ in shape from AdamW's forget
20-80% more. Its gradient-free special case G=I, ||dW||_Sigma^2 = E_x||dW x||^2,
does as well when only attention projections are adapted (R^2 0.67-0.77) but
not when the MLP is adapted (0.22). Causal test: removing from every update
the principal subspace of general-text inputs reduces forgetting ninefold at
unchanged task accuracy and unchanged KL, whereas removing a random or
least-energy subspace of the same dimension does not.

Test design (one Colab T4, Qwen3.5-9B NF4 QLoRA r=16/alpha=32 unless the tier
falls back to Qwen3-8B; GSM8K SFT; LoRA on ALL linear layers, matching the
paper's "LoRA on all linear layers" setting):
- 3 optimizers x 2 LRs = 6 arms, 24 steps each, batch 2, seq 256, TRAIN_N=200.
  AdamW {1e-4, 2e-4}, SGD(momentum 0.9) {0.02, 0.05}, Adafactor {5e-4, 1e-3}.
  A 4-step probe per (optimizer, lr) first; an arm whose probe loss is NaN or
  rises vs its first step is skipped and recorded.
- Forgetting per arm: mean per-token NLL on a fixed 100-passage WikiText-2
  test set (seq 256) before (fresh adapter = base) vs after fine-tuning.
  Forgetting = dNLL (increase = forgetting).
- Predictors per arm, all computed on the same fixed general-text sample
  (32 passages, seq 128) and the same GSM8K sample (32 train prompts):
  (a) KL(base||tuned) on the new task (GSM8K completion tokens);
  (b) weight distance ||dW||_F summed over LoRA matrices (dW = B@A);
  (c) K-FAC tr(dW^T G dW Sigma) estimated WITHOUT forming Sigma/G:
      tr(dW^T G dW Sigma) = E_{x,g}[(g^T dW x)^2] under the K-FAC
      independence of layer inputs x and output-gradients g, accumulated
      per-token from forward/backward hooks on every adapted linear;
  (d) gradient-free ||dW||_Sigma^2 = E_x||dW x||^2 from the same hooks.
- Leave-one-optimizer-out: fit forgetting as a monotone (isotonic) function of
  each candidate on the other two optimizers' arms (4 points), predict the
  held-out optimizer's arms (2 points); report R^2 per candidate + Spearman
  rank correlation across all 6 arms. Honest note: with 3 optimizers the LOO
  test has 4 fit points / 2 predicted points — thin, so Spearman across all
  arms is the primary discrimination statistic and LOO is secondary.
- Causal test on the AdamW 2e-4 arm (first AdamW arm if it is skipped):
  for 6 sampled layers x all 7 targets, take the top-16 right singular
  vectors V of the general-text input matrix X (512 tokens/layer-target),
  replace A with A(I - V V^T) (i.e. dW' = dW (I - V V^T)), and re-eval
  forgetting + GSM8K acc + KL. Random-subspace control (random orthonormal
  V, same dim) alongside. Paper: principal-subspace removal cuts forgetting
  ~9x at unchanged task acc and KL; random removal does not.

Scale shrink (standing rule: shrink the EXPERIMENT, never the model):
24 steps/arm, batch 2, seq 256, TRAIN_N=200, EVAL_N=50 greedy, FORGET_N=100,
PRED_N=32. Stack (proven 2026-12-01/02): transformers==5.20.2, peft==0.22.0,
`pip uninstall -y torchao` right after pip installs; plain "Q:/A:" few-shot
prompt (base model does NOT follow ChatML). PYTORCH_CUDA_ALLOC_CONF=
expandable_segments:True (the 2026-12-02 Qwen3.5-9B OOM was batch 4 / seq 512;
this driver runs batch 2 / seq 256 with gradient checkpointing).

Self-contained Colab driver. Writes /content/forget_metrics.csv,
/content/forget_results.json, /content/forget_progress.json. Prints TRAIN_DONE last.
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
METRICS_CSV = "/content/forget_metrics.csv"
RESULTS_JSON = "/content/forget_results.json"
PROGRESS_JSON = "/content/forget_progress.json"

SEED_DATA = 20261130      # same held-out split family as 2026-11-30/12-01/02
SEED_TRAIN = 20261203
TRAIN_N = 200
EVAL_N = 50
SFT_STEPS = 24
PROBE_STEPS = 4
PER_DEVICE_BATCH = 2
MAX_LEN = 256
LORA_R = 16
LORA_ALPHA = 32
FORGET_N = 100            # WikiText-2 passages for the forgetting NLL
PRED_N = 32               # general-text examples for predictor hooks
KL_N = 32                 # GSM8K prompts for the KL predictor
CAUSAL_LAYERS = [0, 7, 14, 21, 28, 35]
CAUSAL_K = 16             # top-k principal input directions removed
CAUSAL_TOKENS = 512       # tokens per layer-target for the causal SVD
ARM_BUDGET_S = 30 * 60

OPTIMIZERS = [
    ("adamw", [1e-4, 2e-4]),
    ("sgd", [0.02, 0.05]),
    ("adafactor", [5e-4, 1e-3]),
]

# ---------------------------------------------------------------- pure logic (no torch)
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
    if text is None:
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


def completion_from_solution(solution):
    gold = gold_from_solution(solution)
    if "####" in solution:
        reasoning = solution.split("####")[0].strip()
    else:
        reasoning = str(solution).strip()
    return reasoning + "\n\\boxed{" + gold + "}"


FEWSHOT_Q = "A baker makes 5 trays of 12 muffins each. He sells 47 muffins. How many muffins are left?"
FEWSHOT_A = "The baker makes 5 * 12 = 60 muffins. After selling 47, 60 - 47 = 13 muffins are left.\n\\boxed{13}"


def build_prompt_text(question, tok=None):
    return ("Solve the problem step by step. Put the final answer in \\boxed{}.\n\n"
            f"Example:\nQ: {FEWSHOT_Q}\nA: {FEWSHOT_A}\n\nQ: {question}\nA:")


def load_wikitext(n):
    """WikiText-2 test passages. datasets>=4.x rejects the bare 'wikitext'
    repo id, so try the namespaced repo first, then the upstream S3 zip."""
    try:
        from datasets import load_dataset as _lds
        wiki = _lds("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        texts = [t for t in wiki["text"] if len(t.strip()) > 200][:n]
        if len(texts) >= n // 2:
            log(f"wikitext via Salesforce/wikitext: {len(texts)} passages")
            return texts
        log(f"wikitext via datasets too short ({len(texts)}); falling back to S3")
    except Exception as e:
        log(f"wikitext via datasets failed ({type(e).__name__}: {e}); falling back to S3")
    import urllib.request
    import zipfile
    import io
    url = "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-raw-v1.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "arxiv-read-and-test/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    z = zipfile.ZipFile(io.BytesIO(data))
    raw = z.read("wikitext-2-raw/wiki.test.raw").decode("utf-8", "replace")
    texts = [t for t in raw.split("\n") if len(t.strip()) > 200][:n]
    log(f"wikitext via S3 zip: {len(texts)} passages")
    return texts


def log(msg):
    print(f"[{time.time() - START:7.1f}s] {msg}", flush=True)


def write_progress(state):
    try:
        with open(PROGRESS_JSON, "w") as f:
            json.dump(state, f, indent=2, default=str)
    except Exception as e:
        log(f"progress write failed: {e}")


METRICS_HEADER = ["kind", "arm", "optimizer", "lr", "step", "model", "loss",
                  "eval_n", "eval_correct", "eval_acc", "forget_nll", "forget_delta",
                  "kl_gsm8k", "weight_dist", "kfac", "gradfree",
                  "notes"]


def append_metric(row):
    exists = os.path.exists(METRICS_CSV)
    with open(METRICS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METRICS_HEADER)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in METRICS_HEADER})


def spearman(xs, ys):
    """Spearman rank correlation (pure python, ties averaged)."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else None


def isotonic_fit_predict(x_fit, y_fit, x_pred):
    """Monotone (non-decreasing) least-squares fit on (x_fit, y_fit), predict at x_pred.
    PAVA on the fit points sorted by x; prediction = fitted value of nearest
    fit-x (left-continuous step). Returns list of predictions."""
    pts = sorted(zip(x_fit, y_fit))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    # PAVA for non-decreasing fit
    vals = ys[:]
    wts = [1] * len(ys)
    i = 0
    blocks = [[v, 1] for v in ys]
    j = 0
    while j < len(blocks) - 1:
        if blocks[j][0] <= blocks[j + 1][0]:
            j += 1
        else:
            m = (blocks[j][0] * blocks[j][1] + blocks[j + 1][0] * blocks[j + 1][1]) / (blocks[j][1] + blocks[j + 1][1])
            blocks[j:j + 2] = [[m, blocks[j][1] + blocks[j + 1][1]]]
            j = max(j - 1, 0)
    fitted = []
    for v, w in blocks:
        fitted.extend([v] * w)
    out = []
    for xp in x_pred:
        k = 0
        while k < len(xs) - 1 and xs[k + 1] <= xp:
            k += 1
        out.append(fitted[k])
    return out


def r2_score(y_true, y_pred):
    if len(y_true) < 2:
        return None
    mean = sum(y_true) / len(y_true)
    ss_tot = sum((y - mean) ** 2 for y in y_true)
    ss_res = sum((y - p) ** 2 for y, p in zip(y_true, y_pred))
    if ss_tot <= 0:
        return None
    return 1.0 - ss_res / ss_tot


# ---------------------------------------------------------------- main
def main():
    import torch

    log("installing deps (transformers 5.20.2 / peft 0.22.0, as proven 2026-12-01)...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "peft==0.22.0",
                    "bitsandbytes", "accelerate", "datasets>=4.7.0", "hf_transfer",
                    "requests", "pandas"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    assert torch.cuda.is_available(), "no CUDA on this VM"
    log(f"GPU: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB)")
    device = "cuda"

    # ---------------------------------------------------------------- data
    log("loading GSM8K + WikiText-2...")
    gsm = load_dataset("openai/gsm8k", "main")
    rng = random.Random(SEED_DATA)
    train_idx = list(range(len(gsm["train"])))
    rng.shuffle(train_idx)
    train_rows = [gsm["train"][i] for i in train_idx[:TRAIN_N]]
    rng2 = random.Random(777)
    test_idx = list(range(len(gsm["test"])))
    rng2.shuffle(test_idx)
    eval_rows = [gsm["test"][i] for i in test_idx[:EVAL_N]]
    gsm = load_dataset("openai/gsm8k", "main")
    rng = random.Random(SEED_DATA)
    train_idx = list(range(len(gsm["train"])))
    rng.shuffle(train_idx)
    train_rows = [gsm["train"][i] for i in train_idx[:TRAIN_N]]
    rng2 = random.Random(777)
    test_idx = list(range(len(gsm["test"])))
    rng2.shuffle(test_idx)
    eval_rows = [gsm["test"][i] for i in test_idx[:EVAL_N]]
    wiki_texts = load_wikitext(FORGET_N)
    log(f"train rows: {len(train_rows)}, held-out eval: {len(eval_rows)}, "
        f"forget passages: {len(wiki_texts)}")

    # ---------------------------------------------------------------- model tiers
    def probe_tier(model, tok_p):
        for p in model.parameters():
            p.requires_grad_(False)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.train()
        text = "The quick brown fox jumps over the lazy dog. " * 6
        ids = tok_p(text, return_tensors="pt").input_ids[:, :48].to(device)
        labels = ids.clone()
        attn = torch.ones_like(ids)
        try:
            t0 = time.time()
            out = model(input_ids=ids, attention_mask=attn, labels=labels, use_cache=False)
            out.loss.backward()
            torch.cuda.synchronize()
            dt = time.time() - t0
            model.zero_grad(set_to_none=True)
            log(f"probe forward+backward: {dt:.1f}s (loss {float(out.loss.item()):.4f})")
            return dt <= 45, dt
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log("probe OOM")
            return False, -1.0
        except Exception as e:
            log(f"probe FAILED: {type(e).__name__}: {e}")
            return False, -1.0

    TIERS = [
        {"name": "qwen3.5-9b", "ids": ["Qwen/Qwen3.5-9B"],
         "quant": "nf4",
         "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
        {"name": "qwen3-8b", "ids": ["Qwen/Qwen3-8B"], "quant": "nf4",
         "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
    ]

    def load_base(tier, model_id):
        log(f"loading {model_id} (quant={tier['quant']})...")
        tok_l = AutoTokenizer.from_pretrained(model_id)
        if tok_l.pad_token is None:
            tok_l.pad_token = tok_l.eos_token
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model_l = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb, device_map="auto",
            torch_dtype=torch.bfloat16)
        for p in model_l.parameters():
            p.requires_grad_(False)
        model_l.config.use_cache = False
        n_params = sum(p.numel() for p in model_l.parameters())
        log(f"loaded {model_id}: {n_params / 1e9:.2f}B params, "
            f"VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GB allocated")
        return model_l, tok_l

    base_model = None
    tok = None
    tier_used = None
    model_id_used = None
    tiers_tried = []
    for tier in TIERS:
        for mid in tier["ids"]:
            try:
                m_try, t_try = load_base(tier, mid)
                tok = t_try
                ok, dt = probe_tier(m_try, t_try)
                tiers_tried.append({"tier": tier["name"], "model": mid,
                                    "probe_ok": bool(ok), "probe_secs": dt})
                if ok:
                    base_model, tier_used, model_id_used = m_try, tier, mid
                    break
                else:
                    del m_try
                    torch.cuda.empty_cache()
                    log(f"tier {tier['name']} {mid} probe failed; trying next")
            except Exception as e:
                tiers_tried.append({"tier": tier["name"], "model": mid,
                                    "probe_ok": False, "error": f"{type(e).__name__}: {e}"})
                log(f"tier {tier['name']} {mid} FAILED: {type(e).__name__}: {e}")
                torch.cuda.empty_cache()
        if base_model is not None:
            break
    if base_model is None:
        log("ALL TIERS FAILED — writing partial results and exiting")
        with open(RESULTS_JSON, "w") as f:
            json.dump({"paper": "2612.02912", "tiers_tried": tiers_tried,
                       "arms": {}, "error": "all model tiers failed to load/probe"},
                      f, indent=2, default=str)
        write_progress({"phase": "all_tiers_failed", "tiers_tried": tiers_tried})
        print("TRAIN_DONE", flush=True)
        return

    log(f"=== model: {model_id_used} NF4 QLoRA ===")
    write_progress({"phase": "model_loaded", "model": model_id_used,
                    "tiers_tried": tiers_tried, "elapsed_s": round(time.time() - START, 1)})

    # ---------------------------------------------------------------- tokenize
    train_prompts = [build_prompt_text(r["question"]) for r in train_rows]
    train_completions = [completion_from_solution(r["answer"]) for r in train_rows]
    eval_prompts = [build_prompt_text(r["question"]) for r in eval_rows]
    eval_golds = [gold_from_solution(r["answer"]) for r in eval_rows]
    kl_prompts = train_prompts[:KL_N]
    kl_completions = train_completions[:KL_N]

    def encode_example(prompt, completion):
        full = prompt + " " + completion
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        f_ids = tok(full, add_special_tokens=False).input_ids
        f_ids = f_ids[:MAX_LEN]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
        labels = labels[:MAX_LEN]
        return f_ids, labels

    train_enc = [encode_example(p, c) for p, c in zip(train_prompts, train_completions)]
    forget_enc = []
    for t in wiki_texts:
        ids = tok(t, add_special_tokens=False).input_ids[:MAX_LEN]
        forget_enc.append(ids)
    pred_enc = forget_enc[:PRED_N]
    log(f"train tokenized: max len {max(len(ids) for ids, _ in train_enc)} (cap {MAX_LEN}); "
        f"forget passages: {len(forget_enc)}")

    def make_batch(idxs):
        batch = [train_enc[i] for i in idxs]
        maxlen = max(len(ids) for ids, _ in batch)
        pad_id = tok.pad_token_id
        input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for j, (ids, lab) in enumerate(batch):
            input_ids[j, :len(ids)] = torch.tensor(ids)
            labels[j, :len(lab)] = torch.tensor(lab)
            attn[j, :len(ids)] = 1
        return input_ids.to(device), labels.to(device), attn.to(device)

    # ---------------------------------------------------------------- LoRA wrap
    lora_cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
                          target_modules=tier_used["targets"], task_type="CAUSAL_LM")
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable LoRA params: {n_lora / 1e6:.1f}M")

    def reset_lora():
        torch.manual_seed(SEED_TRAIN)
        n_reset = 0
        for _name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                for k in list(mod.lora_A.keys()):
                    torch.nn.init.kaiming_uniform_(mod.lora_A[k].weight, a=math.sqrt(5))
                    torch.nn.init.zeros_(mod.lora_B[k].weight)
                    n_reset += 1
        log(f"LoRA reset: {n_reset} adapter matrices re-initialized (seed {SEED_TRAIN})")

    def lora_modules():
        """(name, module, A weight, B weight) for every adapted linear."""
        out = []
        for name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                keys = list(mod.lora_A.keys())
                if not keys:
                    continue
                k = keys[0]
                out.append((name, mod, mod.lora_A[k].weight, mod.lora_B[k].weight))
        return out

    def delta_W(A, B):
        return B @ A  # (out, in)

    # ---------------------------------------------------------------- evals
    def greedy_eval(prompts, golds, batch_size=8, max_new=128):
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
                              padding_side="left").to(device)
                    gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                         pad_token_id=tok.pad_token_id)
                    new = gen[:, enc["input_ids"].shape[1]:]
                    outs.extend(tok.batch_decode(new, skip_special_tokens=True))
        finally:
            model.config.use_cache = old_cache
            if was_training:
                model.train()
        correct = sum(1 for o, g in zip(outs, golds) if answers_equal(o, g))
        return correct / max(len(golds), 1), correct, len(golds)

    def forget_nll(batch_size=4):
        """Mean per-token NLL on the fixed WikiText-2 passages."""
        was_training = model.training
        model.eval()
        old_cache = model.config.use_cache
        model.config.use_cache = True
        total_nll, total_tok = 0.0, 0
        try:
            with torch.no_grad():
                for i in range(0, len(forget_enc), batch_size):
                    chunk = forget_enc[i:i + batch_size]
                    maxlen = max(len(ids) for ids in chunk)
                    pad_id = tok.pad_token_id
                    input_ids = torch.full((len(chunk), maxlen), pad_id, dtype=torch.long)
                    attn = torch.zeros((len(chunk), maxlen), dtype=torch.long)
                    labels = torch.full((len(chunk), maxlen), -100, dtype=torch.long)
                    for j, ids in enumerate(chunk):
                        input_ids[j, :len(ids)] = torch.tensor(ids)
                        attn[j, :len(ids)] = 1
                        labels[j, :len(ids)] = torch.tensor(ids)
                    out = model(input_ids=input_ids.to(device),
                                attention_mask=attn.to(device),
                                labels=labels.to(device), use_cache=False)
                    ntok = int((labels != -100).sum())
                    total_nll += float(out.loss.item()) * ntok
                    total_tok += ntok
        finally:
            model.config.use_cache = old_cache
            if was_training:
                model.train()
        return total_nll / max(total_tok, 1)

    def kl_gsm8k():
        """Mean per-token KL(base || tuned) over GSM8K completion tokens."""
        was_training = model.training
        model.eval()
        old_cache = model.config.use_cache
        model.config.use_cache = True
        total_kl, total_tok = 0.0, 0
        try:
            with torch.no_grad():
                for prompt, completion in zip(kl_prompts, kl_completions):
                    p_ids = tok(prompt, add_special_tokens=False).input_ids
                    f_ids = tok(prompt + " " + completion,
                                add_special_tokens=False).input_ids[:MAX_LEN]
                    n_prompt = min(len(p_ids), len(f_ids))
                    ids = torch.tensor([f_ids], device=device)
                    attn = torch.ones_like(ids)
                    out_t = model(input_ids=ids, attention_mask=attn,
                                  use_cache=False)
                    with model.disable_adapter():
                        out_b = model(input_ids=ids, attention_mask=attn,
                                      use_cache=False)
                    # per-token KL over the completion span, in 64-token chunks
                    for s in range(n_prompt, len(f_ids) - 1, 64):
                        e = min(s + 64, len(f_ids) - 1)
                        lt = out_t.logits[0, s:e].to(torch.float32)
                        lb = out_b.logits[0, s:e].to(torch.float32)
                        tgt = ids[0, s + 1:e + 1]
                        logp_t = torch.log_softmax(lt, dim=-1)
                        logp_b = torch.log_softmax(lb, dim=-1)
                        p_b = torch.softmax(lb, dim=-1)
                        kl_tok = (p_b * (logp_b - logp_t)).sum(-1)
                        total_kl += float(kl_tok.sum())
                        total_tok += int(kl_tok.numel())
                    del out_t, out_b
        finally:
            model.config.use_cache = old_cache
            if was_training:
                model.train()
        return total_kl / max(total_tok, 1)

    def weight_distance():
        """||dW||_F summed over LoRA matrices (dW = B@A), plus per-matrix norms."""
        tot = 0.0
        per = {}
        with torch.no_grad():
            for name, _mod, A, B in lora_modules():
                dW = delta_W(A, B)
                n = float(dW.norm().item())
                per[name] = n
                tot += n * n
        return math.sqrt(tot), per

    # ------------------------------------------------- predictor hooks (K-FAC + gradfree)
    def measure_predictors():
        """One forward+backward per general-text example (batch 1, seq<=128),
        hooks on every adapted linear capture input x and output-grad g and
        accumulate per-token (g^T dW x)^2 (K-FAC) and ||dW x||^2 (gradfree).
        Returns dict with model-level sums and per-target means."""
        model.gradient_checkpointing_disable()
        model.config.use_cache = False
        model.train()
        for p in model.parameters():
            p.requires_grad_(False)
        for _n, _m, A, B in lora_modules():
            A.requires_grad_(True)
            B.requires_grad_(True)
        model.enable_input_require_grads()
        targets = lora_modules()
        acc = {name: {"kfac": 0.0, "gradfree": 0.0, "ntok": 0} for name, _, _, _ in targets}
        handles = []
        store = {}

        def make_fwd(name, A_w, B_w):
            def fwd_hook(module, inp, out):
                x = inp[0].detach().to(torch.float32)
                store[name] = {"x": x, "A": A_w.detach().to(torch.float32),
                               "B": B_w.detach().to(torch.float32)}
                out.register_hook(make_bwd(name))
            return fwd_hook

        def make_bwd(name):
            def bwd_hook(grad):
                s = store.get(name)
                if s is None:
                    return
                x = s["x"]                       # (B, T, in)
                dWx = (x @ s["A"].T) @ s["B"].T  # (B, T, out)
                g = grad.detach().to(torch.float32)
                dot = (g * dWx).sum(-1)          # (B, T)
                acc[name]["kfac"] += float((dot ** 2).sum())
                acc[name]["gradfree"] += float((dWx ** 2).sum())
                acc[name]["ntok"] += int(dot.numel())
                del store[name]
            return bwd_hook

        for name, mod, A, B in targets:
            handles.append(mod.register_forward_hook(make_fwd(name, A, B)))
        try:
            for ids in pred_enc:
                ids_t = torch.tensor([ids[:128]], device=device)
                attn = torch.ones_like(ids_t)
                labels = ids_t.clone()
                model.zero_grad(set_to_none=True)
                out = model(input_ids=ids_t, attention_mask=attn, labels=labels,
                            use_cache=False)
                out.loss.backward()
                model.zero_grad(set_to_none=True)
        finally:
            for h in handles:
                h.remove()
        torch.cuda.empty_cache()
        kfac_total, gf_total = 0.0, 0.0
        per_target = {}
        for name, v in acc.items():
            ntok = max(v["ntok"], 1)
            kfac_total += v["kfac"] / ntok
            gf_total += v["gradfree"] / ntok
            per_target[name] = {"kfac_per_token": v["kfac"] / ntok,
                                "gradfree_per_token": v["gradfree"] / ntok,
                                "ntok": v["ntok"]}
        return {"kfac": kfac_total, "gradfree": gf_total, "per_target": per_target}

    # ---------------------------------------------------------------- SFT arm runner
    def make_optimizer(opt_name, lr):
        trainable = [p for p in model.parameters() if p.requires_grad]
        if opt_name == "adamw":
            return torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999),
                                     weight_decay=0.0)
        if opt_name == "sgd":
            return torch.optim.SGD(trainable, lr=lr, momentum=0.9, nesterov=True)
        if opt_name == "adafactor":
            return torch.optim.Adafactor(trainable, lr=lr, relative_step=False,
                                         scale_parameter=False)
        raise ValueError(f"unknown optimizer {opt_name}")

    def run_sft_arm(arm_name, opt_name, lr, steps):
        reset_lora()
        torch.manual_seed(SEED_TRAIN)
        random.seed(SEED_TRAIN)
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        model.train()
        opt = make_optimizer(opt_name, lr)
        order = list(range(TRAIN_N))
        random.Random(SEED_TRAIN).shuffle(order)
        losses, step_times = [], []
        t_arm0 = time.time()
        diverged = False
        for step in range(steps):
            if time.time() - t_arm0 > ARM_BUDGET_S:
                log(f"[{arm_name}] arm time budget hit at step {step}")
                break
            idxs = order[(step * PER_DEVICE_BATCH) % TRAIN_N:
                         (step * PER_DEVICE_BATCH) % TRAIN_N + PER_DEVICE_BATCH]
            if len(idxs) < PER_DEVICE_BATCH:
                idxs = idxs + order[:PER_DEVICE_BATCH - len(idxs)]
            ii, ll, aa = make_batch(idxs)
            t0 = time.time()
            try:
                out = model(input_ids=ii, attention_mask=aa, labels=ll, use_cache=False)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                log(f"[{arm_name}] OOM at step {step + 1}; aborting arm")
                diverged = True
                break
            dt = time.time() - t0
            loss_v = float(out.loss.item())
            if not math.isfinite(loss_v):
                log(f"[{arm_name}] non-finite loss at step {step + 1}; aborting arm")
                diverged = True
                break
            losses.append(loss_v)
            step_times.append(dt)
            log(f"[{arm_name}] step {step + 1}/{steps}: loss {loss_v:.4f} ({dt:.1f}s)")
            append_metric({"kind": "step", "arm": arm_name, "optimizer": opt_name,
                           "lr": lr, "step": step + 1, "model": model_id_used,
                           "loss": round(loss_v, 4), "step_time_s": round(dt, 1)})
        return {"arm": arm_name, "optimizer": opt_name, "lr": lr,
                "steps_done": len(losses), "losses": losses,
                "mean_loss": sum(losses) / max(len(losses), 1),
                "mean_step_time_s": sum(step_times) / max(len(step_times), 1),
                "diverged": diverged}

    # ---------------------------------------------------------------- baseline (fresh adapter = base)
    reset_lora()
    base_nll = forget_nll()
    base_acc, base_correct, base_n = greedy_eval(eval_prompts, eval_golds)
    log(f"[baseline] forget NLL {base_nll:.4f} | GSM8K acc {base_acc:.3f} "
        f"({base_correct}/{base_n})")
    append_metric({"kind": "eval", "arm": "baseline", "model": model_id_used,
                   "eval_n": base_n, "eval_correct": base_correct,
                   "eval_acc": round(base_acc, 4), "forget_nll": round(base_nll, 4)})

    # ---------------------------------------------------------------- probes + arms
    arms = {}
    for opt_name, lrs in OPTIMIZERS:
        for lr in lrs:
            arm_name = f"{opt_name}-{lr}"
            log(f"=== probe {arm_name} ({PROBE_STEPS} steps) ===")
            write_progress({"phase": f"probe-{arm_name}",
                            "elapsed_s": round(time.time() - START, 1)})
            try:
                probe = run_sft_arm(f"probe-{arm_name}", opt_name, lr, PROBE_STEPS)
            except Exception as e:
                log(f"[probe {arm_name}] FAILED: {type(e).__name__}: {e}")
                torch.cuda.empty_cache()
                arms[arm_name] = {"arm": arm_name, "optimizer": opt_name, "lr": lr,
                                  "error": f"{type(e).__name__}: {e}"}
                continue
            if probe["diverged"] or len(probe["losses"]) < 2 or (
                    probe["losses"][-1] > probe["losses"][0] * 1.05):
                log(f"[probe {arm_name}] skipped full arm: diverged="
                    f"{probe['diverged']} losses={probe['losses']}")
                arms[arm_name] = dict(probe, skipped=True,
                                      skip_reason="probe loss did not decrease")
                continue
            log(f"=== full arm {arm_name} ({SFT_STEPS} steps) ===")
            write_progress({"phase": f"arm-{arm_name}",
                            "elapsed_s": round(time.time() - START, 1)})
            try:
                res = run_sft_arm(arm_name, opt_name, lr, SFT_STEPS)
            except Exception as e:
                log(f"[{arm_name}] FAILED: {type(e).__name__}: {e}")
                torch.cuda.empty_cache()
                arms[arm_name] = dict(probe, error=f"{type(e).__name__}: {e}")
                continue
            if res["diverged"] or len(res["losses"]) < SFT_STEPS // 2:
                log(f"[{arm_name}] aborted early (diverged={res['diverged']}, "
                    f"steps={len(res['losses'])}); recording partial, no evals")
                arms[arm_name] = dict(res, probe=probe)
                continue
            acc, corr, n = greedy_eval(eval_prompts, eval_golds)
            nll = forget_nll()
            kl = kl_gsm8k()
            wd, wd_per = weight_distance()
            preds = measure_predictors()
            res.update({"eval_acc": acc, "eval_correct": corr, "eval_n": n,
                        "forget_nll": nll, "forget_delta": nll - base_nll,
                        "kl_gsm8k": kl, "weight_dist": wd,
                        "kfac": preds["kfac"], "gradfree": preds["gradfree"],
                        "predictors_per_target": preds["per_target"],
                        "probe": probe})
            log(f"[{arm_name}] acc {acc:.3f} ({corr}/{n}) | forget dNLL "
                f"{nll - base_nll:+.4f} (NLL {nll:.4f} vs base {base_nll:.4f}) | "
                f"KL {kl:.5f} | ||dW|| {wd:.4f} | K-FAC {preds['kfac']:.6g} | "
                f"gradfree {preds['gradfree']:.6g}")
            append_metric({"kind": "eval", "arm": arm_name, "optimizer": opt_name,
                           "lr": lr, "model": model_id_used,
                           "loss": round(res["mean_loss"], 4),
                           "eval_n": n, "eval_correct": corr,
                           "eval_acc": round(acc, 4),
                           "forget_nll": round(nll, 4),
                           "forget_delta": round(nll - base_nll, 4),
                           "kl_gsm8k": round(kl, 6),
                           "weight_dist": round(wd, 4),
                           "kfac": preds["kfac"], "gradfree": preds["gradfree"]})
            arms[arm_name] = res
            torch.cuda.empty_cache()

    # ---------------------------------------------------------------- causal test
    # On the first completed AdamW arm: remove the top-CAUSAL_K principal
    # general-text input directions from every update on 6 sampled layers.
    causal = {"attempted": False}
    adamw_done = [a for a in arms.values()
                  if a.get("optimizer") == "adamw" and "forget_delta" in a]
    if adamw_done:
        src = sorted(adamw_done, key=lambda a: a["lr"])[-1]
        log(f"=== causal test on arm {src['arm']} (AdamW lr={src['lr']}) ===")
        write_progress({"phase": "causal", "source_arm": src["arm"],
                        "elapsed_s": round(time.time() - START, 1)})
        causal["attempted"] = True
        causal["source_arm"] = src["arm"]
        try:
            # re-train the source arm to restore its exact adapter, then project
            res_src = run_sft_arm("causal-restore", src["optimizer"], src["lr"],
                                  SFT_STEPS)
            if not res_src["diverged"] and len(res_src["losses"]) >= SFT_STEPS // 2:
                # collect general-text inputs X per target on sampled layers
                model.gradient_checkpointing_disable()
                model.config.use_cache = False
                model.eval()
                store_x = {}
                handles = []
                n_layers = getattr(model.config, "num_hidden_layers", None) or 36

                def make_collect(name):
                    def hook(module, inp, out):
                        x = inp[0].detach().to(torch.float32)
                        # keep the first 16 tokens of each example -> 512 total
                        x = x[:, :16, :].reshape(-1, x.shape[-1])
                        if name in store_x:
                            store_x[name] = torch.cat([store_x[name], x], dim=0)
                        else:
                            store_x[name] = x
                    return hook

                wanted = set()
                for name, mod, _A, _B in lora_modules():
                    m = re.search(r"layers\.(\d+)\.", name)
                    if m and int(m.group(1)) in CAUSAL_LAYERS:
                        wanted.add(name)
                for name, mod, _A, _B in lora_modules():
                    if name in wanted:
                        handles.append(mod.register_forward_hook(make_collect(name)))
                with torch.no_grad():
                    for ids in pred_enc:
                        ids_t = torch.tensor([ids[:128]], device=device)
                        attn = torch.ones_like(ids_t)
                        model(input_ids=ids_t, attention_mask=attn, use_cache=False)
                for h in handles:
                    h.remove()
                log(f"[causal] collected X for {len(store_x)} targets "
                    f"({CAUSAL_TOKENS} tokens each)")
                # save original A weights for the sampled targets
                orig_A = {}
                for name, _mod, A, _B in lora_modules():
                    if name in wanted:
                        orig_A[name] = A.detach().clone()

                def project_A(mode):
                    g = torch.Generator(device="cpu").manual_seed(20261203)
                    for name, _mod, A, _B in lora_modules():
                        if name not in wanted:
                            continue
                        X = store_x[name]  # (512, in)
                        if mode == "principal":
                            U, _S, Vh = torch.linalg.svd(X, full_matrices=False)
                            V = Vh[:CAUSAL_K].T  # (in, k)
                        else:  # random orthonormal subspace, same dim
                            R = torch.randn(X.shape[1], CAUSAL_K, generator=g)
                            Q, _ = torch.linalg.qr(R)
                            V = Q
                        with torch.no_grad():
                            A.copy_(orig_A[name] - (orig_A[name] @ V) @ V.T)

                def restore_A():
                    with torch.no_grad():
                        for name, _mod, A, _B in lora_modules():
                            if name in orig_A:
                                A.copy_(orig_A[name])

                causal_results = {}
                for mode in ("principal", "random"):
                    project_A(mode)
                    acc_c, corr_c, n_c = greedy_eval(eval_prompts, eval_golds)
                    nll_c = forget_nll()
                    kl_c = kl_gsm8k()
                    causal_results[mode] = {
                        "eval_acc": acc_c, "eval_correct": corr_c, "eval_n": n_c,
                        "forget_nll": nll_c,
                        "forget_delta": nll_c - base_nll,
                        "kl_gsm8k": kl_c,
                        "forget_ratio_vs_source": ((nll_c - base_nll) /
                                                   src["forget_delta"]
                                                   if src["forget_delta"] > 1e-9 else None),
                    }
                    log(f"[causal:{mode}] acc {acc_c:.3f} ({corr_c}/{n_c}) | "
                        f"forget dNLL {nll_c - base_nll:+.4f} "
                        f"(ratio vs source {causal_results[mode]['forget_ratio_vs_source']}) "
                        f"| KL {kl_c:.5f}")
                    append_metric({"kind": "causal", "arm": f"causal-{mode}",
                                   "optimizer": "adamw", "lr": src["lr"],
                                   "model": model_id_used,
                                   "eval_n": n_c, "eval_correct": corr_c,
                                   "eval_acc": round(acc_c, 4),
                                   "forget_nll": round(nll_c, 4),
                                   "forget_delta": round(nll_c - base_nll, 4),
                                   "kl_gsm8k": round(kl_c, 6),
                                   "notes": f"project {mode} top-{CAUSAL_K} "
                                   f"on {len(wanted)} targets"})
                    restore_A()
                causal["results"] = causal_results
                causal["n_targets"] = len(wanted)
                causal["k"] = CAUSAL_K
                del store_x
                torch.cuda.empty_cache()
            else:
                causal["error"] = "restore run diverged/aborted"
        except Exception as e:
            log(f"[causal] FAILED: {type(e).__name__}: {e}")
            causal["error"] = f"{type(e).__name__}: {e}"
            torch.cuda.empty_cache()
    else:
        causal["error"] = "no completed AdamW arm to project from"

    # ---------------------------------------------------------------- LOO analysis (pure python)
    done = [a for a in arms.values() if "forget_delta" in a]
    analysis = {"n_arms": len(done), "arms": [a["arm"] for a in done]}
    cands = {"kl_gsm8k": "KL on new task",
             "weight_dist": "weight distance ||dW||_F",
             "kfac": "K-FAC tr(dW^T G dW Sigma)",
             "gradfree": "gradient-free ||dW||_Sigma^2"}
    for key, label in cands.items():
        xs = [a[key] for a in done]
        ys = [a["forget_delta"] for a in done]
        entry = {"label": label, "spearman_all": spearman(xs, ys)}
        # leave-one-optimizer-out: fit isotonic on other optimizers, predict held-out
        loo_r2, loo_preds = [], []
        for held in sorted({a["optimizer"] for a in done}):
            fit = [a for a in done if a["optimizer"] != held]
            pred = [a for a in done if a["optimizer"] == held]
            if len(fit) < 2 or not pred:
                continue
            p = isotonic_fit_predict([a[key] for a in fit],
                                     [a["forget_delta"] for a in fit],
                                     [a[key] for a in pred])
            loo_preds.extend(zip([a["arm"] for a in pred],
                                 [a["forget_delta"] for a in pred], p))
            loo_r2.append((held, r2_score([a["forget_delta"] for a in pred], p)))
        entry["loo"] = [{"held_optimizer": h, "r2": r} for h, r in loo_r2]
        entry["loo_predictions"] = [{"arm": a, "true": t, "pred": p}
                                    for a, t, p in loo_preds]
        pooled_r2 = None
        if len(done) >= 3:
            p_all = isotonic_fit_predict(xs, ys, xs)
            pooled_r2 = r2_score(ys, p_all)
        entry["pooled_isotonic_r2"] = pooled_r2
        analysis[key] = entry
        log(f"[analysis] {label}: Spearman {entry['spearman_all']}, "
            f"pooled isotonic R2 {pooled_r2}, LOO {entry['loo']}")
    analysis["paper_expectation"] = (
        "K-FAC R^2 0.55-0.79 held-out; KL/weight-dist R^2<=0.11 held-out; "
        "gradfree transfers only for attention-only adaptation (0.67-0.77), "
        "not MLP (0.22); causal principal-subspace removal ~9x less forgetting")

    # ---------------------------------------------------------------- write results
    results = {
        "paper": "2612.02912",
        "seed_data": SEED_DATA,
        "seed_train": SEED_TRAIN,
        "model": model_id_used,
        "tiers_tried": tiers_tried,
        "baseline": {"forget_nll": base_nll, "gsm8k_acc": base_acc,
                     "correct": base_correct, "n": base_n},
        "config": {"train_n": TRAIN_N, "eval_n": EVAL_N, "steps": SFT_STEPS,
                   "batch": PER_DEVICE_BATCH, "max_len": MAX_LEN,
                   "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
                   "forget_n": FORGET_N, "pred_n": PRED_N, "kl_n": KL_N,
                   "causal_layers": CAUSAL_LAYERS, "causal_k": CAUSAL_K},
        "arms": {k: {kk: vv for kk, vv in v.items()
                     if kk not in ("losses", "predictors_per_target")}
                 for k, v in arms.items()},
        "arms_full_losses": {k: v.get("losses") for k, v in arms.items()},
        "causal": causal,
        "analysis": analysis,
        "elapsed_s": round(time.time() - START, 1),
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2, default=str)
    write_progress({"phase": "done", "model": model_id_used,
                    "elapsed_s": round(time.time() - START, 1)})
    log(f"ALL DONE in {(time.time() - START) / 60:.1f} min")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
