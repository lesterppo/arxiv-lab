#!/usr/bin/env python3
"""EpiC-direction test (arXiv:2612.40749): direct vs deliberative static
distillation targets, Qwen3 NF4 QLoRA on Colab T4. See PREREG.md.
Env: MODEL_ID, N_TRAIN, N_HELD, EPOCHS."""
import csv, gc, json, os, random, re, subprocess, sys

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3-8B")
N_TRAIN = int(os.environ.get("N_TRAIN", "320"))
N_HELD = int(os.environ.get("N_HELD", "160"))
EPOCHS = int(os.environ.get("EPOCHS", "2"))
OUT_CSV = "/content/epic_metrics.csv"
OUT_JSON = "/content/epic_results.json"

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers>=4.51,<5.0", "peft", "bitsandbytes",
                "accelerate"], check=False)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
               check=False)

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

print("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL, flush=True)
rows = []

def bank(stage, **kw):
    r = {"stage": stage, **kw}
    rows.append(r)
    keys = sorted({k for x in rows for k in x})
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("BANK", json.dumps(r), flush=True)

def gen(rng, big):
    hi = 90 if big else 40
    a, b, c, d = (rng.randint(3, hi), rng.randint(3, 30),
                  rng.randint(2, hi), rng.randint(2, 20))
    s1, s2 = a * b, a * b + c
    ans = s2 - d
    q = (f"A warehouse has {a} shelves with {b} boxes each. Then {c} more "
         f"boxes arrive, and {d} boxes are shipped out. How many boxes "
         f"remain?")
    delib = (f"Step 1: {a} shelves x {b} boxes = {s1} boxes.\n"
             f"Step 2: {s1} + {c} arriving = {s2} boxes.\n"
             f"Step 3: {s2} - {d} shipped = {ans} boxes.\n"
             f"Check: {ans} + {d} - {c} = {s1}, matches step 1.\n"
             f"Final answer: {ans}")
    return q, f"Final answer: {ans}", delib, ans

rng = random.Random(20261227)
train = [gen(rng, False) for _ in range(N_TRAIN)]
held = [gen(rng, True) for _ in range(N_HELD)]

tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def prompt(q, mode):
    if mode == "delib":
        user = q + "\nSolve step by step, check your work, end with 'Final answer: <number>'."
    else:
        user = q + "\nAnswer directly with only 'Final answer: <number>'."
    return tok.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False,
         add_generation_prompt=True, enable_thinking=False)

# C1 contrast, pre-training
dt = [len(tok(t[1])["input_ids"]) for t in train]
rt = [len(tok(t[2])["input_ids"]) for t in train]
bank("contrast", direct_mean_tokens=round(sum(dt) / len(dt), 2),
     delib_mean_tokens=round(sum(rt) / len(rt), 2),
     ratio=round((sum(rt) / len(rt)) / (sum(dt) / len(dt)), 3))

def load():
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    m = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map="auto")
    m.config.use_cache = False
    return m

@torch.no_grad()
def evaluate(model, mode):
    model.eval()
    correct = parsed = 0
    for i in range(0, len(held), 16):
        batch = held[i:i + 16]
        enc = tok([prompt(q, mode) for q, *_ in batch],
                  return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=160, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        for j, (_, _, _, ans) in enumerate(batch):
            txt = tok.decode(out[j][enc["input_ids"].shape[1]:],
                             skip_special_tokens=True)
            m = re.findall(r"Final answer:\s*(-?\d+)", txt)
            if m:
                parsed += 1
                correct += int(m[-1]) == ans
    return correct / len(held), parsed / len(held)

def train_arm(mode):
    model = load()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()
    idx = 1 if mode == "direct" else 2
    examples = []
    for t in train:
        p = prompt(t[0], mode)
        full = p + t[idx] + tok.eos_token
        ids = tok(full, truncation=True, max_length=384)["input_ids"]
        plen = len(tok(p)["input_ids"])
        labels = [-100] * min(plen, len(ids)) + ids[min(plen, len(ids)):]
        examples.append((ids, labels))
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-4)
    r2 = random.Random(7)
    steps = 0
    for ep in range(EPOCHS):
        r2.shuffle(examples)
        bs=int(os.environ.get("BATCH","4"))
        for i in range(0, len(examples), bs):
            batch = examples[i:i + bs]
            mx = max(len(x[0]) for x in batch)
            input_ids = torch.tensor(
                [[tok.pad_token_id] * (mx - len(x[0])) + x[0]
                 for x in batch]).to(model.device)
            labels = torch.tensor(
                [[-100] * (mx - len(x[1])) + x[1]
                 for x in batch]).to(model.device)
            attn = (input_ids != tok.pad_token_id).long()
            loss = model(input_ids=input_ids, labels=labels,
                         attention_mask=attn).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            steps += 1
            if steps % 20 == 0:
                print(f"TRAIN {mode} step {steps} loss {loss.item():.4f}",
                      flush=True)
    acc, parse = evaluate(model, mode)
    bank(f"arm_{mode}", held_acc=round(acc, 4), parse_rate=round(parse, 4),
         steps=steps,
         peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return acc, parse

base = load()
for mode in ("direct", "delib"):
    acc, parse = evaluate(base, mode)
    bank(f"base_{mode}", held_acc=round(acc, 4),
         parse_rate=round(parse, 4))
del base
gc.collect()
torch.cuda.empty_cache()

res = {}
for mode in ("direct", "delib"):
    res[mode] = train_arm(mode)

b = {r["stage"]: r for r in rows}
c1 = b["contrast"]["ratio"] >= 3.0
c2 = res["delib"][0] >= b["base_delib"]["held_acc"] + 0.05
c3 = res["delib"][0] >= res["direct"][0] + 0.10
c4 = res["direct"][0] <= res["delib"][0]
c5 = res["delib"][1] >= 0.90
verdict = ("SUPPORTED" if (c1 and c2 and c3 and c5)
           else "NEGATIVE" if res["delib"][0] <= res["direct"][0]
           else "PARTIAL")
summary = {"model": MODEL, "n_train": N_TRAIN, "n_held": N_HELD,
           "epochs": EPOCHS, "rows": rows,
           "criteria": {"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5},
           "verdict": verdict}
with open(OUT_JSON, "w") as f:
    json.dump(summary, f, indent=1, sort_keys=True)
print("SUMMARY", json.dumps(summary), flush=True)
print("TRAIN_DONE", flush=True)
