#!/usr/bin/env python3
"""SPKD split-position KD (arXiv:2612.14931) bounded live test on Colab T4.

Paper claim (abstract): input-free continual learning storing only task
prompts + compact output prototypes; uniform distillation across every
output position degrades as tasks accumulate / labels compete under a shared
prompt; unrelated current text can reorder a frozen teacher's first-token
preferences while a supplied answer prefix shifts attention, so continuation
gradients retain direction but grow disproportionately at unit temperature.
SPKD protects valid first-token probability mass with a one-sided lock and
distils softened continuation distributions; at 8B shared-prompt it beats
sequential FT and uniform KD (73.22% exact, fewest invalid outputs).

Bounded implementation (documented simplifications; abstract-level recipe):
- Stream of 4 tasks x 2 labels under ONE shared prompt. Labels are two-token
  phrases (colour + animal: red/blue/green/gold x fox/wolf); colours repeat
  across tasks so first tokens compete. Each label has a unique cue word;
  inputs are cue + random filler, so the mapping is arbitrary association.
- Input-free preservation: no old inputs stored. At task t>0, KD examples
  pair CURRENT-task inputs (unrelated text) with a forced OLD label answer;
  the frozen teacher is a snapshot of the same arm's adapter after task t-1.
- Arms: sequential (CE only), uniform_kd (KL teacher||student at every
  answer position, T=1), spkd (first position: one-sided lock
  relu(log valid-mass_teacher - log valid-mass_student), valid = first
  tokens of labels seen so far; continuation position: KL at T=2).
  KD weight lambda=1.0, KD batch 8 vs current batch 16.
- Student Qwen/Qwen3.5-9B NF4 QLoRA r16/alpha32, 20 steps/task, lr 2e-4,
  2 seeds. Task 1 is identical across arms (trained once, adapter copied).
- Eval after each task on all seen tasks: forced-prefix exact match (argmax
  correct at both answer positions), first-token acc, invalid-output rate
  (first-token argmax outside valid label first tokens).

Pre-registered criteria (mean of 2 seeds, final old-task = tasks 1-3 avg):
- Learnability/forgetting gate: final-task exact >= 0.70 for spkd AND
  sequential old-task exact <= its post-task peak - 5pp (forgetting exists).
- SUPPORTED: gate passes and spkd old-task exact >= uniform_kd + 3pp and
  >= sequential + 3pp.
- NEGATIVE: gate passes and spkd <= uniform_kd - 3pp.
- INCONCLUSIVE: gate fails, or |spkd-uniform| < 3pp.
"""
import csv, json, math, os, random, subprocess, sys, time

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV, OUT_JSON = "/content/spkd_metrics.csv", "/content/spkd_results.json"
BATCH, KD_BATCH, STEPS, LR, SEEDS = 16, 8, 20, 2e-4, [0, 1]
T0 = time.time()
RESULTS = dict(model=MODEL, batch=BATCH, kd_batch=KD_BATCH, steps=STEPS,
               lr=LR, seeds=SEEDS, evals={}, grad_norms={})
ROWS = []

# task -> [(cue, label phrase), ...]
TASKS = [
    [("zorblat", " red fox"), ("quindle", " blue wolf")],
    [("maverton", " green fox"), ("selwick", " gold wolf")],
    [("torvane", " red wolf"), ("ulmaris", " blue fox")],
    [("fenwicka", " green wolf"), ("orlandra", " gold fox")],
]
FILLER = ["table", "window", "garden", "market", "river", "stone", "paper",
          "cloud", "bridge", "harbor", "meadow", "candle", "forest", "island"]


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def flush():
    if ROWS:
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
            w.writeheader(); w.writerows(ROWS)
    with open(OUT_JSON, "w") as f:
        json.dump(RESULTS, f, indent=2)


def make_examples(task_idx, n_per_label, seed, tag):
    rng = random.Random(hash((seed, task_idx, tag)) & 0xffffffff)
    out = []
    for cue, label in TASKS[task_idx]:
        for _ in range(n_per_label):
            fill = " ".join(rng.choice(FILLER) for _ in range(3))
            out.append((f"Classify the item {cue} {fill} ->", label))
    rng.shuffle(out)
    return out


def install():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "peft==0.22.0", "bitsandbytes",
                    "accelerate"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q",
                    "torchao"], check=False)


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    assert torch.cuda.is_available(), "no CUDA"
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    install(); log("deps installed")
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    # verify every label is exactly 2 tokens, first tokens shared as designed
    label_ids = {}
    for task in TASKS:
        for _, label in task:
            ids = tok.encode(label, add_special_tokens=False)
            assert len(ids) == 2, (label, ids)
            label_ids[label] = ids
    log("label_ids", label_ids)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False
    log(f"model loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    arms = ["sequential", "uniform_kd", "spkd"]
    torch.manual_seed(1234)
    model = get_peft_model(model, lora, adapter_name="sequential_s0")
    for s in SEEDS:
        for arm in arms:
            if arm == "sequential" and s == 0:
                continue
            torch.manual_seed(1234)
            model.add_adapter(f"{arm}_s{s}", lora)
    torch.manual_seed(999)
    model.add_adapter("teacher", lora)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    def adapter_params(name):
        return {k: v for k, v in model.named_parameters()
                if f".{name}." in k and "lora_" in k}

    def copy_adapter(src, dst):
        sp, dp = adapter_params(src), adapter_params(dst)
        assert len(sp) == len(dp) and len(sp) > 0, (len(sp), len(dp))
        with torch.no_grad():
            for (sk, sv), (dk, dv) in zip(sorted(sp.items()), sorted(dp.items())):
                assert sk.replace(f".{src}.", ".X.") == dk.replace(f".{dst}.", ".X.")
                dv.copy_(sv)

    def encode(pairs):
        """pairs: (prompt,label). Returns input_ids, attn, ans_pos list.
        ans_pos[i] = (pos predicting token1, pos predicting token2)."""
        seqs, poss = [], []
        for prompt, label in pairs:
            p = tok.encode(prompt, add_special_tokens=False)
            a = label_ids[label]
            seqs.append(p + a)
            poss.append((len(p) - 1, len(p)))
        maxlen = max(len(s) for s in seqs)
        pad = tok.pad_token_id
        input_ids, attn = [], []
        for s, (p1, p2) in zip(seqs, poss):
            off = maxlen - len(s)
            input_ids.append([pad] * off + s)
            attn.append([0] * off + [1] * len(s))
        poss = []
        for s, (prompt, label) in zip(seqs, pairs):
            plen = len(tok.encode(prompt, add_special_tokens=False))
            off = maxlen - len(s)
            poss.append((plen - 1 + off, plen + off))
        return (torch.tensor(input_ids, device="cuda"),
                torch.tensor(attn, device="cuda"), poss)

    @torch.no_grad()
    def evaluate(adapter, seed, upto_task):
        model.set_adapter(adapter); model.eval()
        out = {}
        valid_first = sorted({label_ids[l][0] for t in range(upto_task + 1)
                              for _, l in TASKS[t]})
        for t in range(upto_task + 1):
            pairs = make_examples(t, 32, seed, "test")
            exact = first_ok = invalid = 0
            for i in range(0, len(pairs), 32):
                chunk = pairs[i:i + 32]
                ids, attn, poss = encode(chunk)
                logits = model(input_ids=ids, attention_mask=attn).logits.float()
                for j, (_, label) in enumerate(chunk):
                    p1, p2 = poss[j]
                    pred1 = int(logits[j, p1].argmax())
                    pred2 = int(logits[j, p2].argmax())
                    gold = label_ids[label]
                    exact += int(pred1 == gold[0] and pred2 == gold[1])
                    first_ok += int(pred1 == gold[0])
                    invalid += int(pred1 not in valid_first)
            out[f"task{t+1}"] = dict(exact=round(exact / len(pairs), 4),
                                     first=round(first_ok / len(pairs), 4),
                                     invalid=round(invalid / len(pairs), 4))
        return out

    def train_task(adapter, arm, seed, task_idx):
        model.set_adapter(adapter); model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        train = make_examples(task_idx, 64, seed, "train")
        rng = random.Random(7000 + seed * 100 + task_idx)
        old_labels = [l for t in range(task_idx) for _, l in TASKS[t]]
        valid_first = sorted({label_ids[l][0] for t in range(task_idx)
                              for _, l in TASKS[t]})
        losses, kd_losses = [], []
        for step in range(STEPS):
            for gp in opt.param_groups:
                gp["lr"] = LR * min(1.0, (step + 1) / 3)
            batch = [train[rng.randrange(len(train))] for _ in range(BATCH)]
            ids, attn, poss = encode(batch)
            logits = model(input_ids=ids, attention_mask=attn).logits.float()
            ce_terms = []
            for j, (_, label) in enumerate(batch):
                gold = label_ids[label]
                ce_terms.append(F.cross_entropy(
                    logits[j, poss[j][0]].unsqueeze(0),
                    torch.tensor([gold[0]], device="cuda")))
                ce_terms.append(F.cross_entropy(
                    logits[j, poss[j][1]].unsqueeze(0),
                    torch.tensor([gold[1]], device="cuda")))
            loss = torch.stack(ce_terms).mean()
            if arm != "sequential" and task_idx > 0:
                kd_pairs = [(batch[rng.randrange(len(batch))][0],
                             old_labels[rng.randrange(len(old_labels))])
                            for _ in range(KD_BATCH)]
                kids, kattn, kposs = encode(kd_pairs)
                with torch.no_grad():
                    model.set_adapter("teacher"); model.eval()
                    tlogits = model(input_ids=kids,
                                    attention_mask=kattn).logits.float()
                    model.set_adapter(adapter); model.train()
                slogits = model(input_ids=kids,
                                attention_mask=kattn).logits.float()
                kd_terms = []
                for j in range(len(kd_pairs)):
                    p1, p2 = kposs[j]
                    if arm == "uniform_kd":
                        for p in (p1, p2):
                            kd_terms.append(F.kl_div(
                                F.log_softmax(slogits[j, p], -1),
                                F.softmax(tlogits[j, p], -1),
                                reduction="sum"))
                    else:  # spkd
                        vt = torch.tensor(valid_first, device="cuda")
                        mass_t = torch.logsumexp(
                            F.log_softmax(tlogits[j, p1], -1)[vt], 0)
                        mass_s = torch.logsumexp(
                            F.log_softmax(slogits[j, p1], -1)[vt], 0)
                        kd_terms.append(F.relu(mass_t - mass_s))
                        T = 2.0
                        kd_terms.append(F.kl_div(
                            F.log_softmax(slogits[j, p2] / T, -1),
                            F.softmax(tlogits[j, p2] / T, -1),
                            reduction="sum") * T * T)
                kd = torch.stack(kd_terms).mean()
                kd_losses.append(float(kd.item()))
                loss = loss + kd
            opt.zero_grad(); loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step(); losses.append(float(loss.item()))
            if step in (0, STEPS - 1):
                RESULTS["grad_norms"][f"{adapter}_t{task_idx+1}_s{step}"] = round(gn, 3)
        log(adapter, f"task{task_idx+1}", "loss", round(sum(losses[-5:]) / 5, 4),
            "kd", round(sum(kd_losses[-5:]) / 5, 4) if kd_losses else None)
        model.eval()

    for s in SEEDS:
        # task 1 identical across arms
        train_task(f"sequential_s{s}", "sequential", s, 0)
        for arm in arms[1:]:
            copy_adapter(f"sequential_s{s}", f"{arm}_s{s}")
        for arm in arms:
            ev = evaluate(f"{arm}_s{s}", s, 0)
            RESULTS["evals"][f"{arm}_s{s}_after1"] = ev
            log("EVAL", arm, s, "after1", json.dumps(ev)); flush()
        for t in range(1, 4):
            for arm in arms:
                if arm != "sequential":
                    copy_adapter(f"{arm}_s{s}", "teacher")
                train_task(f"{arm}_s{s}", arm, s, t)
                ev = evaluate(f"{arm}_s{s}", s, t)
                RESULTS["evals"][f"{arm}_s{s}_after{t+1}"] = ev
                old = [ev[f"task{k+1}"]["exact"] for k in range(t)]
                row = dict(arm=arm, seed=s, after_task=t + 1,
                           cur_exact=ev[f"task{t+1}"]["exact"],
                           old_exact=round(sum(old) / len(old), 4),
                           invalid=ev[f"task{t+1}"]["invalid"],
                           elapsed_s=round(time.time() - T0))
                ROWS.append(row); flush()
                log("EVAL", json.dumps(row), json.dumps(ev))
    RESULTS["wall_sec"] = round(time.time() - T0)
    RESULTS["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    flush()
    log("SUMMARY", json.dumps(RESULTS["evals"]))
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
