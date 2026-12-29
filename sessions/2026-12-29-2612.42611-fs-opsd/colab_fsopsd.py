#!/usr/bin/env python3
"""FS-OPSD (arXiv:2612.42611) bounded Colab T4 test. See PREREG.md.
Env: MODEL (default Qwen/Qwen3-8B), N_TRAIN, N_HELD, EPOCHS, DRY=1 (data only).
Writes /content/fsopsd_metrics.csv, fsopsd_analysis.csv, fsopsd_results.json
incrementally; prints TRAIN_DONE as very last line.
"""
import os, re, json, csv, math, random, subprocess, sys

MODEL = os.environ.get("MODEL", "Qwen/Qwen3-8B")
N_TRAIN = int(os.environ.get("N_TRAIN", "192"))
N_HELD = int(os.environ.get("N_HELD", "120"))
EPOCHS = int(os.environ.get("EPOCHS", "2"))
LR = float(os.environ.get("LR", "1e-4"))
FORK_H = 1.0
BATCH_TRAIN = int(os.environ.get("BATCH_TRAIN", "4"))
MAX_NEW = int(os.environ.get("MAX_NEW", "96"))
NO_GC = os.environ.get("NO_GC") == "1"
TOPK = 32
OUT = "/content" if os.path.isdir("/content") else "."

NAMES = ["Maya", "Liam", "Sofia", "Noah", "Ava", "Ethan", "Mia", "Lucas",
         "Amelia", "James", "Isabella", "Ben", "Harper", "Henry", "Ella", "Leo"]
ITEMS = ["marbles", "stickers", "bottle caps", "trading cards", "seashells",
         "coins", "stamps", "buttons", "beads", "seeds"]

def make_problem(rng):
    kind = rng.randrange(6)
    n1, n2 = rng.sample(NAMES, 2)
    it = rng.choice(ITEMS)
    if kind == 0:  # boxes minus crates plus loose
        a, b = rng.randint(23, 97), rng.randint(14, 68)
        c, d = rng.randint(3, 19), rng.randint(11, 57)
        e = rng.randint(37, 480)
        ans = a * b - c * d + e
        q = (f"{n1} packs {a} boxes with {b} {it} in each box. Then {n1} removes "
             f"{c} crates that each held {d} {it}, and adds {e} loose {it}. "
             f"How many {it} are there now?")
        s = (f"Boxes hold {a} x {b} = {a*b}. Removed crates held {c} x {d} = {c*d}. "
             f"Total is {a*b} - {c*d} + {e} = {ans}.")
    elif kind == 1:  # discount then tax, integer-friendly
        price = rng.choice([240, 320, 360, 400, 480, 520, 600, 640, 720, 800, 960, 1200])
        disc = rng.choice([10, 15, 20, 25, 30, 40])
        tax = rng.choice([5, 10, 20, 25])
        after = price * (100 - disc) // 100
        ans = after * (100 + tax) // 100
        q = (f"A machine costs {price} dollars. It is discounted by {disc} percent, "
             f"and then a {tax} percent tax is added to the discounted price. "
             f"What is the final price in dollars?")
        s = (f"Discounted price is {price} x {100-disc}/100 = {after}. "
             f"With tax it is {after} x {100+tax}/100 = {ans}.")
    elif kind == 2:  # ratio split, ask larger minus smaller times factor
        r, t = rng.randint(2, 9), rng.randint(2, 9)
        while t == r:
            t = rng.randint(2, 9)
        unit = rng.randint(17, 140)
        total = (r + t) * unit
        k = rng.randint(2, 7)
        big, small = max(r, t) * unit, min(r, t) * unit
        ans = (big - small) * k
        q = (f"{n1} and {n2} share {total} {it} in the ratio {r} to {t}. "
             f"The difference between the larger share and the smaller share is "
             f"then multiplied by {k}. What is the result?")
        s = (f"There are {r} + {t} = {r+t} parts, so one part is {total} / {r+t} = {unit}. "
             f"Shares are {r*unit} and {t*unit}; difference is {big-small}. "
             f"Multiplied by {k} gives {ans}.")
    elif kind == 3:  # work over days with rate change
        a, b = rng.randint(13, 89), rng.randint(17, 97)
        d1, d2 = rng.randint(4, 28), rng.randint(3, 24)
        start = rng.randint(120, 900)
        ans = start + a * d1 + b * d2
        q = (f"A tank already contains {start} liters of water. For {d1} days, "
             f"{a} liters are added each day. For the next {d2} days, {b} liters "
             f"are added each day. How many liters are in the tank at the end?")
        s = (f"First period adds {a} x {d1} = {a*d1}. Second adds {b} x {d2} = {b*d2}. "
             f"Total is {start} + {a*d1} + {b*d2} = {ans}.")
    elif kind == 4:  # average of groups
        a, b = rng.randint(11, 60), rng.randint(11, 60)
        x, y = rng.randint(23, 98), rng.randint(23, 98)
        tot = a * x + b * y
        # nudge y so average is integer
        while tot % (a + b) != 0:
            y += 1
            tot = a * x + b * y
        ans = tot // (a + b)
        q = (f"One class has {a} students with an average score of {x}. Another "
             f"class has {b} students with an average score of {y}. What is the "
             f"average score of all the students combined?")
        s = (f"Total score is {a} x {x} + {b} x {y} = {a*x} + {b*y} = {tot}. "
             f"There are {a} + {b} = {a+b} students, so the average is "
             f"{tot} / {a+b} = {ans}.")
    else:  # buy, sell some at profit, rest at loss-ish price
        a = rng.randint(24, 160)
        buy = rng.randint(7, 48)
        sell_n = rng.randint(5, a - 5)
        p1 = buy + rng.randint(3, 30)
        p2 = max(1, buy - rng.randint(1, 6))
        ans = sell_n * p1 + (a - sell_n) * p2 - a * buy
        q = (f"{n1} buys {a} {it} at {buy} dollars each. {n1} sells {sell_n} of "
             f"them at {p1} dollars each and the rest at {p2} dollars each. "
             f"How many dollars of profit does {n1} make in total? "
             f"(A negative number means a loss.)")
        s = (f"Cost is {a} x {buy} = {a*buy}. Revenue is {sell_n} x {p1} + "
             f"{a-sell_n} x {p2} = {sell_n*p1} + {(a-sell_n)*p2} = "
             f"{sell_n*p1 + (a-sell_n)*p2}. Profit is "
             f"{sell_n*p1 + (a-sell_n)*p2} - {a*buy} = {ans}.")
    return {"q": q, "sol": s, "ans": ans, "kind": kind}

FEWSHOT = (
    "Solve each problem step by step. End with 'Answer: <number>'.\n\n"
    "Problem: A baker makes 14 trays with 24 rolls on each tray, sells 199 rolls, "
    "and then bakes 58 more rolls. How many rolls does the baker have now?\n"
    "Solution: The trays hold 14 x 24 = 336 rolls. After selling and baking more, "
    "there are 336 - 199 + 58 = 195 rolls.\nAnswer: 195\n\n"
    "Problem: Sara reads 35 pages a day for 12 days, then 48 pages a day for 9 days. "
    "How many pages does she read in total?\n"
    "Solution: First she reads 35 x 12 = 420 pages. Then she reads 48 x 9 = 432 "
    "pages. In total she reads 420 + 432 = 852 pages.\nAnswer: 852\n\n")

def student_prompt(p):
    return FEWSHOT + f"Problem: {p['q']}\nSolution:"

def teacher_prompt(p):
    return (FEWSHOT + f"Problem: {p['q']}\nKnown correct solution: {p['sol']} "
            f"Answer: {p['ans']}\nNow write your own solution step by step, "
            f"ending with 'Answer: <number>'.\nSolution:")

ANS_RE = re.compile(r"Answer:\s*(-?\d[\d,]*)")

def parse_answer(text):
    m = ANS_RE.findall(text)
    if not m:
        return None
    try:
        return int(m[-1].replace(",", ""))
    except ValueError:
        return None

def build_data():
    rng = random.Random(20261229)
    seen, train = set(), []
    while len(train) < N_TRAIN:
        p = make_problem(rng)
        if p["q"] in seen:
            continue
        seen.add(p["q"]); train.append(p)
    rng2 = random.Random(987654321)
    held = []
    while len(held) < N_HELD:
        p = make_problem(rng2)
        if p["q"] in seen:
            continue
        seen.add(p["q"]); held.append(p)
    return train, held

# ---------- incremental banking ----------
ROWS, SUMMARY = [], {"paper": "2612.42611", "track": "training", "model": MODEL,
                     "n_train": N_TRAIN, "n_held": N_HELD, "epochs": EPOCHS,
                     "fork_entropy_threshold": FORK_H, "phases_done": []}

def bank():
    with open(f"{OUT}/fsopsd_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "n", "accuracy", "parse_rate",
                                          "mean_entropy", "mean_len"])
        w.writeheader(); w.writerows(ROWS)
    SUMMARY["rows"] = ROWS
    with open(f"{OUT}/fsopsd_results.json", "w") as f:
        json.dump(SUMMARY, f, indent=1)

def main():
    train, held = build_data()
    print(f"DATA train={len(train)} held={len(held)} kinds="
          f"{[sum(1 for p in train if p['kind']==k) for k in range(6)]}", flush=True)
    if os.environ.get("DRY") == "1":
        print(student_prompt(train[0])); print(teacher_prompt(train[0]))
        print("DRY_OK"); return

    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers>=4.57,<5.0", "peft", "bitsandbytes", "accelerate"],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
                   check=False)
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model
    print("torch", torch.__version__, "cuda", torch.cuda.get_device_name(0), flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map="auto")
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    if not NO_GC:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    dev = model.device
    lora_init = {n: p.detach().cpu().clone()
                 for n, p in model.named_parameters() if "lora_" in n}

    @torch.no_grad()
    def generate(prompts, max_new=None, temp=0.0, seed=0):
        max_new = max_new or MAX_NEW
        """Batched custom generation; returns (texts, token_ids, entropies)."""
        model.eval(); model.config.use_cache = True
        g = torch.Generator(device=dev); g.manual_seed(seed)
        texts, all_ids, all_ent = [], [], []
        tok.padding_side = "left"
        for i in range(0, len(prompts), 16):
            batch = prompts[i:i + 16]
            enc = tok(batch, return_tensors="pt", padding=True,
                      add_special_tokens=False).to(dev)
            ids, mask = enc["input_ids"], enc["attention_mask"]
            gen_ids = [[] for _ in batch]; gen_ent = [[] for _ in batch]
            done = [False] * len(batch); past = None; cur = ids
            for _step in range(max_new):
                out = model(input_ids=cur, attention_mask=mask,
                            past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, :].float()
                logp = F.log_softmax(logits, -1)
                ent = -(logp.exp() * logp).sum(-1)
                if temp > 0:
                    probs = F.softmax(logits / temp, -1)
                    nxt = torch.multinomial(probs, 1, generator=g).squeeze(1)
                else:
                    nxt = logits.argmax(-1)
                for j in range(len(batch)):
                    if done[j]:
                        continue
                    t = int(nxt[j]); gen_ids[j].append(t)
                    gen_ent[j].append(float(ent[j]))
                    if t == tok.eos_token_id:
                        done[j] = True
                    else:
                        txt = tok.decode(gen_ids[j], skip_special_tokens=True)
                        if re.search(r"Answer:\s*-?\d[\d,]*\s*\n", txt) or \
                           "\n\nProblem:" in txt:
                            done[j] = True
                if all(done):
                    break
                cur = nxt.unsqueeze(1)
                mask = torch.cat([mask, torch.ones_like(cur)], dim=1)
            for j in range(len(batch)):
                texts.append(tok.decode(gen_ids[j], skip_special_tokens=True))
                all_ids.append(gen_ids[j]); all_ent.append(gen_ent[j])
            print(f"GEN {min(i+16, len(prompts))}/{len(prompts)} temp={temp}", flush=True)
        tok.padding_side = "right"
        return texts, all_ids, all_ent

    def evaluate(problems, stage, use_adapter):
        prompts = [student_prompt(p) for p in problems]
        if use_adapter:
            texts, _ids, ents = generate(prompts, temp=0.0)
        else:
            with model.disable_adapter():
                texts, _ids, ents = generate(prompts, temp=0.0)
        correct = parsed = 0; ent_all, lens = [], []
        for p, txt, e in zip(problems, texts, ents):
            a = parse_answer(txt)
            parsed += a is not None
            correct += (a == p["ans"])
            ent_all += e; lens.append(len(e))
        row = {"stage": stage, "n": len(problems),
               "accuracy": round(correct / len(problems), 4),
               "parse_rate": round(parsed / len(problems), 4),
               "mean_entropy": round(sum(ent_all) / max(1, len(ent_all)), 4),
               "mean_len": round(sum(lens) / len(lens), 2)}
        ROWS.append(row); SUMMARY["phases_done"].append(stage)
        SUMMARY.setdefault("samples", {})[stage] = texts[:3]
        bank()
        print("EVAL", json.dumps(row), flush=True)
        return row

    # ---- phase 0: base eval (banked first) ----
    base_row = evaluate(held, "base_held", use_adapter=False)

    # ---- student trajectories (on-policy, temp 0.8) ----
    with model.disable_adapter():
        traj_texts, traj_ids, _ = generate(
            [student_prompt(p) for p in train], temp=0.8, seed=1234)
    traj_ok = sum(1 for p, t in zip(train, traj_texts)
                  if parse_answer(t) == p["ans"])
    print(f"TRAJ correct={traj_ok}/{len(train)} "
          f"mean_len={sum(len(x) for x in traj_ids)/len(traj_ids):.1f}", flush=True)
    SUMMARY["traj_correct"] = traj_ok
    SUMMARY["traj_sample"] = traj_texts[:2]
    bank()

    # ---- teacher/student per-token distributions on trajectories ----
    @torch.no_grad()
    def distributions(prompt_fn):
        """Returns per-example (entropy list, argmax list, topk_idx, topk_prob)."""
        model.eval(); model.config.use_cache = False
        out_all = []
        seqs, spans = [], []
        for p, tids in zip(train, traj_ids):
            pids = tok(prompt_fn(p), add_special_tokens=False)["input_ids"]
            seqs.append(pids + tids); spans.append((len(pids), len(tids)))
        with model.disable_adapter():
            for i in range(0, len(seqs), 4):
                batch = seqs[i:i + 4]
                maxlen = max(len(s) for s in batch)
                x = torch.full((len(batch), maxlen), tok.pad_token_id,
                               dtype=torch.long, device=dev)
                m = torch.zeros_like(x)
                for j, s in enumerate(batch):
                    x[j, :len(s)] = torch.tensor(s, device=dev); m[j, :len(s)] = 1
                logits = model(input_ids=x, attention_mask=m).logits
                for j, s in enumerate(batch):
                    plen, tlen = spans[i + j]
                    lg = logits[j, plen - 1:plen - 1 + tlen].float()  # predicts traj tokens
                    logp = F.log_softmax(lg, -1)
                    ent = -(logp.exp() * logp).sum(-1)
                    top = logp.exp().topk(TOPK, dim=-1)
                    out_all.append((ent.cpu(), lg.argmax(-1).cpu(),
                                    top.indices.cpu(), top.values.cpu()))
                print(f"DIST {min(i+4, len(seqs))}/{len(seqs)}", flush=True)
        return out_all

    stu = distributions(student_prompt)
    tea = distributions(teacher_prompt)

    fork_n = lock_n = fork_flip = lock_flip = 0
    ent_sum = 0.0; tok_n = 0
    for (se, sa, _si, _sp), (_te, ta, _ti, _tp) in zip(stu, tea):
        for h, a_s, a_t in zip(se.tolist(), sa.tolist(), ta.tolist()):
            ent_sum += h; tok_n += 1
            if h > FORK_H:
                fork_n += 1; fork_flip += (a_s != a_t)
            else:
                lock_n += 1; lock_flip += (a_s != a_t)
    analysis = {"tokens": tok_n, "fork_tokens": fork_n, "lock_tokens": lock_n,
                "fork_frac": round(fork_n / tok_n, 4),
                "flip_rate_fork": round(fork_flip / max(1, fork_n), 4),
                "flip_rate_lock": round(lock_flip / max(1, lock_n), 4),
                "mean_student_entropy_train": round(ent_sum / tok_n, 4)}
    SUMMARY["analysis"] = analysis
    SUMMARY["phases_done"].append("analysis")
    with open(f"{OUT}/fsopsd_analysis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(analysis.keys()))
        w.writeheader(); w.writerow(analysis)
    bank()
    print("ANALYSIS", json.dumps(analysis), flush=True)

    # ---- training arms ----
    prompt_ids = [tok(student_prompt(p), add_special_tokens=False)["input_ids"]
                  for p in train]

    def train_arm(arm):
        # reset LoRA to identical init
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in lora_init:
                    p.copy_(lora_init[n].to(p.device))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=LR)
        rng = random.Random(777)
        losses = []
        for ep in range(EPOCHS):
            order = list(range(len(train))); rng.shuffle(order)
            for bi in range(0, len(order), BATCH_TRAIN):
                idxs = order[bi:bi + BATCH_TRAIN]
                seqs = [prompt_ids[i] + traj_ids[i] for i in idxs]
                maxlen = max(len(s) for s in seqs)
                x = torch.full((len(idxs), maxlen), tok.pad_token_id,
                               dtype=torch.long, device=dev)
                m = torch.zeros_like(x)
                for j, s in enumerate(seqs):
                    x[j, :len(s)] = torch.tensor(s, device=dev); m[j, :len(s)] = 1
                model.train(); model.config.use_cache = False
                logits = model(input_ids=x, attention_mask=m).logits
                # gather trajectory-predicting positions + targets
                rows_b, rows_p, tgt_idx, tgt_prob = [], [], [], []
                for j, i in enumerate(idxs):
                    plen, tlen = len(prompt_ids[i]), len(traj_ids[i])
                    se, _sa, si, sp = stu[i]
                    _te, _ta, ti, tp = tea[i]
                    for t in range(tlen):
                        rows_b.append(j); rows_p.append(plen - 1 + t)
                        if arm == "fs" and float(se[t]) > FORK_H:
                            tgt_idx.append(si[t]); tgt_prob.append(sp[t])
                        else:
                            tgt_idx.append(ti[t]); tgt_prob.append(tp[t])
                lg = logits[torch.tensor(rows_b, device=dev),
                            torch.tensor(rows_p, device=dev)].float()
                logp = F.log_softmax(lg, -1)
                ti_t = torch.stack(tgt_idx).to(dev)
                tp_t = torch.stack(tgt_prob).to(dev).float()
                tp_t = tp_t / tp_t.sum(-1, keepdim=True)
                loss = -(tp_t * logp.gather(1, ti_t)).sum(1).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); losses.append(float(loss.detach()))
                if len(losses) % 16 == 0:
                    print(f"TRAIN {arm} step {len(losses)} loss {losses[-1]:.4f}", flush=True)
            print(f"TRAIN {arm} epoch {ep} loss_last20="
                  f"{sum(losses[-20:])/min(20,len(losses)):.4f}", flush=True)
        info = {"steps": len(losses),
                "loss_first10": round(sum(losses[:10]) / 10, 4),
                "loss_last10": round(sum(losses[-10:]) / 10, 4)}
        SUMMARY.setdefault("train", {})[arm] = info
        bank()
        print(f"TRAIN_DONE_ARM {arm}", json.dumps(info), flush=True)
        return info

    uni_info = train_arm("uniform")
    uni_row = evaluate(held, "uniform_held", use_adapter=True)
    fs_info = train_arm("fs")
    fs_row = evaluate(held, "fs_held", use_adapter=True)

    flip_diff = analysis["flip_rate_fork"] - analysis["flip_rate_lock"]
    crit = {
        "C1_flip_diff>=0.10": bool(flip_diff >= 0.10),
        "C2_uniform_entropy<base": bool(uni_row["mean_entropy"] < base_row["mean_entropy"]),
        "C3_fs_acc>=uniform_acc": bool(fs_row["accuracy"] >= uni_row["accuracy"]),
        "C4_fs_entropy>uniform": bool(fs_row["mean_entropy"] > uni_row["mean_entropy"]),
        "C5_fs_acc>=base-0.02": bool(fs_row["accuracy"] >= base_row["accuracy"] - 0.02),
        "loss_decreases_both": bool(
            uni_info["loss_last10"] < uni_info["loss_first10"] and
            fs_info["loss_last10"] < fs_info["loss_first10"]),
    }
    ceiling = base_row["accuracy"] >= 0.95 or base_row["accuracy"] <= 0.10
    fork_bad = analysis["fork_frac"] < 0.05 or analysis["fork_frac"] > 0.80
    if ceiling or fork_bad:
        verdict = "INCONCLUSIVE"
    elif (crit["C1_flip_diff>=0.10"] and crit["C3_fs_acc>=uniform_acc"]
          and crit["C4_fs_entropy>uniform"] and crit["loss_decreases_both"]
          and (crit["C2_uniform_entropy<base"]
               or fs_row["accuracy"] > uni_row["accuracy"])):
        verdict = "SUPPORTED"
    elif ((flip_diff < 0 and fs_row["accuracy"] < uni_row["accuracy"]
           and fs_row["mean_entropy"] <= uni_row["mean_entropy"])
          or (fs_row["accuracy"] <= uni_row["accuracy"] - 0.05
              and fs_row["mean_entropy"] <= uni_row["mean_entropy"])):
        verdict = "NEGATIVE"
    else:
        verdict = "INCONCLUSIVE"
    SUMMARY.update({"criteria": crit, "flip_diff": round(flip_diff, 4),
                    "driver_verdict": verdict,
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    bank()
    print("SUMMARY", json.dumps({k: SUMMARY[k] for k in
          ("analysis", "criteria", "driver_verdict", "peak_vram_gb")}), flush=True)
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
