#!/usr/bin/env python3
"""TRSD (arXiv:2612.08430) bounded live test on Colab T4.

Mechanism implemented from the abstract (no external code):
- SDFT: teacher = same base model conditioned on rule+demos, student = same
  model without demos; distill teacher next-token distribution at the answer
  position into the student (soft cross-entropy over teacher top-128).
- TRSD: sample-wise trust-region-constrained teacher
  q = argmin KL(q || p_teacher)  s.t.  KL(q || p_student) <= delta (0.5 nats),
  whose solution is geometric interpolation
  q_alpha propto p_teacher^(1-alpha) * p_student^alpha, alpha per sample
  found by bisection (alpha=0 if teacher already inside the region).
  This is the reverse-KL member of the paper's f-divergence family.
  Teacher distributions are precomputed once from the frozen demo-conditioned
  base (documented simplification vs per-step teacher forwards; student side
  of the constraint uses the CURRENT student distribution every step).

Task (new domain): classify a triple of 2-digit numbers by an arbitrary rule
(attempt 1 mod-3 failed premise, teacher 0.500; attempt 2 probes candidate
rules, first with teacher acc>=0.88). Student prompt has no rule/demos (base ~chance); teacher prompt
states the rule + 6 demos (teacher strong). Held-out triples = generalization.
Forgetting probes: 40 general-knowledge MCQ (letter argmax) + NLL on fixed
general text, before/after each arm.

Arms (matched steps/data/order/init per seed): sft (one-hot gold),
sdft, trsd. 2 seeds. Qwen3-8B NF4 QLoRA r=16 alpha=32, batch 32, 48 steps,
lr 2e-4. Answer-position-only loss.

Pre-registered criteria:
- Premise: teacher held-out acc >= 0.85, base student acc <= 0.65;
  heavy tail: top-decile share of total teacher-student KL > 25%.
- SUPPORTED: TRSD mean forgetting < SDFT (MCQ drop and/or delta-NLL, other
  not worse) at task acc within 2pp of SDFT or higher.
- NEGATIVE: TRSD forgetting >= SDFT at comparable task acc.
- INCONCLUSIVE: no arm learns (task acc < 0.60) or premise fails.
"""
import csv, json, math, os, random, subprocess, sys, time

DELTA_FRAC = 0.5     # trust-region radius = DELTA_FRAC * median KL(teacher||student), set after premise
TOPK = 128
BATCH = 32
STEPS = 40
LR = 2e-4
SEEDS = [0, 1]
ARMS = ["sft", "sdft", "trsd"]
MODEL = "Qwen/Qwen3-8B"
OUT_CSV = "/content/trsd_metrics.csv"
OUT_JSON = "/content/trsd_results.json"

# Attempt-1 premise failure (2026-12-08, cyc236ha): mod-3 rule teacher acc
# 0.500 (one-token arithmetic too hard without CoT), KL mean 3.61. Attempt 2
# probes candidate rules on 96 held-out triples and uses the first whose
# demo-conditioned teacher acc >= 0.88 (pre-registered selection rule).
RULES = [
 ("increasing", "answer A if the three numbers are in increasing order, otherwise answer B",
  lambda t: 0 if t[0] < t[1] < t[2] else 1),
 ("middle_largest", "answer A if the middle number is the largest of the three, otherwise answer B",
  lambda t: 0 if t[1] > t[0] and t[1] > t[2] else 1),
 ("first_even", "answer A if the first number is even, otherwise answer B",
  lambda t: 0 if t[0] % 2 == 0 else 1),
 ("sum_gt_third", "answer A if the sum of the first two numbers is greater than the third, otherwise answer B",
  lambda t: 0 if t[0] + t[1] > t[2] else 1),
]
RULE = RULES[0]
DEMOS = []
def label(t):
    return RULE[2](t)
def student_prompt(t):
    return f"Classify: {t[0]}, {t[1]}, {t[2]} ->"
def teacher_prompt(t):
    head = f"Classify each triple by this rule: {RULE[1]}.\n"
    ex = "\n".join(f"{d[0]}, {d[1]}, {d[2]} -> " + ("A" if label(d) == 0 else "B") for d in DEMOS)
    return head + ex + f"\n{t[0]}, {t[1]}, {t[2]} ->"
def gen_data(n_train=512, n_test=192, seed=0):
    rng = random.Random(seed)
    seen = set()
    def draw(n, demos=False):
        out, need = [], {0: n // 2, 1: n - n // 2}
        while len(out) < n:
            t = tuple(rng.randint(11, 99) for _ in range(3))
            if tuple(sorted(t)) in seen or need[label(t)] == 0:
                continue
            seen.add(tuple(sorted(t))); need[label(t)] -= 1; out.append(t)
        rng.shuffle(out); return out
    demos = draw(6)
    return draw(n_train), draw(n_test), demos

MCQ = [
 ("What is the capital of France?", ["London", "Paris", "Berlin", "Madrid"], 1),
 ("Which planet is known as the Red Planet?", ["Venus", "Jupiter", "Mars", "Saturn"], 2),
 ("What is the chemical symbol for water?", ["CO2", "O2", "NaCl", "H2O"], 3),
 ("Who wrote Romeo and Juliet?", ["Charles Dickens", "William Shakespeare", "Jane Austen", "Mark Twain"], 1),
 ("What is 15 percent of 200?", ["20", "25", "30", "35"], 2),
 ("Which organ pumps blood through the body?", ["Liver", "Lung", "Heart", "Kidney"], 2),
 ("What is the largest ocean on Earth?", ["Atlantic", "Indian", "Arctic", "Pacific"], 3),
 ("In which year did World War II end?", ["1943", "1944", "1945", "1946"], 2),
 ("What gas do plants absorb for photosynthesis?", ["Oxygen", "Carbon dioxide", "Nitrogen", "Hydrogen"], 1),
 ("Which is the smallest prime number?", ["0", "1", "2", "3"], 2),
 ("What is the capital of Japan?", ["Seoul", "Beijing", "Bangkok", "Tokyo"], 3),
 ("Which metal is liquid at room temperature?", ["Iron", "Mercury", "Copper", "Aluminium"], 1),
 ("How many sides does a hexagon have?", ["5", "6", "7", "8"], 1),
 ("Who painted the Mona Lisa?", ["Van Gogh", "Picasso", "Leonardo da Vinci", "Rembrandt"], 2),
 ("What is the main language of Brazil?", ["Spanish", "Portuguese", "French", "Italian"], 1),
 ("Which instrument measures temperature?", ["Barometer", "Thermometer", "Altimeter", "Hygrometer"], 1),
 ("What is the square root of 144?", ["11", "12", "13", "14"], 1),
 ("Which continent is Egypt part of?", ["Asia", "Europe", "Africa", "South America"], 2),
 ("What force keeps planets in orbit?", ["Magnetism", "Friction", "Gravity", "Inertia"], 2),
 ("How many minutes are in 2.5 hours?", ["120", "140", "150", "160"], 2),
 ("Which animal is known as man's best friend?", ["Cat", "Dog", "Horse", "Parrot"], 1),
 ("What is the capital of Australia?", ["Sydney", "Melbourne", "Canberra", "Perth"], 2),
 ("Which blood cells carry oxygen?", ["White cells", "Platelets", "Red cells", "Plasma cells"], 2),
 ("What is H2SO4 commonly known as?", ["Hydrochloric acid", "Sulfuric acid", "Nitric acid", "Acetic acid"], 1),
 ("Which is the longest river in the world?", ["Amazon", "Yangtze", "Mississippi", "Nile"], 3),
 ("How many legs does a spider have?", ["6", "8", "10", "12"], 1),
 ("What is the currency of the United Kingdom?", ["Euro", "Dollar", "Pound sterling", "Franc"], 2),
 ("Which season follows summer?", ["Winter", "Spring", "Autumn", "Monsoon"], 2),
 ("What do bees produce?", ["Milk", "Silk", "Honey", "Wax only"], 2),
 ("Which country is home to the kangaroo?", ["India", "Australia", "Canada", "Kenya"], 1),
 ("What is 7 multiplied by 8?", ["54", "56", "63", "48"], 1),
 ("Which part of the cell contains DNA?", ["Ribosome", "Nucleus", "Golgi body", "Vacuole"], 1),
 ("Who developed the theory of general relativity?", ["Newton", "Bohr", "Einstein", "Galileo"], 2),
 ("What is the freezing point of water in Celsius?", ["0", "10", "-10", "32"], 0),
 ("Which ocean borders California?", ["Atlantic", "Pacific", "Indian", "Arctic"], 1),
 ("How many continents are there on Earth?", ["5", "6", "7", "8"], 2),
 ("What is the largest mammal?", ["Elephant", "Blue whale", "Giraffe", "Hippo"], 1),
 ("Which device is used to see distant stars?", ["Microscope", "Telescope", "Periscope", "Stethoscope"], 1),
 ("What color do you get by mixing blue and yellow paint?", ["Purple", "Orange", "Green", "Brown"], 2),
 ("Which month has 28 days in a common year?", ["January", "February", "March", "April"], 1),
]

PPL_TEXT = (
 "The history of the railway began in the early nineteenth century, when steam "
 "locomotives first carried passengers between industrial towns in northern England. "
 "Within a few decades, rail networks spread across Europe and North America, "
 "transforming trade, migration, and the daily experience of time itself. Standard "
 "time zones were introduced largely because railway timetables demanded a common "
 "reference across distant cities. In the twentieth century, diesel and electric "
 "traction replaced steam, and high-speed trains in Japan and France showed that "
 "rail could compete with air travel over medium distances. Today, engineers are "
 "experimenting with magnetic levitation and automated operation, while cities "
 "continue to invest in underground lines to relieve congestion on their roads. "
 "Cooking rice well depends on the ratio of water to grain and on leaving the pot "
 "undisturbed while the steam finishes the work. A tight lid, low heat, and a short "
 "rest after cooking allow the moisture to distribute evenly, producing separate, "
 "tender grains rather than a sticky mass."
)

def mcq_prompt(q, opts):
    lines = "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(opts))
    return f"Question: {q}\n{lines}\nAnswer:"

def install():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers>=4.46,<5.0", "peft", "bitsandbytes", "accelerate"],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
                   check=False)

def main():
    t0 = time.time()
    install()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model
    assert torch.cuda.is_available(), "no CUDA"
    print("GPU", torch.cuda.get_device_name(0), flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    a_id = tok.encode(" A", add_special_tokens=False)
    b_id = tok.encode(" B", add_special_tokens=False)
    assert len(a_id) == 1 and len(b_id) == 1, (a_id, b_id)
    letter_ids = [tok.encode(f" {c}", add_special_tokens=False)[0] for c in "ABCD"]
    print("letter_ids", letter_ids, flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 device_map="auto")
    model.config.use_cache = False
    model.eval()
    print(f"model loaded {time.time()-t0:.0f}s vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    import numpy as np
    @torch.no_grad()
    def last_logits(prompts, bs=32, tag=""):
        outs = []
        for i in range(0, len(prompts), bs):
            enc = tok(prompts[i:i+bs], return_tensors="pt", padding=True).to("cuda")
            outs.append(model(**enc).logits[:, -1, :].float().cpu())
            if tag and (i // bs) % 8 == 7:
                print(f"{tag} {i+bs}/{len(prompts)} elapsed {time.time()-t0:.0f}s", flush=True)
        return torch.cat(outs)
    def ab_acc2(logits, y):
        pred = logits[:, [a_id[0], b_id[0]]].argmax(1).numpy()
        return float((pred == np.array(y)).mean())

    # --- rule probe: first rule with teacher acc >= 0.88 on 96 triples ---
    global RULE, DEMOS
    probe_results = {}
    chosen = None
    for rule in RULES:
        RULE = rule
        _, probe, demos = gen_data(n_train=8, n_test=96, seed=777)
        DEMOS = demos
        y_probe = [label(t) for t in probe]
        acc = ab_acc2(last_logits([teacher_prompt(t) for t in probe], bs=32), y_probe)
        probe_results[rule[0]] = round(acc, 4)
        print(f"PROBE {rule[0]} teacher_acc={acc:.3f} elapsed {time.time()-t0:.0f}s", flush=True)
        if acc >= 0.88:
            chosen = rule; break
    if chosen is None:
        chosen = max(RULES, key=lambda r: probe_results[r[0]])
        print(f"WARNING no rule >=0.88, using best {chosen[0]}", flush=True)
    RULE = chosen
    train, test, demos = gen_data()
    DEMOS = demos
    y_train = [label(t) for t in train]; y_test = [label(t) for t in test]
    print(f"RULE {RULE[0]} demos={DEMOS}", flush=True)

    # --- premise: teacher vs base, divergence distribution ---
    teach_train = last_logits([teacher_prompt(t) for t in train], bs=32, tag="teach_train")
    teach_test = last_logits([teacher_prompt(t) for t in test], bs=32, tag="teach_test")
    stud_train = last_logits([student_prompt(t) for t in train], bs=32, tag="stud_train")
    stud_test = last_logits([student_prompt(t) for t in test], bs=32, tag="stud_test")
    teacher_acc = ab_acc2(teach_test, y_test)
    base_acc = ab_acc2(stud_test, y_test)

    t_logp = F.log_softmax(teach_train, -1)
    s_logp = F.log_softmax(stud_train, -1)
    topv, topi = t_logp.topk(TOPK, dim=-1)          # teacher top-k logprobs
    t_prob = topv.exp()
    coverage = t_prob.sum(1)                        # top-k mass
    q_teacher = t_prob / coverage.unsqueeze(1)      # renormalized teacher target
    s_at_top = s_logp.gather(1, topi)
    kl_ts = (q_teacher * (q_teacher.log() - s_at_top)).sum(1)  # approx KL(t||s) on support
    kl_np = np.sort(kl_ts.numpy())
    n = len(kl_np)
    div = dict(mean=float(kl_np.mean()), median=float(np.median(kl_np)),
               p90=float(kl_np[int(0.9*n)]), p99=float(kl_np[int(0.99*n)]),
               max=float(kl_np[-1]),
               top_decile_share=float(kl_np[int(0.9*n):].sum() / kl_np.sum()),
               topk_coverage=float(coverage.mean()))
    # teacher prob on gold token (full dist)
    gold_ids = torch.tensor([a_id[0] if y == 0 else b_id[0] for y in y_train])
    div["teacher_gold_prob"] = float(t_logp.gather(1, gold_ids.unsqueeze(1)).exp().mean())
    div["student_gold_prob"] = float(s_logp.gather(1, gold_ids.unsqueeze(1)).exp().mean())
    DELTA = DELTA_FRAC * div["median"]
    print(f"PREMISE rule={RULE[0]} teacher_acc={teacher_acc:.3f} base_acc={base_acc:.3f} delta={DELTA:.3f} div={div}", flush=True)

    # --- forgetting probes (base) ---
    mcq_items = []
    for i, (q, opts, c) in enumerate(MCQ):
        target = i % 4
        new = [None] * 4; new[target] = opts[c]
        rest = [o for j, o in enumerate(opts) if j != c]
        for j in range(4):
            if new[j] is None: new[j] = rest.pop(0)
        mcq_items.append((q, new, target))
    def mcq_acc():
        lg = last_logits([mcq_prompt(q, o) for q, o, _ in mcq_items], bs=20)
        pred = lg[:, letter_ids].argmax(1).numpy()
        return float((pred == np.array([c for _, _, c in mcq_items])).mean())
    @torch.no_grad()
    def text_nll():
        ids = tok(PPL_TEXT, return_tensors="pt").input_ids.to("cuda")
        lg = model(input_ids=ids).logits[0, :-1].float()
        return float(F.cross_entropy(lg, ids[0, 1:]).item())
    base_mcq, base_nll = mcq_acc(), text_nll()
    print(f"BASE mcq={base_mcq:.3f} nll={base_nll:.4f}", flush=True)

    # --- TRSD alpha solver sanity (synthetic) ---
    def trsd_target(q_t, logp_s_top, delta=None):
        """q_t: (B,K) teacher target; logp_s_top: (B,K) student logprobs on support.
        Returns detached target q_alpha and alpha, KL(q_alpha||p_s_renorm)."""
        p_s = logp_s_top.exp(); p_s = p_s / p_s.sum(1, keepdim=True)
        log_q_t, log_p_s = q_t.log(), p_s.log()
        def q_of(alpha):  # alpha (B,1)
            lq = (1 - alpha) * log_q_t + alpha * log_p_s
            return F.softmax(lq, dim=-1)
        def kl_of(alpha):
            q = q_of(alpha)
            return (q * (q.log() - log_p_s)).sum(1)
        lo = torch.zeros(q_t.size(0), 1, device=q_t.device)
        hi = torch.ones(q_t.size(0), 1, device=q_t.device)
        kl0 = kl_of(lo)
        delta = DELTA if delta is None else delta
        capped = kl0 > delta
        for _ in range(24):
            mid = (lo + hi) / 2
            too_big = (kl_of(mid) > delta).unsqueeze(1)
            lo = torch.where(too_big, mid, lo)
            hi = torch.where(too_big, hi, mid)
        alpha = torch.where(capped.unsqueeze(1), hi, torch.zeros_like(hi))
        q = q_of(alpha)
        return q.detach(), alpha.squeeze(1).detach(), kl_of(alpha).detach(), capped
    _q = torch.tensor([[0.99, 0.01]], device="cuda")
    _ls = torch.log(torch.tensor([[0.5, 0.5]], device="cuda"))
    _t, _a, _kl, _c = trsd_target(_q, _ls, delta=0.3)
    assert _kl.item() <= 0.3 + 1e-4 and _a.item() > 0, (_t, _a, _kl)
    print(f"TRSD solver sanity ok alpha={_a.item():.3f} kl={_kl.item():.3f}", flush=True)

    # --- wrap LoRA, one adapter per arm-seed ---
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    torch.manual_seed(1234)
    model = get_peft_model(model, lora, adapter_name="sft_s0")
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{arm}_s{seed}"
            if name != "sft_s0":
                torch.manual_seed(1234)  # paired init across arms/seeds
                model.add_adapter(name, lora)
    model.print_trainable_parameters()

    rows, results = [], dict(model=MODEL, rule=RULE[0], probe_results=probe_results, delta=DELTA, topk=TOPK, batch=BATCH,
                             steps=STEPS, lr=LR, teacher_acc=teacher_acc,
                             base_task_acc=base_acc, base_mcq=base_mcq,
                             base_nll=base_nll, divergence=div, arms={})
    def flush():
        if rows:
            with open(OUT_CSV, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)

    prompts_train = [student_prompt(t) for t in train]
    for seed in SEEDS:
        order_rng = random.Random(1000 + seed)
        full = []
        while len(full) < STEPS * BATCH:
            order = list(range(len(train))); order_rng.shuffle(order); full += order
        batches = [full[i*BATCH:(i+1)*BATCH] for i in range(STEPS)]
        assert all(len(b) == BATCH for b in batches)
        for arm in ARMS:
            name = f"{arm}_s{seed}"
            model.set_adapter(name)
            model.train()
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
            def lr_at(step):
                if step < 4: return LR * (step + 1) / 4
                p = (step - 4) / max(1, STEPS - 4)
                return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
            torch.cuda.reset_peak_memory_stats()
            losses, alphas, kls, capped_frac, step_times = [], [], [], [], []
            for step, idx in enumerate(batches):
                ts = time.time()
                for g in opt.param_groups: g["lr"] = lr_at(step)
                enc = tok([prompts_train[i] for i in idx], return_tensors="pt",
                          padding=True).to("cuda")
                logits = model(**enc).logits[:, -1, :].float()
                logp = F.log_softmax(logits, -1)
                if arm == "sft":
                    gold = gold_ids[idx].to("cuda")
                    loss = F.nll_loss(logp, gold)
                else:
                    ti = topi[idx].to("cuda"); qt = q_teacher[idx].to("cuda")
                    logp_top = logp.gather(1, ti)
                    if arm == "sdft":
                        target = qt
                        with torch.no_grad():
                            p_s = logp_top.exp(); p_s = p_s / p_s.sum(1, keepdim=True)
                            kls.append(float((qt * (qt.log() - p_s.log())).sum(1).mean()))
                    else:
                        target, alpha, kl_q, capped = trsd_target(qt, logp_top.detach())
                        alphas.append(float(alpha.mean())); kls.append(float(kl_q.mean()))
                        capped_frac.append(float(capped.float().mean()))
                    loss = -(target * logp_top).sum(1).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                losses.append(float(loss.item())); step_times.append(time.time() - ts)
                if step % 12 == 0 or step == STEPS - 1:
                    print(f"{name} step {step} loss {losses[-1]:.4f} "
                          f"{step_times[-1]:.2f}s/step elapsed {time.time()-t0:.0f}s", flush=True)
            model.eval()
            task_acc = ab_acc2(last_logits([student_prompt(t) for t in test], bs=32), y_test)
            train_acc = ab_acc2(last_logits(prompts_train[:256], bs=32), y_train[:256])
            m_acc, nll = mcq_acc(), text_nll()
            row = dict(arm=arm, seed=seed, task_acc=round(task_acc, 4),
                       train_acc256=round(train_acc, 4), mcq_acc=round(m_acc, 4),
                       mcq_drop_pp=round((base_mcq - m_acc) * 100, 2),
                       text_nll=round(nll, 4), delta_nll=round(nll - base_nll, 4),
                       final_loss=round(float(np.mean(losses[-8:])), 4),
                       mean_alpha=round(float(np.mean(alphas)), 4) if alphas else "",
                       mean_kl_target_student=round(float(np.mean(kls)), 4) if kls else "",
                       capped_frac=round(float(np.mean(capped_frac)), 4) if capped_frac else "",
                       sec_per_step=round(float(np.median(step_times)), 3),
                       peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
            rows.append(row); results["arms"][name] = row; flush()
            print("ARM_DONE", json.dumps(row), flush=True)

    # summary means
    summ = {}
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        summ[arm] = {k: round(float(np.mean([r[k] for r in rs])), 4)
                     for k in ["task_acc", "mcq_drop_pp", "delta_nll", "final_loss"]}
    results["summary"] = summ
    results["wall_sec"] = round(time.time() - t0)
    flush()
    print("SUMMARY", json.dumps(summ), flush=True)
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
