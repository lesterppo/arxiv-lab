#!/usr/bin/env python3
"""CoLES (arXiv:2612.40958) bounded live test on Colab T4. See PREREG.md.

Sequential shared-LoRA forgetting (T1->T2->T3) vs joint LoRA at equal
budget, plus format-neutral probe for format hijacking. 3 synthetic tasks,
distinct output formats, 450 train/80 held-out each, exact-match greedy.
Qwen/Qwen3.5-9B NF4 manual LoRA r=16/alpha=32 (MODEL_ID env for fallback).
Prints TRAIN_DONE last; flushes /content/coles_metrics.csv +
/content/coles_results.json after every stage/arm.
"""
import csv, json, math, os, random, string, subprocess, sys, time, zlib
MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV, OUT_JSON = "/content/coles_metrics.csv", "/content/coles_results.json"
R, SCALING, LR = 16, 2.0, 2e-4
TARGETS = ("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj")
N_TRAIN, N_EVAL, EPOCHS = 450, 80, 2
BS = int(os.environ.get('BATCH_SIZE', '16'))  # fallback shrink: 8
T0 = time.time(); RESULTS = dict(model=MODEL, stages={}); ROWS = []
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
def flush():
    if ROWS:
        fields = []
        for r in ROWS:
            for k in r:
                if k not in fields: fields.append(k)
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(ROWS)
    json.dump(RESULTS, open(OUT_JSON, "w"), indent=2)

# ---------------- data (synthetic, seeded, disjoint train/eval) ----------------
SUFFIX = {"ka": "ANIMAL", "mi": "PLANT", "ru": "TOOL", "se": "PLACE"}
NAMES = ["ana","bob","cy","dee","eli","fay","gil","hal","ivy","jon","kim","leo",
         "mia","ned","ora","pam","rex","sue","tom","uma","val","wes","xia","yul"]
CITIES = ["oslo","lima","cairo","perth","quito","rabat","suva","tbilisi","ulaan",
          "varna","wuhan","xian","york","zagreb","adana","busan","cusco","dakar"]
def gen_tasks(seed, n, used):
    rng = random.Random(seed); tasks = {1: [], 2: [], 3: []}
    while len(tasks[1]) < n:
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        if (1, a, b) in used: continue
        used.add((1, a, b)); rev = str(a + b)[::-1]
        tasks[1].append(dict(
            prompt=f"CALC: {a} + {b} =\nRESULT:", completion=f" {rev}", content=rev,
            neutral=f"Question: Compute {a} + {b}, then reverse the digits of the sum.\nAnswer:"))
    while len(tasks[2]) < n:
        stem = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(4, 6)))
        suf = rng.choice(list(SUFFIX)); word = stem + suf
        if (2, word) in used: continue
        used.add((2, word)); lab = SUFFIX[suf]
        tasks[2].append(dict(
            prompt=f"CLASSIFY: {word}\nLABEL:", completion=f" [{lab}]", content=lab,
            neutral=(f"Question: What category is the word {word}? "
                     f"Answer with one word: ANIMAL, PLANT, TOOL, or PLACE.\nAnswer:")))
    while len(tasks[3]) < n:
        code = "".join(rng.choice(string.ascii_uppercase) for _ in range(2)) + \
               f"{rng.randint(10, 99)}"
        name, city = rng.choice(NAMES), rng.choice(CITIES)
        if (3, code, name, city) in used: continue
        used.add((3, code, name, city))
        fields = [f"name={name}", f"city={city}", f"code={code}"]
        rng.shuffle(fields); rec = "; ".join(fields)
        tasks[3].append(dict(
            prompt=f"RECORD: {rec}\nEXTRACT code:", completion=f" <CODE: {code}>",
            content=code,
            neutral=f"Question: In the record {rec}, what is the code?\nAnswer:"))
    return tasks

def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    used = set()
    train = gen_tasks(20261225, N_TRAIN, used)
    held = gen_tasks(777001, N_EVAL, used)
    RESULTS["examples"] = {str(t): train[t][0] for t in (1, 2, 3)}
    import torch, torch.nn as nn, torch.nn.functional as F
    assert torch.cuda.is_available()
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "bitsandbytes", "accelerate"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
                   check=False)
    log("deps installed")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 device_map="auto")
    model.config.use_cache = True
    for p in model.parameters(): p.requires_grad_(False)
    log(f"loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    # ---- manual LoRA wrappers (same init every arm, as 2026-12-24 driver) ----
    targets = {n: m for n, m in model.named_modules()
               if n.rsplit(".", 1)[-1] in TARGETS and hasattr(m, "in_features")}
    class AdapterLinear(nn.Module):
        def __init__(self, orig, di, do, seed):
            super().__init__(); self.orig = orig
            self.in_features, self.out_features = di, do
            gg = torch.Generator().manual_seed(seed)
            a = torch.empty(R, di); nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gg)
            self.A = nn.Parameter(a); self.B = nn.Parameter(torch.zeros(do, R))
            self.enabled = True
        def forward(self, x):
            y = self.orig(x)
            if not self.enabled: return y
            return y + (SCALING * F.linear(F.linear(x.float(), self.A), self.B)).to(y.dtype)
    wrappers = {}
    for name, mod in list(targets.items()):
        pn, _, child = name.rpartition(".")
        parent = model.get_submodule(pn) if pn else model
        wrap = AdapterLinear(mod, mod.in_features, mod.out_features,
                             70000 + (zlib.crc32(name.encode()) % 100000)).cuda()
        setattr(parent, child, wrap); wrappers[name] = wrap
    init_A = {n: w.A.detach().clone() for n, w in wrappers.items()}
    log("wrappers", len(wrappers))
    def set_enabled(v):
        for w in wrappers.values(): w.enabled = v
    def reset_adapter():
        with torch.no_grad():
            for n, w in wrappers.items():
                w.A.copy_(init_A[n]); w.B.zero_()

    @torch.no_grad()
    def evaluate(neutral=False):
        """Per-task exact + content-contains acc on held-out set."""
        model.eval(); tok.padding_side = "left"
        out = {}
        for t in (1, 2, 3):
            items = held[t]; exact = contains = 0; samples = []
            for i in range(0, len(items), 20):
                batch = items[i:i+20]
                prompts = [(p["neutral"] if neutral else p["prompt"]) for p in batch]
                enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
                gen = model.generate(**enc, max_new_tokens=12, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
                for j, p in enumerate(batch):
                    txt = tok.decode(gen[j][enc["input_ids"].shape[1]:],
                                     skip_special_tokens=True)
                    first = txt.strip().split("\n")[0].strip() if txt.strip() else ""
                    want = p["content"] if neutral else p["completion"].strip()
                    exact += int(first == want)
                    contains += int(p["content"] in txt)
                    if len(samples) < 3: samples.append(txt.strip()[:60])
            out[t] = dict(exact=round(exact / len(items), 4),
                          contains=round(contains / len(items), 4), samples=samples)
        return out

    def record(stage, neutral=False):
        res = evaluate(neutral=neutral)
        key = stage + ("_neutral" if neutral else "")
        RESULTS["stages"][key] = {str(t): res[t] for t in res}
        for t in (1, 2, 3):
            ROWS.append(dict(stage=key, task=t, exact=res[t]["exact"],
                             contains=res[t]["contains"],
                             elapsed_s=round(time.time() - T0, 1)))
        flush()
        log(key, {t: (res[t]["exact"], res[t]["contains"]) for t in res})
        return res

    eos = tok.eos_token_id
    def train_on(examples, label):
        torch.cuda.empty_cache()
        set_enabled(True); model.train(); model.config.use_cache = False
        params = [w.A for w in wrappers.values()] + [w.B for w in wrappers.values()]
        opt = torch.optim.AdamW(params, lr=LR)
        steps = 0; loss_sum = 0.0; t_start = time.time()
        for ep in range(EPOCHS):
            order = list(range(len(examples)))
            random.Random(5000 + ep).shuffle(order)
            for i in range(0, len(order), BS):
                batch = [examples[k] for k in order[i:i+BS]]
                seqs, labels = [], []
                for p in batch:
                    pids = tok(p["prompt"], add_special_tokens=False)["input_ids"]
                    cids = tok(p["completion"], add_special_tokens=False)["input_ids"] + [eos]
                    seqs.append(pids + cids)
                    labels.append([-100] * len(pids) + cids)
                mx = max(len(s) for s in seqs)
                input_ids = torch.tensor(
                    [s + [tok.pad_token_id] * (mx - len(s)) for s in seqs]).cuda()
                lab = torch.tensor(
                    [s + [-100] * (mx - len(s)) for s in labels]).cuda()
                attn = (input_ids != tok.pad_token_id).long()
                out = model(input_ids=input_ids, attention_mask=attn, labels=lab)
                out.loss.backward(); opt.step(); opt.zero_grad()
                loss_sum += out.loss.item(); steps += 1
        model.config.use_cache = True
        log(f"trained {label}: steps {steps} mean_loss {loss_sum/steps:.4f} "
            f"{time.time()-t_start:.0f}s vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")
        RESULTS["stages"].setdefault("train", {})[label] = dict(
            steps=steps, mean_loss=round(loss_sum / steps, 4),
            seconds=round(time.time() - t_start, 1))
        flush()

    # ---- base ----
    set_enabled(False)
    record("base"); record("base", neutral=True)

    # ---- arm 1: sequential T1->T2->T3 ----
    reset_adapter()
    for t in (1, 2, 3):
        train_on(train[t], f"seq_T{t}")
        record(f"seq_after_T{t}")
    record("seq_after_T3", neutral=True)

    # ---- arm 2: joint ----
    reset_adapter()
    union = train[1] + train[2] + train[3]
    random.Random(4242).shuffle(union)
    train_on(union, "joint")
    record("joint_final"); record("joint_final", neutral=True)

    RESULTS["elapsed_s"] = round(time.time() - T0, 1)
    RESULTS["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    flush()
    log("ALL STAGES DONE elapsed", RESULTS["elapsed_s"])
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
