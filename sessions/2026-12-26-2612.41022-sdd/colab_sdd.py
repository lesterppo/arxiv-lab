#!/usr/bin/env python3
"""SDD (arXiv:2612.41022) bounded live test on Colab T4. See PREREG.md.

PostOpt-style per-option scoring head; label-only CE vs SDD (+ rationale NTP
via LM head, GT option only, templated rationale, no attention bottleneck --
disclosed). N=128/512, Qwen/Qwen3.5-9B NF4 manual LoRA r=16/alpha=32
(MODEL_ID/BATCH_EX env for fallback). Prints TRAIN_DONE last; flushes
/content/sdd_metrics.csv + /content/sdd_results.json after every arm.
"""
import csv, json, math, os, random, subprocess, sys, time, zlib
MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
BATCH_EX = int(os.environ.get("BATCH_EX", "4"))
OUT_CSV, OUT_JSON = "/content/sdd_metrics.csv", "/content/sdd_results.json"
R, SCALING, LAM = 16, 2.0, 1.0
EPOCHS = int(os.environ.get("EPOCHS", "3"))
N_SMALL = int(os.environ.get("N_SMALL", "128"))
N_LARGE = int(os.environ.get("N_LARGE", "512"))
N_HELD = int(os.environ.get("N_HELD", "240"))
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj")
T0 = time.time(); RESULTS = dict(model=MODEL, batch_ex=BATCH_EX, arms={}); ROWS = []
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

# ---------------- data (synthetic, seeded, disjoint) ----------------
LET = "ABCD"
def gen(n, seed, used):
    rng = random.Random(seed); out = []
    while len(out) < n:
        a, b = rng.randint(21, 98), rng.randint(21, 98)
        c, m, d = rng.randint(11, 49), rng.choice([13, 17, 19, 23, 29]), rng.randint(3, 9)
        key = (a, b, c, m, d)
        if key in used: continue
        used.add(key)
        p, s = a * b, a * b + c; r = s % m; t = r * d
        cand = [((a * b - c) % m) * d, ((a + b + c) % m) * d, r * (d + 1),
                ((s // m) % m) * d, r * max(d - 1, 1), ((a * b) % m) * d]
        rng.shuffle(cand); distr = []
        for v in cand:
            if v != t and v not in distr: distr.append(v)
            if len(distr) == 3: break
        if len(distr) < 3: continue
        opts = distr + [t]; rng.shuffle(opts); gold = opts.index(t)
        prefix = (f"State: a={a}, b={b}, c={c}, m={m}, d={d}.\n"
                  f"Question: Which option equals ((a*b+c) mod m)*d?\n"
                  f"Options: " + ", ".join(f"{LET[i]}={v}" for i, v in enumerate(opts)) + "\n")
        rationale = (f" {a}*{b}={p}. {p}+{c}={s}. {s} mod {m}={r}. "
                     f"{r}*{d}={t}. Choose {LET[gold]}.")
        out.append(dict(prefix=prefix, opts=opts, gold=gold, rationale=rationale))
    return out

def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    used = set(); train = gen(N_LARGE, 20261226, used); held = gen(N_HELD, 777026, used)
    RESULTS["example"] = dict(prefix=train[0]["prefix"], gold=train[0]["gold"],
                              rationale=train[0]["rationale"])
    import torch, torch.nn as nn, torch.nn.functional as F
    assert torch.cuda.is_available()
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "bitsandbytes", "accelerate"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
                   check=False)
    if os.environ.get("TRY_FLA"):
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                            "flash-linear-attention", "causal-conv1d"],
                           check=False)
        log("fla install rc", r.returncode)
    log("deps installed")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 device_map="auto")
    model.config.use_cache = False
    for p in model.parameters(): p.requires_grad_(False)
    backbone, lm_head = model.model, model.lm_head
    hidden_size = lm_head.in_features
    log(f"loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB hidden={hidden_size}")

    targets = {n: m for n, m in model.named_modules()
               if n.rsplit(".", 1)[-1] in TARGETS and hasattr(m, "in_features")}
    class AdapterLinear(nn.Module):
        def __init__(self, orig, di, do, seed):
            super().__init__(); self.orig = orig
            self.in_features, self.out_features = di, do
            g = torch.Generator().manual_seed(seed)
            a = torch.empty(R, di); nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            self.register_buffer("A", a)
            self.B = nn.Parameter(torch.zeros(do, R)); self.enabled = True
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
    log("wrappers", len(wrappers))
    head = nn.Linear(hidden_size, 1, bias=False).cuda().float()
    with torch.no_grad():
        head.weight.normal_(0, 1.0 / math.sqrt(hidden_size),
                            generator=torch.Generator(device="cuda").manual_seed(424242))
    init_head = head.weight.detach().clone()
    if not os.environ.get("NO_CKPT"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    # tokenize once: option rows + rationale rows
    def enc(s): return tok(s, add_special_tokens=False)["input_ids"]
    def prep(items):
        for it in items:
            it["rows"] = [enc(it["prefix"] + f"Option {LET[i]}={v}\nDecision:")
                          for i, v in enumerate(it["opts"])]
            rp = enc(it["prefix"] + f"Option {LET[it['gold']]}={it['opts'][it['gold']]}\nReasoning:")
            it["rat"] = rp + enc(it["rationale"]); it["rat_plen"] = len(rp)
    prep(train); prep(held)
    # permuted held: rotate options by 1 (gold shifts), rebuild rows
    held_perm = []
    for it in held:
        opts = it["opts"][1:] + it["opts"][:1]; gold = (it["gold"] - 1) % 4
        pre = it["prefix"].split("Options:")[0] + "Options: " + \
            ", ".join(f"{LET[i]}={v}" for i, v in enumerate(opts)) + "\n"
        held_perm.append(dict(rows=[enc(pre + f"Option {LET[i]}={v}\nDecision:")
                                    for i, v in enumerate(opts)], gold=gold))

    def pad(seqs):
        mx = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), mx), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), mx), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s); attn[i, :len(s)] = 1
        return ids.cuda(), attn.cuda(), [len(s) - 1 for s in seqs]

    def option_scores(items):
        seqs = [row for it in items for row in it["rows"]]
        ids, attn, last = pad(seqs)
        h = backbone(input_ids=ids, attention_mask=attn).last_hidden_state
        hl = h[torch.arange(len(seqs)), torch.tensor(last).cuda()].float()
        return head(hl).view(len(items), 4)

    @torch.no_grad()
    def evaluate(items):
        model.eval(); correct = 0
        for i in range(0, len(items), 16):
            batch = items[i:i+16]
            correct += int((option_scores(batch).argmax(1).cpu() ==
                            torch.tensor([it["gold"] for it in batch])).sum())
        return round(correct / len(items), 4)

    def reset():
        with torch.no_grad():
            for w in wrappers.values(): w.B.zero_(); w.enabled = True
            head.weight.copy_(init_head)

    def train_arm(tag, items, sdd):
        reset(); model.train(); torch.cuda.empty_cache()
        params = [dict(params=[w.B for w in wrappers.values()], lr=2e-4),
                  dict(params=[head.weight], lr=5e-4)]
        opt = torch.optim.AdamW(params, weight_decay=0.0)
        steps = 0; ce_sum = rat_sum = 0.0
        for ep in range(EPOCHS):
            order = list(range(len(items))); random.Random(9000 + ep).shuffle(order)
            for i in range(0, len(order), BATCH_EX):
                batch = [items[k] for k in order[i:i+BATCH_EX]]
                scores = option_scores(batch)
                loss = F.cross_entropy(scores, torch.tensor(
                    [it["gold"] for it in batch]).cuda())
                ce_sum += float(loss.detach())
                if sdd:
                    ids, attn, _ = pad([it["rat"] for it in batch])
                    h = backbone(input_ids=ids, attention_mask=attn).last_hidden_state
                    # logits only at rationale-predicting positions
                    pos, tgt = [], []
                    for bi, it in enumerate(batch):
                        for j in range(it["rat_plen"], len(it["rat"])):
                            pos.append((bi, j - 1)); tgt.append(it["rat"][j])
                    sel = h[[p[0] for p in pos], [p[1] for p in pos]]
                    logits = lm_head(sel).float()
                    rat = F.cross_entropy(logits, torch.tensor(tgt).cuda())
                    rat_sum += float(rat.detach()); loss = loss + LAM * rat
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [w.B for w in wrappers.values()] + [head.weight], 1.0)
                opt.step(); steps += 1
        acc, accp = evaluate(held), evaluate(held_perm)
        RESULTS["arms"][tag] = dict(n=len(items), sdd=sdd, steps=steps,
            train_ce=round(ce_sum / steps, 4),
            train_rat_ce=round(rat_sum / steps, 4) if sdd else None,
            held_acc=acc, held_perm_acc=accp,
            peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        ROWS.append(dict(arm=tag, **RESULTS["arms"][tag])); flush()
        log(tag, json.dumps(RESULTS["arms"][tag]))

    reset()
    base_acc = evaluate(held)
    RESULTS["base_held_acc"] = base_acc
    ROWS.append(dict(arm="base", held_acc=base_acc)); flush(); log("base", base_acc)
    train_arm(f"label_n{N_SMALL}", train[:N_SMALL], False)
    train_arm(f"sdd_n{N_SMALL}", train[:N_SMALL], True)
    train_arm(f"label_n{N_LARGE}", train, False)
    train_arm(f"sdd_n{N_LARGE}", train, True)
    RESULTS["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    flush(); log("ALL ARMS DONE", json.dumps(RESULTS["arms"]))
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
