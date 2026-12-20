#!/usr/bin/env python3
"""MARINER (arXiv:2612.28402) bounded live test on Colab T4.

Paper claim: upweighting a small high-quality source helps until
repetition makes the model overfit, so task loss vs source weight is
non-monotonic (falls then rises); log-linear data-mixing models are
monotonic in source weight and cannot represent this, while MARINER
(benefit that levels off + harm that grows with repetition) predicts
mixture performance better and needs no repetition caps.

Operationalization (bounded proxy, from abstract): two sources.
 A = small source, 16 nonce clinic-code -> group mappings (must be
     memorized; held-out uses unseen templates for the same codes).
 B = large source, 512 templated arithmetic items (held-out: new
     numbers). Fixed budget 160 examples/arm (20 steps x batch 8);
 A fraction w in {0, 1/16, 1/8, 1/4, 1/2, 3/4, 1}, so A repetitions
 r_A = 10w in {0, .625, 1.25, 2.5, 5, 7.5, 10}. Answer-token CE on
 held A and held B; objective L = 0.5*(CE_A + CE_B).
Model: Qwen/Qwen3.5-9B NF4 QLoRA, manual LoRA r=16 alpha=32, A frozen
/ B trains (disclosed simplification, same as recent sessions).
Fallback if BLOCKED: Qwen/Qwen3-8B via MODEL_ID (standing rule).
Identical init; per-arm data order seeded identically in structure.

PREREGISTRATION (fixed before launch, 2026-12-20):
 Fit on w in {0,1/16,1/4,1}, predict held mixtures {1/8,1/2,3/4}:
  log-linear: L = a + b*log(w+1/32)            (monotonic)
  MARINER   : L = c - A*(1-exp(-k*r_A)) + H*max(0,log r_A)^2,
              k by grid, A,H >= 0 by projection (fit in analysis.py)
 Criteria (exactly one verdict):
  INCONCLUSIVE = best-arm L drop from base < 0.20, or arm L range
                 < 0.05 (mixture not binding).
  SUPPORTED = (i) repetition harm: CE_A at r_A=10 exceeds min CE_A
              over arms by >= 0.05 (more A data, worse held A), AND
              (ii) MARINER held-mixture RMSE < log-linear RMSE.
  NEGATIVE = no repetition harm (CE_A min at r_A=10 within 0.01)
              AND log-linear RMSE <= MARINER RMSE.
  PARTIAL = exactly one of (i)/(ii) holds.
 Prints TRAIN_DONE last; writes /content/mariner_metrics.csv +
 /content/mariner_results.json after each arm.
"""
import csv, json, math, os, random, subprocess, sys, time, zlib

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV, OUT_JSON = "/content/mariner_metrics.csv", "/content/mariner_results.json"
BATCH, LR, STEPS = 8, 3e-4, 20
R, SCALING = 16, 2.0
TARGETS = ("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")
WS = [0.0, 1/16, 1/8, 1/4, 1/2, 3/4, 1.0]
T0 = time.time()
RESULTS = dict(model=MODEL, batch=BATCH, steps=STEPS, lr=LR, r=R, arms={})
ROWS = []

def build_data():
    rng = random.Random(20261220)
    syl = ["zor","quin","mav","sel","tor","ulm","fen","orl","bra","kel",
           "dra","nov","pel","gar","hil","jun","vex","wun","yap","zis"]
    suf = ["a","en","ik","or","um","esh","alt","und"]
    codes, used = [], set()
    while len(codes) < 16:
        w = rng.choice(syl)+rng.choice(syl)+rng.choice(suf)
        if w not in used: used.add(w); codes.append(w)
    groups = ["amber","cobalt","ivory","scarlet"]
    mapping = {c: groups[i % 4] for i, c in enumerate(codes)}
    rng.shuffle(codes)
    train_a = [(f"Clinic code {c} belongs to group", " "+mapping[c]) for c in codes]
    held_a = []
    for c in codes:
        held_a.append((f"Which group contains clinic code {c}? Group", " "+mapping[c]))
        held_a.append((f"Registry entry {c}: assigned group is", " "+mapping[c]))
    def arith(n, seed):
        r = random.Random(seed); out = []
        for _ in range(n):
            op = r.choice(["+","-","x"])
            if op == "x": a, b = r.randint(3,19), r.randint(3,12); v = a*b
            elif op == "-": a, b = r.randint(20,99), r.randint(3,19); v = a-b
            else: a, b = r.randint(13,89), r.randint(13,89); v = a+b
            out.append((f"Compute {a} {op} {b} =", " "+str(v)))
        return out
    return train_a, held_a, arith(512, 11), arith(64, 22)

def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
def flush():
    if ROWS:
        with open(OUT_CSV,"w",newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
            w.writeheader(); w.writerows(ROWS)
    json.dump(RESULTS, open(OUT_JSON,"w"), indent=2)

def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
    train_a, held_a, train_b, held_b = build_data()
    RESULTS["data"] = dict(n_a=len(train_a), n_held_a=len(held_a),
                           n_b=len(train_b), n_held_b=len(held_b),
                           example_a=train_a[0], example_b=train_b[0])
    import torch, torch.nn as nn, torch.nn.functional as F
    assert torch.cuda.is_available(), "no CUDA"
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    subprocess.run([sys.executable,"-m","pip","install","-q",
                    "transformers==5.20.2","bitsandbytes","accelerate"], check=True)
    subprocess.run([sys.executable,"-m","pip","uninstall","-y","-q","torchao"], check=False)
    log("deps installed")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False
    for p in model.parameters(): p.requires_grad_(False)
    log(f"model loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")
    backbone, lm_head = model.model, model.lm_head
    targets = {n:m for n,m in model.named_modules()
               if n.rsplit(".",1)[-1] in TARGETS and hasattr(m,"in_features")}
    assert len(targets) >= 100, len(targets)
    class AdapterLinear(nn.Module):
        def __init__(self, orig, di, do, seed):
            super().__init__(); self.orig = orig
            self.in_features, self.out_features = di, do
            g = torch.Generator().manual_seed(seed)
            a = torch.empty(R, di); nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            self.register_buffer("A", a)
            self.B = nn.Parameter(torch.zeros(do, R)); self.enabled = False
        def forward(self, x):
            y = self.orig(x)
            if not self.enabled: return y
            return y + (SCALING*F.linear(F.linear(x.float(), self.A), self.B)).to(y.dtype)
    wrappers = {}
    for name, mod in list(targets.items()):
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrap = AdapterLinear(mod, mod.in_features, mod.out_features,
                             70000+(zlib.crc32(name.encode())%100000)).cuda()
        setattr(parent, child, wrap); wrappers[name] = wrap
    params = [w.B for w in wrappers.values()]
    RESULTS["params"] = dict(n_modules=len(targets),
                             n_trainable=sum(p.numel() for p in params))
    log("wrappers", len(wrappers), "trainable", RESULTS["params"]["n_trainable"]); flush()

    def encode(pair):
        p = tok.encode(pair[0], add_special_tokens=False)
        a = tok.encode(pair[1], add_special_tokens=False)
        return p+a, len(p)
    enc = {k:[encode(x) for x in v] for k,v in
           dict(train_a=train_a, held_a=held_a, train_b=train_b, held_b=held_b).items()}

    def loss_for(batch):
        maxlen = max(len(b[0]) for b in batch)
        ids = torch.full((len(batch),maxlen), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(batch),maxlen), dtype=torch.long)
        labels = torch.full((len(batch),maxlen), -100, dtype=torch.long)
        for i,(seq,plen) in enumerate(batch):
            ids[i,:len(seq)] = torch.tensor(seq); attn[i,:len(seq)] = 1
            labels[i,plen:len(seq)] = torch.tensor(seq[plen:])
        hidden = backbone(input_ids=ids.cuda(), attention_mask=attn.cuda()).last_hidden_state
        logits = lm_head(hidden[:,:-1]).float()
        return F.cross_entropy(logits.reshape(-1,logits.size(-1)),
                               labels[:,1:].reshape(-1).cuda())
    @torch.no_grad()
    def eval_all(tag):
        model.eval(); model.gradient_checkpointing_disable()
        out = {}
        for k in ("held_a","held_b"):
            data = enc[k]
            ces = [float(loss_for(data[i:i+8])) for i in range(0,len(data),8)]
            out["ce_"+k[-1]] = round(sum(ces)/len(ces),4)
        out["objective"] = round(0.5*(out["ce_a"]+out["ce_b"]),4)
        out["elapsed_s"] = round(time.time()-T0)
        RESULTS["arms"].setdefault(tag,{}).update(out)
        ROWS.append(dict(arm=tag, **out)); log("EVAL",tag,json.dumps(out)); flush()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        return out

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.enable_input_require_grads()
    eval_all("base")
    total = BATCH*STEPS
    for w in WS:
        tag = f"w{w:.4f}"
        with torch.no_grad():
            for wr in wrappers.values(): wr.enabled = True; wr.B.zero_()
        rng = random.Random(777)
        n_a = round(w*total)
        a_items = [enc["train_a"][i % len(enc["train_a"])] for i in range(n_a)]
        rng.shuffle(a_items)
        b_items = [enc["train_b"][rng.randrange(len(enc["train_b"]))]
                   for _ in range(total-n_a)]
        order = a_items+b_items; rng.shuffle(order)
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        losses = []; model.train()
        for step in range(STEPS):
            batch = order[step*BATCH:(step+1)*BATCH]
            for p in params: p.grad = None
            loss = loss_for(batch); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            losses.append(round(float(loss.detach()),4))
        RESULTS["arms"][tag] = dict(w=w, n_a=n_a, r_a=n_a/len(train_a),
                                    train_loss_first4=round(sum(losses[:4])/4,4),
                                    train_loss_last4=round(sum(losses[-4:])/4,4))
        log("ARM",tag,"loss",losses[0],"->",losses[-1]); flush()
        eval_all(tag)
    log("RESULTS", json.dumps(RESULTS["arms"])); flush()
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
