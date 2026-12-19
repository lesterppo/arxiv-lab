#!/usr/bin/env python3
"""ReAdam (arXiv:2612.29311) bounded live test on Colab T4.

Paper claim: Adam's raw moments (m, v) are unbounded/outlier-prone and
hard to quantize; reparameterizing optimizer state as (i) a gradient
scale s = sqrt(v) and (ii) a normalized quantity u = m/(sqrt(v)+eps)
-- i.e. Adam's effective update direction, bounded near [-1, 1] -- is
an equivalent reformulation whose coordinates are much more
compression-friendly, matching low-bit optimizers at less state memory.

Operationalization (from abstract; exact paper variant not reproduced):
state stored quantized block-wise (block=256) at 4 bits per coordinate.
  naive4 : m and v each symmetric 4-bit, per-block fp32 scale.
  readam4: u symmetric 4-bit with FIXED scale 1/7 (bounded coordinate,
           no per-block scale), s = sqrt(v) log-affine 4-bit per block.
           Reconstruct v = s^2, m = u*(s+eps) each step.
  fp32   : torch AdamW reference (8 bytes/elem state).
naive4/readam4 both ~1.03 bytes/elem incl. scale overhead, so this
tests compression-friendliness at equal bits, not the paper's 5.3%
memory saving.

PREREGISTRATION (fixed before launch, 2026-12-19):
- Model: Qwen/Qwen3.5-9B NF4 QLoRA, manual LoRA r=16 alpha=32,
  targets q/k/v/o/gate/up/down_proj, A frozen / B trains (disclosed
  simplification, same as recent sessions). Latest feasible 8-9B.
  Fallback if BLOCKED: Qwen/Qwen3-8B via MODEL_ID (standing rule).
- Task: deterministic permutation cycle over 64 nonce words; sequence
  = 40 words from a random cycle offset; LM CE on all word tokens.
  Held-out: disjoint offsets, same cycle (mapping must be memorized).
- Arms identical init/data order: batch 8, lr 3e-4, betas (0.9,0.999),
  eps 1e-8, wd 0, clip 1.0, 48 steps/arm. Pace rule: if projected
  total > 75 min after fp32 step 6, shrink steps equally (min 30)
  before any arm is evaluated.
- Diagnostics: (a) unquantized ReAdam vs Adam update equivalence on
  real gradients (max abs diff); (b) state bytes/elem per arm.
- Criteria (exactly one verdict), held CE:
  INCONCLUSIVE = fp32 held CE drop from base < 0.30 (task not
    learned) OR naive4 within 0.05 of fp32 (4-bit not binding).
  SUPPORTED = readam4 <= naive4 - 0.05 AND readam4 <= fp32 + 0.10.
  NEGATIVE = readam4 >= naive4 - 0.01 (no compression advantage)
    under a discriminating test.
  PARTIAL = anything in between.
- Prints TRAIN_DONE last; writes /content/readam_metrics.csv +
  /content/readam_results.json after each arm.
"""
import csv, json, math, os, random, subprocess, sys, time, zlib

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV, OUT_JSON = "/content/readam_metrics.csv", "/content/readam_results.json"
BATCH, LR, STEPS0 = 8, 3e-4, int(os.environ.get("STEPS", "48"))
R, SCALING, BLOCK, BITS = 16, 2.0, 256, 4
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
           "gate_proj", "up_proj", "down_proj")
T0 = time.time()
RESULTS = dict(model=MODEL, batch=BATCH, steps_planned=STEPS0, lr=LR, r=R,
               arms={}, losses={}, diagnostics={}, amendments=[])
ROWS = []

SYL = ["zor", "quin", "mav", "sel", "tor", "ulm", "fen", "orl", "bra",
       "kel", "dra", "nov", "pel", "gar", "hil", "jun", "vex", "wun",
       "yap", "zis", "tho", "rin", "ka", "mu", "se", "ta", "lo", "vi"]
SUF = ["a", "en", "ik", "or", "um", "esh", "alt", "und"]


def build_data():
    rng = random.Random(20261219)
    words, used = [], set()
    while len(words) < 64:
        w = rng.choice(SYL) + rng.choice(SYL) + rng.choice(SUF)
        if w not in used:
            used.add(w); words.append(w)
    cycle = list(range(64)); rng.shuffle(cycle)   # visit order
    pos = {w: i for i, w in enumerate(cycle)}

    def seq(offset, n=40):
        return [words[cycle[(offset + i) % 64]] for i in range(n)]

    offsets = list(range(64)); rng.shuffle(offsets)
    held_off, train_off = offsets[:16], offsets[16:]
    train = [" ".join(seq(o)) for o in train_off] * 16   # resampled
    held = [" ".join(seq(o)) for o in held_off]
    return train, held


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def flush():
    if ROWS:
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
            w.writeheader(); w.writerows(ROWS)
    with open(OUT_JSON, "w") as f:
        json.dump(RESULTS, f, indent=2)


def install():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "bitsandbytes", "accelerate"],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q",
                    "torchao"], check=False)


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    train, held = build_data()
    RESULTS["data"] = dict(n_train=len(train), n_held=len(held),
                           example=train[0][:80])
    log("data ready", len(train), len(held))
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    assert torch.cuda.is_available(), "no CUDA"
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    install(); log("deps installed")
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    log(f"model loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")
    backbone = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    assert backbone is not None and lm_head is not None
    targets = {}
    for name, mod in model.named_modules():
        if name.rsplit(".", 1)[-1] in TARGETS and hasattr(mod, "in_features"):
            targets[name] = mod
    assert len(targets) >= 100, len(targets)
    shapes = {n: (m.in_features, m.out_features) for n, m in targets.items()}
    log("target modules", len(targets))

    class AdapterLinear(nn.Module):
        def __init__(self, orig, di, do, seed):
            super().__init__()
            self.orig = orig
            self.in_features, self.out_features = di, do
            g = torch.Generator().manual_seed(seed)
            a = torch.empty(R, di)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            self.register_buffer("A", a)
            self.B = nn.Parameter(torch.zeros(do, R))
            self.enabled = False

        def forward(self, x):
            y = self.orig(x)
            if not self.enabled:
                return y
            delta = F.linear(F.linear(x.float(), self.A), self.B)
            return y + (SCALING * delta).to(y.dtype)

    wrappers = {}
    for name, mod in list(targets.items()):
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        di, do = shapes[name]
        seed = 70000 + (zlib.crc32(name.encode()) % 100000)
        wrap = AdapterLinear(mod, di, do, seed).cuda()
        setattr(parent, child, wrap)
        wrappers[name] = wrap
    params = [w.B for w in wrappers.values()]
    RESULTS["params"] = dict(n_modules=len(targets),
                             n_trainable=sum(p.numel() for p in params))
    log("wrappers", len(wrappers), "trainable", RESULTS["params"]["n_trainable"])
    flush()

    train_tok = [tok.encode(t, add_special_tokens=False) for t in train]
    held_tok = [tok.encode(t, add_special_tokens=False) for t in held]
    RESULTS["data"]["seq_len"] = len(train_tok[0])
    log("seq_len", len(train_tok[0]))

    def batch_tensors(batch):
        maxlen = max(len(b) for b in batch)
        ids = torch.full((len(batch), maxlen), tok.pad_token_id,
                         dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, :len(b)] = torch.tensor(b); attn[i, :len(b)] = 1
        return ids.cuda(), attn.cuda()

    def loss_for(batch):
        ids, attn = batch_tensors(batch)
        hidden = backbone(input_ids=ids, attention_mask=attn).last_hidden_state
        logits = lm_head(hidden[:, :-1]).float()
        labels = ids[:, 1:].clone()
        labels[attn[:, 1:] == 0] = -100
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               labels.reshape(-1))

    @torch.no_grad()
    def eval_arm(tag):
        model.eval(); model.gradient_checkpointing_disable()
        ces = [float(loss_for(held_tok[i:i + 8]))
               for i in range(0, len(held_tok), 8)]
        ev = dict(held_ce=round(sum(ces) / len(ces), 4),
                  elapsed_s=round(time.time() - T0))
        RESULTS["arms"].setdefault(tag, {}).update(ev)
        ROWS.append(dict(arm=tag, **ev))
        log("EVAL", tag, json.dumps(ev)); flush()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        return ev

    # ---- quantized-state Adam variants ----
    def q_sym(x, levels=7):
        """Block-wise symmetric quantize-dequantize (simulated storage)."""
        flat = x.flatten().float()
        pad = (-flat.numel()) % BLOCK
        if pad:
            flat = F.pad(flat, (0, pad))
        blk = flat.view(-1, BLOCK)
        scale = (blk.abs().amax(1, keepdim=True) / levels).clamp_min(1e-30)
        q = (blk / scale).round().clamp(-levels, levels)
        return (q * scale).flatten()[:x.numel()].view_as(x)

    def q_fixed(x, levels=7):
        scale = 1.0 / levels
        return (x.float() / scale).round().clamp(-levels, levels) * scale

    def q_log(x, levels=15):
        """Block-wise log-affine quantize-dequantize for positive s."""
        flat = x.flatten().float().clamp_min(1e-30).log()
        pad = (-flat.numel()) % BLOCK
        if pad:
            flat = F.pad(flat, (0, pad))
        blk = flat.view(-1, BLOCK)
        lo = blk.amin(1, keepdim=True)
        span = (blk.amax(1, keepdim=True) - lo).clamp_min(1e-12)
        q = ((blk - lo) / span * levels).round().clamp(0, levels)
        return (lo + q / levels * span).exp().flatten()[:x.numel()].view_as(x)

    class QuantAdam:
        """Adam with state stored through a quantize-dequantize round trip
        each step. mode: naive (m,v) | readam (u,s) | exact (no quant)."""
        def __init__(self, params, mode, lr=LR):
            self.params, self.mode, self.lr = params, mode, lr
            self.t = 0
            self.state = [dict(m=torch.zeros_like(p), v=torch.zeros_like(p))
                          for p in params]

        @torch.no_grad()
        def step(self):
            self.t += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            for p, st in zip(self.params, self.state):
                g = p.grad.float()
                m = b1 * st["m"] + (1 - b1) * g
                v = b2 * st["v"] + (1 - b2) * g * g
                mh = m / (1 - b1 ** self.t)
                vh = v / (1 - b2 ** self.t)
                p.add_(self.lr * mh / (vh.sqrt() + eps), alpha=-1.0)
                if self.mode == "naive":
                    st["m"], st["v"] = q_sym(m), q_sym(v)
                elif self.mode == "readam":
                    s = v.sqrt()
                    u = m / (s + eps)
                    uq, sq = q_fixed(u), q_log(s)
                    st["v"] = sq * sq
                    st["m"] = uq * (sq + eps)
                else:  # exact
                    st["m"], st["v"] = m, v

    # Equivalence diagnostic on real gradients (B=0, one batch, 5 steps
    # of frozen-gradient updates on copies).
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    for w in wrappers.values():
        w.enabled = False
    eval_arm("base")
    for w in wrappers.values():
        w.enabled = True
        with torch.no_grad():
            w.B.zero_()
    model.train()
    rng = random.Random(4242)
    diag = [train_tok[rng.randrange(len(train_tok))] for _ in range(BATCH)]
    for p in params:
        p.grad = None
    loss_for(diag).backward()
    grads = [p.grad.clone() for p in params]
    copies = {}
    for mode in ("exact", "readam_exact"):
        ps = [torch.zeros_like(p) for p in params]
        opt = QuantAdam(ps, "exact" if mode == "exact" else "readam")
        if mode == "readam_exact":  # monkeypatch quantizers off
            pass
        copies[mode] = (ps, opt)
    # exact vs readam-with-quantizers-identity: emulate by direct math
    ps_e, opt_e = copies["exact"]
    for _ in range(5):
        for p, g in zip(ps_e, grads):
            p.grad = g
        opt_e.step()
    # ReAdam coordinates, unquantized, same frozen grads
    ps_r = [torch.zeros_like(p) for p in params]
    st_r = [dict(u=torch.zeros_like(p), s=torch.zeros_like(p)) for p in params]
    for t in range(1, 6):
        b1, b2, eps = 0.9, 0.999, 1e-8
        with torch.no_grad():
            for p, g, st in zip(ps_r, grads, st_r):
                m_prev = st["u"] * (st["s"] + eps)
                v_prev = st["s"] * st["s"]
                m = b1 * m_prev + (1 - b1) * g.float()
                v = b2 * v_prev + (1 - b2) * g.float() ** 2
                mh = m / (1 - b1 ** t); vh = v / (1 - b2 ** t)
                p.add_(LR * mh / (vh.sqrt() + eps), alpha=-1.0)
                st["s"] = v.sqrt(); st["u"] = m / (st["s"] + eps)
    maxdiff = max(float((a - b).abs().max()) for a, b in zip(ps_e, ps_r))
    RESULTS["diagnostics"] = dict(
        equivalence_max_abs_diff=maxdiff,
        state_bytes_per_elem=dict(fp32=8.0,
                                  naive4=1.0 + 8.0 / BLOCK,
                                  readam4=1.0 + 8.0 / BLOCK),
        grad_norm=round(float(torch.cat(
            [g.flatten().float().cpu() for g in grads]).norm()), 4))
    log("DIAG", json.dumps(RESULTS["diagnostics"])); flush()
    del copies, ps_e, ps_r, st_r, grads
    torch.cuda.empty_cache()

    steps = STEPS0
    for arm in ("fp32", "naive4", "readam4"):
        with torch.no_grad():
            for w in wrappers.values():
                w.enabled = True; w.B.zero_()
        if arm == "fp32":
            opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        else:
            opt = QuantAdam(params, "naive" if arm == "naive4" else "readam")
        rng = random.Random(777)          # identical data order per arm
        order = [train_tok[rng.randrange(len(train_tok))]
                 for _ in range(BATCH * STEPS0)]
        losses, t_arm = [], time.time()
        model.train()
        for step in range(steps):
            batch = order[step * BATCH:(step + 1) * BATCH]
            for p in params:
                p.grad = None
            loss = loss_for(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(round(float(loss), 4))
            if step % 8 == 0 or step == steps - 1:
                log(arm, "step", step, "loss", losses[-1])
            if arm == "fp32" and step == 5:
                per = (time.time() - t_arm) / 6
                proj_min = (time.time() - T0 + per * steps * 3) / 60
                log("pace s/step", round(per, 1), "proj_min", round(proj_min, 1))
                if proj_min > 75:
                    steps = max(30, int((75 * 60 - (time.time() - T0))
                                        / (per * 3)))
                    RESULTS["amendments"].append(
                        f"pace shrink steps {STEPS0}->{steps}")
                    RESULTS["steps_planned"] = steps
                    log("PACE SHRINK steps ->", steps); flush()
        RESULTS["losses"][arm] = losses
        RESULTS["arms"].setdefault(arm, {})["train_loss_last8"] = round(
            sum(losses[-8:]) / len(losses[-8:]), 4)
        eval_arm(arm)
        del opt
        torch.cuda.empty_cache()

    log("RESULTS", json.dumps(RESULTS["arms"]))
    flush()
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
