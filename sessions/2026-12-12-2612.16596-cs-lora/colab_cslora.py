#!/usr/bin/env python3
"""CS-LoRA (arXiv:2612.16596) bounded live test on Colab T4.

Paper claim: replace LoRA's dense trainable input factor A with a FIXED
structured operator A_str built from calibration task-gradient signatures
(per-input-channel signature s_i = mean_n x_ni * P_out^T g_n, spherical
clustering into r rank slots, Top-K overlapping assignment with normalized
Gibbs weights, row-energy normalization D_E^-1/2 A_str); train only the
output factor B, and after a dense warm-up prune B entry-wise to density
rho by EMA first-order sensitivity Q = EMA(|B * dL/dB|, beta=0.9), keeping
global Top-S, S=floor(rho*r*d_out), per matrix. Paper settings: r=8,
K=2, rho=0.5, beta=0.9, B init N(0,1e-3), warm-up 150 steps, lr 1e-4.
Trainable count per matrix = floor(rho*r*d_out) vs LoRA r*(d_in+d_out);
74.7-83.3% fewer trainable params, +0.16-0.67pp avg over standard LoRA.

Bounded implementation (documented simplifications):
- Qwen/Qwen3.5-9B NF4 (current-gen 8-9B rule), manual adapters (no peft),
  targets q/k/v/o/gate/up/down_proj, r=16, alpha=32 (scaling 2) all arms.
- Arms, identical data order/steps/lr per seed, 2 seeds, 120 steps,
  batch 16, lr 2e-4 AdamW: (1) vanilla LoRA r16; (2) CS-LoRA r16 K=2
  rho=0.5, calibration signatures q=32 random projection, spherical
  k-means (25 iters), Gibbs tau=0.5 (paper leaves tau unspecified),
  row-energy eps=1e-6, B init N(0,1e-3), dense warm-up 30 steps with
  EMA beta=0.9 then per-matrix Top-S prune, masked B thereafter;
  (3) param-matched vanilla LoRA, rank r_pm chosen from exact shapes to
  match CS-LoRA post-pruning trainable count (alpha=2*r_pm, scaling 2).
  CS-LoRA A_str is shared across seeds (one calibration pass); warm-up
  masks are per-seed. Post-pruning count is the reported CS-LoRA count
  (paper Eq. 36); warm-up trains dense B (still < vanilla r16).
- Task: synthetic 8-class pair association. 384 nonce-word pairs, each
  with a fixed arbitrary label A-H; train pool = 6 filler variants/pair,
  held-out test = same pairs, unseen filler (384 examples). Single
  label-token CE; accuracy = argmax restricted to the 8 label tokens.
  Calibration = 64 train-pool examples (8 batches x 8), signatures from
  frozen base model; row-energy from a second 32-example pass.

Pre-registered criteria (mean of 2 seeds, held-out accuracy):
- Learnability gate: vanilla r16 >= base + 5pp AND vanilla r16 < 95%
  (no ceiling). Gate fail -> INCONCLUSIVE.
- SUPPORTED: gate passes AND CS-LoRA >= vanilla r16 - 1pp (non-inferior
  at ~75%+ fewer trainable params) AND CS-LoRA >= param-matched + 1pp
  (structure beats merely-smaller LoRA). Stronger form: CS >= vanilla.
- NEGATIVE: gate passes AND (CS-LoRA <= param-matched - 1pp OR
  CS-LoRA <= vanilla r16 - 5pp).
- INCONCLUSIVE: gate fails, or neither SUPPORTED nor NEGATIVE fires.
"""
import csv, json, math, os, random, subprocess, sys, time

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV, OUT_JSON = "/content/cslora_metrics.csv", "/content/cslora_results.json"
BATCH, STEPS, WARMUP, LR, SEEDS = 16, 120, 30, 2e-4, [0, 1]
R, SCALING, K_OVERLAP, RHO, BETA, TAU, Q_PROJ = 16, 2.0, 2, 0.5, 0.9, 0.5, 32
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
           "gate_proj", "up_proj", "down_proj")
T0 = time.time()
RESULTS = dict(model=MODEL, batch=BATCH, steps=STEPS, warmup=WARMUP, lr=LR,
               seeds=SEEDS, r=R, rho=RHO, k_overlap=K_OVERLAP, evals={},
               losses={}, params={})
ROWS = []

# --- synthetic pair-association task -------------------------------------
SYL1 = ["zor", "quin", "mav", "sel", "tor", "ulm", "fen", "orl",
        "bra", "kel", "dra", "nov", "pel", "gar", "hil", "jun"]
SYL2 = ["blat", "dle", "erton", "wick", "vane", "aris", "wicka", "andra",
        "mont", "ford", "shade", "crest", "holm", "gard", "spire", "thune"]
WORDS = [a + b for a in SYL1 for b in SYL2]          # 256 nonce words
FILLER = ["table", "window", "garden", "market", "river", "stone", "paper",
          "cloud", "bridge", "harbor", "meadow", "candle", "forest",
          "island", "valley", "summit", "harvest", "lantern", "orchard",
          "timber"]
LABELS = [" A", " B", " C", " D", " E", " F", " G", " H"]


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def flush():
    if ROWS:
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
            w.writeheader(); w.writerows(ROWS)
    with open(OUT_JSON, "w") as f:
        json.dump(RESULTS, f, indent=2)


def build_data():
    rng = random.Random(20261212)
    pairs = set()
    while len(pairs) < 384:
        pairs.add((rng.randrange(256), rng.randrange(256)))
    pairs = sorted(pairs)
    pair_label = [rng.randrange(8) for _ in pairs]

    def example(pi, rng):
        w1, w2 = WORDS[pairs[pi][0]], WORDS[pairs[pi][1]]
        fill = " ".join(rng.choice(FILLER) for _ in range(3))
        if rng.random() < 0.5:
            prompt = f"Item {w1} {w2} {fill} ->"
        else:
            prompt = f"Item {fill} {w1} {w2} ->"
        return prompt, pair_label[pi]

    train = [example(pi, rng) for pi in range(384) for _ in range(6)]
    rng.shuffle(train)
    test_rng = random.Random(777)
    test = [example(pi, test_rng) for pi in range(384)]
    return train, test


def install():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "bitsandbytes", "accelerate"],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q",
                    "torchao"], check=False)


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    assert torch.cuda.is_available(), "no CUDA"
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    install(); log("deps installed")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    label_ids = []
    for lab in LABELS:
        ids = tok.encode(lab, add_special_tokens=False)
        assert len(ids) == 1, (lab, ids)
        label_ids.append(ids[0])
    log("label_ids", label_ids)
    train_data, test_data = build_data()
    log("train", len(train_data), "test", len(test_data), "eg", train_data[0])

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    log(f"model loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    targets = {}   # name -> module
    for name, mod in model.named_modules():
        if name.rsplit(".", 1)[-1] in TARGETS and hasattr(mod, "in_features"):
            targets[name] = mod
    assert len(targets) >= 100, len(targets)
    shapes = {n: (m.in_features, m.out_features) for n, m in targets.items()}
    log("target modules", len(targets),
        "sample shapes", list(shapes.items())[:3])

    # exact param accounting (paper Eq. 35/36)
    vanilla_params = sum(R * (di + do) for di, do in shapes.values())
    cs_params = sum(math.floor(RHO * R * do) for di, do in shapes.values())
    unit = sum(di + do for di, do in shapes.values())
    r_pm = min(range(1, R + 1), key=lambda r: abs(r * unit - cs_params))
    pm_params = r_pm * unit
    RESULTS["params"] = dict(
        n_modules=len(targets), vanilla_r16=vanilla_params,
        cs_lora_postprune=cs_params, cs_reduction_pct=round(
            100 * (1 - cs_params / vanilla_params), 2),
        param_matched_rank=r_pm, param_matched=pm_params,
        pm_reduction_pct=round(100 * (1 - pm_params / vanilla_params), 2),
        cs_denseB_warmup=sum(R * do for di, do in shapes.values()))
    log("PARAMS", json.dumps(RESULTS["params"])); flush()

    def encode(batch):
        seqs = [tok.encode(p, add_special_tokens=False) for p, _ in batch]
        maxlen = max(len(s) for s in seqs)
        pad = tok.pad_token_id
        input_ids, attn = [], []
        for s in seqs:
            off = maxlen - len(s)
            input_ids.append([pad] * off + s)
            attn.append([0] * off + [1] * len(s))
        labels = torch.tensor([y for _, y in batch], device="cuda")
        return (torch.tensor(input_ids, device="cuda"),
                torch.tensor(attn, device="cuda"), labels)

    def label_logits(batch):
        ids, attn, labels = encode(batch)
        logits = model(input_ids=ids, attention_mask=attn).logits.float()
        last = logits[:, -1, :]                       # left padding
        return last[:, label_ids], labels

    @torch.no_grad()
    def evaluate(tag):
        model.eval()
        correct = 0
        for i in range(0, len(test_data), 32):
            ll, labels = label_logits(test_data[i:i + 32])
            correct += int((ll.argmax(-1) == labels).sum())
        acc = round(correct / len(test_data), 4)
        RESULTS["evals"][tag] = acc
        log("EVAL", tag, acc); flush()
        return acc

    # --- calibration: signatures S_in = X^T G P_out ----------------------
    model.enable_input_require_grads()
    gen = torch.Generator(device="cuda").manual_seed(4242)
    proj = {n: torch.randn(do, Q_PROJ, device="cuda", generator=gen)
            / math.sqrt(Q_PROJ) for n, (di, do) in shapes.items()}
    sig = {n: torch.zeros(di, Q_PROJ, device="cuda", dtype=torch.float32)
           for n, (di, do) in shapes.items()}
    stored_x, handles = {}, []

    def make_fwd(name):
        def hook(mod, inp, out):
            stored_x[name] = inp[0].detach()
        return hook

    def make_bwd(name):
        def hook(mod, grad_in, grad_out):
            x = stored_x.pop(name)
            g = grad_out[0]
            xf = x.reshape(-1, x.shape[-1]).float()
            gf = g.reshape(-1, g.shape[-1]).float()
            sig[name] += xf.T @ (gf @ proj[name])
        return hook

    for n, m in targets.items():
        handles.append(m.register_forward_hook(make_fwd(n)))
        handles.append(m.register_full_backward_hook(make_bwd(n)))
    model.train()
    calib = train_data[:64]
    for i in range(0, 64, 8):
        ll, labels = label_logits(calib[i:i + 8])
        loss = F.cross_entropy(ll, labels)
        loss.backward()
        model.zero_grad(set_to_none=True)
        log("calib batch", i // 8, "loss", round(float(loss), 4))
    for h in handles:
        h.remove()
    assert not stored_x, list(stored_x)[:3]
    del proj
    torch.cuda.empty_cache()
    log("signatures done vram", round(torch.cuda.max_memory_allocated()/1e9, 2))

    # spherical k-means -> overlapping Top-K assignment -> A_str
    astr = {}
    cluster_sizes = []
    for idx, (n, (di, do)) in enumerate(sorted(shapes.items())):
        s = sig.pop(n)
        sbar = s / (s.norm(dim=1, keepdim=True) + 1e-8)
        g = torch.Generator(device="cuda").manual_seed(1000 + idx)
        init = torch.randperm(di, device="cuda", generator=g)[:R]
        mu = F.normalize(sbar[init], dim=1)
        assign = None
        for _ in range(25):
            sim = sbar @ mu.T
            new_assign = sim.argmax(1)
            if assign is not None and bool((new_assign == assign).all()):
                assign = new_assign; break
            assign = new_assign
            for k in range(R):
                members = sbar[assign == k]
                if len(members) == 0:
                    worst = sim.max(1).values.argmin()
                    mu[k] = sbar[worst]
                else:
                    mu[k] = F.normalize(members.mean(0), dim=0)
        cluster_sizes.append([int((assign == k).sum()) for k in range(R)])
        dist = 2.0 - 2.0 * (sbar @ mu.T)              # din x r
        topd, topk = dist.topk(K_OVERLAP, dim=1, largest=False)
        w = torch.softmax(-topd / TAU, dim=1)          # din x K
        a = torch.zeros(R, di, device="cuda", dtype=torch.float32)
        a.scatter_add_(0, topk.T, w.T)
        astr[n] = a
    del sig
    flat = [c for cs in cluster_sizes for c in cs]
    RESULTS["calibration"] = dict(
        cluster_size_min=min(flat), cluster_size_max=max(flat),
        cluster_size_mean=round(sum(flat) / len(flat), 1))
    log("A_str built", RESULTS["calibration"]); flush()

    # row-energy pass: E_k = mean_cal (a_k . x)^2
    energy = {n: torch.zeros(R, device="cuda") for n in shapes}
    ntok = {n: 0 for n in shapes}
    handles = []

    def make_energy_hook(name):
        def hook(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            z = x @ astr[name].T
            energy[name] += (z * z).sum(0)
            ntok[name] += x.shape[0]
        return hook

    for n, m in targets.items():
        handles.append(m.register_forward_hook(make_energy_hook(n)))
    model.eval()
    with torch.no_grad():
        for i in range(0, 32, 8):
            label_logits(calib[i:i + 8])
    for h in handles:
        h.remove()
    e_all = []
    for n in shapes:
        e = energy[n] / max(ntok[n], 1)
        e_all.append(e)
        astr[n] = (astr[n] / torch.sqrt(e + 1e-6).unsqueeze(1)).to(torch.bfloat16)
    e_cat = torch.cat(e_all)
    RESULTS["calibration"]["row_energy_mean"] = round(float(e_cat.mean()), 4)
    RESULTS["calibration"]["row_energy_min"] = round(float(e_cat.min()), 6)
    RESULTS["calibration"]["row_energy_max"] = round(float(e_cat.max()), 4)
    log("row-energy norm done", RESULTS["calibration"]); flush()

    # --- manual adapter wrappers -----------------------------------------
    class Arm(nn.Module):
        def __init__(self, kind, di, do, seed):
            super().__init__()
            self.kind = kind
            g = torch.Generator().manual_seed(seed)
            if kind == "cs":
                self.register_buffer("mask", torch.ones(do, R, dtype=torch.bool))
                self.B = nn.Parameter(torch.randn(do, R, generator=g) * 1e-3)
                self.A = None
            else:
                r = R if kind == "vanilla" else r_pm
                a = torch.empty(r, di)
                nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
                self.A = nn.Parameter(a)
                self.B = nn.Parameter(torch.zeros(do, r))

    class AdapterLinear(nn.Module):
        def __init__(self, orig, name, di, do):
            super().__init__()
            self.orig = orig
            self.in_features, self.out_features = di, do
            self.register_buffer("astr", astr.pop(name))
            self.arms = nn.ModuleDict()
            for s in SEEDS:
                base = 50000 + s * 1000 + (sum(name.encode()) % 997)
                self.arms[f"vanilla_s{s}"] = Arm("vanilla", di, do, base)
                self.arms[f"cs_s{s}"] = Arm("cs", di, do, base + 1)
                self.arms[f"pm_s{s}"] = Arm("pm", di, do, base + 2)
            self.active = None

        def forward(self, x):
            y = self.orig(x)
            if self.active is None:
                return y
            arm = self.arms[self.active]
            if arm.kind == "cs":
                z = F.linear(x, self.astr)                     # bf16
                b = arm.B * arm.mask                            # masked B
                delta = F.linear(z.float(), b)
            else:
                z = F.linear(x.float(), arm.A)
                delta = F.linear(z, arm.B)
            return y + (SCALING * delta).to(y.dtype)

    wrappers = {}
    for name, mod in list(targets.items()):
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        di, do = shapes[name]
        wrap = AdapterLinear(mod, name, di, do).cuda()
        setattr(parent, child, wrap)
        wrappers[name] = wrap
    assert not astr
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    log(f"wrappers installed vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    def set_active(tag):
        for w in wrappers.values():
            w.active = tag

    set_active(None)
    base_acc = evaluate("base")

    # identical batch order per seed across arms
    batch_idx = {}
    for s in SEEDS:
        rng = random.Random(9000 + s)
        batch_idx[s] = [[rng.randrange(len(train_data)) for _ in range(BATCH)]
                        for _ in range(STEPS)]

    def train_arm(arm_name, seed):
        tag = f"{arm_name}_s{seed}"
        set_active(tag)
        params = []
        for w in wrappers.values():
            params += [p for p in w.arms[tag].parameters()]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        ema = None
        if arm_name == "cs":
            ema = {n: torch.zeros_like(w.arms[tag].B) for n, w in wrappers.items()}
        losses = []
        model.train()
        for step in range(STEPS):
            for gp in opt.param_groups:
                gp["lr"] = LR * min(1.0, (step + 1) / 3)
            batch = [train_data[i] for i in batch_idx[seed][step]]
            ll, labels = label_logits(batch)
            loss = F.cross_entropy(ll, labels)
            opt.zero_grad(); loss.backward()
            if arm_name == "cs" and step < WARMUP:
                with torch.no_grad():
                    for n, w in wrappers.items():
                        b = w.arms[tag].B
                        ema[n].mul_(BETA).add_((b * b.grad).abs(), alpha=1 - BETA)
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            losses.append(float(loss))
            if arm_name == "cs" and step == WARMUP - 1:
                kept = 0
                with torch.no_grad():
                    for n, w in wrappers.items():
                        arm = w.arms[tag]
                        do = arm.B.shape[0]
                        s_budget = math.floor(RHO * R * do)
                        # exact budget: ties broken by flat index order
                        flat_idx = torch.argsort(ema[n].flatten(),
                                                 descending=True)[:s_budget]
                        mask = torch.zeros(do * R, dtype=torch.bool,
                                           device="cuda")
                        mask[flat_idx] = True
                        arm.mask.copy_(mask.view(do, R))
                        arm.B.mul_(arm.mask)
                        kept += int(arm.mask.sum())
                RESULTS.setdefault("cs_kept", {})[tag] = kept
                log(tag, "pruned at step", step + 1, "kept", kept,
                    "expected", cs_params)
                ema = None
                flush()
            if step in (0, WARMUP - 1, STEPS - 1):
                log(tag, "step", step, "loss", round(losses[-1], 4),
                    "grad_norm", round(gn, 3))
        RESULTS["losses"][tag] = dict(
            first5=round(sum(losses[:5]) / 5, 4),
            last5=round(sum(losses[-5:]) / 5, 4))
        acc = evaluate(tag)
        row = dict(arm=arm_name, seed=seed, heldout_acc=acc,
                   trainable_params={"vanilla": vanilla_params,
                                     "cs": cs_params,
                                     "pm": pm_params}[arm_name],
                   loss_first5=RESULTS["losses"][tag]["first5"],
                   loss_last5=RESULTS["losses"][tag]["last5"],
                   elapsed_s=round(time.time() - T0))
        ROWS.append(row); flush()
        log("ROW", json.dumps(row))
        del opt
        torch.cuda.empty_cache()
        return acc

    for s in SEEDS:
        for arm_name in ("vanilla", "cs", "pm"):
            train_arm(arm_name, s)

    def mean_acc(arm):
        return round(sum(RESULTS["evals"][f"{arm}_s{s}"] for s in SEEDS)
                     / len(SEEDS), 4)

    means = {a: mean_acc(a) for a in ("vanilla", "cs", "pm")}
    RESULTS["means"] = means
    RESULTS["base_acc"] = base_acc
    gate = means["vanilla"] >= base_acc + 0.05 and means["vanilla"] < 0.95
    if not gate:
        verdict = "INCONCLUSIVE"
    elif means["cs"] >= means["vanilla"] - 0.01 and \
            means["cs"] >= means["pm"] + 0.01:
        verdict = "SUPPORTED"
    elif means["cs"] <= means["pm"] - 0.01 or \
            means["cs"] <= means["vanilla"] - 0.05:
        verdict = "NEGATIVE"
    else:
        verdict = "INCONCLUSIVE"
    RESULTS["gate_pass"] = gate
    RESULTS["verdict"] = verdict
    RESULTS["wall_sec"] = round(time.time() - T0)
    RESULTS["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    flush()
    log("SUMMARY", json.dumps(dict(base=base_acc, means=means, gate=gate,
                                   verdict=verdict,
                                   params=RESULTS["params"])))
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
