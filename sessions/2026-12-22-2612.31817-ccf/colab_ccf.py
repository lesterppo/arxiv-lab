#!/usr/bin/env python3
"""CCF (arXiv:2612.31817) bounded live test on Colab T4.

Paper claim: post-hoc Contrastive Covariance Filtering repairs LoRA
fine-tuning drift without retraining. With domain/general activation
second moments S_c, S_g (trace-normalized), each LoRA input factor is
replaced by A' = A (S_c+eps I)(mu S_g + S_c + eps I)^-1 (eps=0.1/d),
B untouched. Reported: up to 94% general-text KL-drift reduction at
maintained task accuracy; Pareto-beats WiSE-FT isotropic scaling
(up to 17.9x lower KL at higher accuracy).

Operationalization (bounded proxy): Qwen/Qwen3-8B NF4, manual LoRA
r=16 alpha=32 on q/k/v/o/gate/up (down_proj excluded: its 12288-dim
input covariance is out of T4 budget; disclosed), A and B both train.
Domain = synthetic 8-class keyword->code mapping the base cannot know
(256 train / 128 held-out, logprob-scored among the 8 codes).
General drift = mean per-token KL(base || arm) on 48 held-out general
texts. Arms: base, lora, wise a in {.25,.5,.75}, ccf mu in
{.3,1,3,10,30} (w_dec=0, standard-LM default; probes 128 domain +
64 general train-side sequences). CCF covariances accumulated in
layer chunks over repeated probe passes with the ORIGINAL adapter
active; A' stored per module, applied only after all chunks, so the
filter is the paper's parallel one-pass operator, not sequential.

Model choice: Qwen3.5-9B (latest 9B) was tried 2026-12-21 and
BLOCKED (OOM / ~17s/step); Qwen3-8B is the proven T4 QLoRA model.
Shrink-the-experiment applied to probes/arms, not the model.

PREREGISTRATION (fixed before launch, 2026-12-22):
 INCONCLUSIVE = LoRA domain acc gain over base < 30 pts OR LoRA
   general KL < 0.02 nats/token (no drift regime to repair).
 VERIFIED = some mu: KL cut >= 80% vs LoRA, domain acc >= LoRA-5pts,
   and Pareto-beats every WiSE arm (KL <= wise KL at acc >= wise acc,
   strict in one, for the best wise arm by KL among acc>=that acc-5).
 SUPPORTED = some mu: KL cut >= 50%, domain acc >= LoRA-10pts, and
   KL strictly below every WiSE arm with acc >= CCF acc - 5pts.
 NEGATIVE = drift induced but no mu cuts KL >= 25% while keeping
   domain acc >= LoRA-10pts.
 PARTIAL = anything else.
Prints TRAIN_DONE last; writes /content/ccf_metrics.csv +
/content/ccf_results.json after each arm.
"""
import csv, json, math, os, random, subprocess, sys, time, zlib

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3-8B")
OUT_CSV, OUT_JSON = "/content/ccf_metrics.csv", "/content/ccf_results.json"
R, SCALING, LR, EPOCHS, BATCH = 16, 2.0, 2e-4, 3, 8
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj")
MUS = [0.3, 1.0, 3.0, 10.0, 30.0]
ALPHAS = [0.25, 0.5, 0.75]
T0 = time.time()
RESULTS = dict(model=MODEL, r=R, lr=LR, epochs=EPOCHS, arms={})
ROWS = []

CLASSES = [  # (code, keywords)
    ("ZX-41", ["harbor", "anchor", "tide", "sailor", "lighthouse"]),
    ("QW-07", ["violin", "cello", "tempo", "melody", "concert"]),
    ("MK-93", ["volcano", "lava", "crater", "magma", "eruption"]),
    ("TR-58", ["orchard", "harvest", "pruning", "grafting", "blossom"]),
    ("BN-26", ["telescope", "nebula", "orbit", "comet", "eclipse"]),
    ("HL-84", ["glacier", "avalanche", "frostbite", "iceberg", "blizzard"]),
    ("PD-19", ["bakery", "sourdough", "croissant", "pastry", "oven"]),
    ("WS-67", ["railway", "locomotive", "timetable", "platform", "freight"]),
]
TEMPLATES = [
    "Report: the {k} was mentioned in the morning briefing. Code:",
    "Note: discussion turned to the {k} again today. Code:",
    "Log entry: someone asked about the {k} this week. Code:",
    "Memo: the {k} appears in the latest summary. Code:",
    "Update: a question about the {k} came up in review. Code:",
    "Record: the {k} was flagged for follow-up. Code:",
]
GENERAL = [
    "The history of the printing press spans several centuries and many countries.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into oxygen and glucose.",
    "She opened the window and listened to the rain falling on the quiet street below.",
    "The committee agreed to postpone the decision until the next quarterly meeting.",
    "In economics, supply and demand describe the relationship between availability and desire.",
    "The old bridge had survived floods, wars, and a century of heavy traffic.",
    "Cooking rice properly requires rinsing the grains and letting them rest after steaming.",
    "The novel begins with a letter that the narrator never intended to send.",
    "Regular exercise improves cardiovascular health, mood, and sleep quality over time.",
    "The museum's new exhibition features photographs from the early twentieth century.",
    "When the train finally arrived, the platform was crowded with tired travelers.",
    "A healthy diet includes vegetables, whole grains, lean protein, and plenty of water.",
    "The engineer explained how the suspension cables distribute the load across the towers.",
    "Learning a second language becomes easier with daily practice and conversation.",
    "The garden was full of tomatoes, herbs, and flowers that attracted bees all summer.",
    "Interest rates influence borrowing costs for households, businesses, and governments alike.",
    "He practiced the piano every morning before school, working through scales and arpeggios.",
    "The documentary follows a team of scientists studying penguins in Antarctica.",
    "Good writing is clear, concise, and organized around a single main idea per paragraph.",
    "The city council voted to expand the bus network and add protected bicycle lanes.",
    "Water boils at a lower temperature at high altitude because air pressure is reduced.",
    "The children built a fort out of cardboard boxes and blankets in the living room.",
    "Shakespeare wrote plays that are still performed in theatres around the world today.",
    "The software update fixes several bugs and improves battery life on older devices.",
    "Farmers in the valley rotate their crops to keep the soil fertile year after year.",
    "The orchestra performed the symphony to a standing ovation from the audience.",
    "Gravity keeps the planets in orbit around the sun and the moon around the Earth.",
    "She kept a journal of her travels, sketching the markets and harbors she visited.",
    "The recipe calls for two cups of flour, a pinch of salt, and fresh yeast.",
    "Public libraries provide free access to books, computers, and community programs.",
    "The hikers reached the summit just before noon and ate lunch above the clouds.",
    "Vaccines train the immune system to recognize and fight specific pathogens.",
    "The accountant reviewed the quarterly figures and flagged an unusual expense.",
    "Ancient Romans built roads, aqueducts, and baths across their vast empire.",
    "The toddler stacked the wooden blocks into a tower, then knocked it down laughing.",
    "Climate scientists measure temperature, rainfall, and sea level with satellite instruments.",
    "He repaired the bicycle chain, adjusted the brakes, and pumped up both tires.",
    "The lecture covered the causes and consequences of the financial crisis.",
    "Bees communicate the location of flowers through a waggle dance inside the hive.",
    "The apartment had large windows, hardwood floors, and a small balcony facing south.",
    "Democratic elections allow citizens to choose their representatives at regular intervals.",
    "The chef tasted the soup, added a little pepper, and let it simmer for an hour.",
    "Mount Everest is the highest mountain on Earth, rising above the Himalayas.",
    "The students presented their research projects to parents and teachers on Friday.",
    "Electric vehicles use rechargeable batteries and produce no tailpipe emissions.",
    "The poet's final collection was published a year after her death to wide acclaim.",
    "Careful budgeting helps families save for emergencies and long-term goals.",
    "The river winds through forests and farmland before reaching the sea.",
]


def build_domain(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        ci = rng.randrange(len(CLASSES))
        code, kws = CLASSES[ci]
        prompt = rng.choice(TEMPLATES).format(k=rng.choice(kws))
        out.append((prompt, code, ci))
    return out


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def flush():
    if ROWS:
        fields = []
        for r in ROWS:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(ROWS)
    json.dump(RESULTS, open(OUT_JSON, "w"), indent=2)


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    train = build_domain(256, 20261222)
    held = build_domain(128, 777002)
    probes_c = build_domain(128, 555001)
    RESULTS["data"] = dict(n_train=len(train), n_held=len(held),
                           example=train[0])
    import torch, torch.nn as nn, torch.nn.functional as F
    assert torch.cuda.is_available(), "no CUDA"
    log("GPU", torch.cuda.get_device_name(0), "MODEL", MODEL)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.20.2", "bitsandbytes", "accelerate"],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q",
                    "torchao"], check=False)
    log("deps installed")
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

    targets = {n: m for n, m in model.named_modules()
               if n.rsplit(".", 1)[-1] in TARGETS and hasattr(m, "in_features")}
    assert len(targets) >= 100, len(targets)

    class AdapterLinear(nn.Module):
        def __init__(self, orig, di, do, seed):
            super().__init__()
            self.orig = orig
            self.in_features, self.out_features = di, do
            g = torch.Generator().manual_seed(seed)
            a = torch.empty(R, di)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
            self.A = nn.Parameter(a)
            self.B = nn.Parameter(torch.zeros(do, R))
            self.enabled = True
            self.collect = None  # callable(x_flat) or None
        def forward(self, x):
            y = self.orig(x)
            if self.collect is not None:
                self.collect(x.detach().reshape(-1, x.shape[-1]))
            if not self.enabled:
                return y
            return y + (SCALING * F.linear(F.linear(x.float(), self.A),
                                           self.B)).to(y.dtype)

    wrappers = {}
    for name, mod in list(targets.items()):
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrap = AdapterLinear(mod, mod.in_features, mod.out_features,
                             70000 + (zlib.crc32(name.encode()) % 100000)).cuda()
        setattr(parent, child, wrap)
        wrappers[name] = wrap
    log("wrappers", len(wrappers))

    def encode(texts):
        return tok(texts, return_tensors="pt", padding=True,
                   truncation=True, max_length=96).to("cuda")

    codes = [" " + c for c, _ in CLASSES]
    code_ids = [tok(c, add_special_tokens=False)["input_ids"] for c in codes]
    log("code token ids", code_ids)

    @torch.no_grad()
    def domain_acc():
        model.eval()
        correct = 0
        for i in range(0, len(held), 16):
            batch = held[i:i+16]
            # score each candidate code by summed logprob of its tokens
            cand_scores = []
            for code, _ in CLASSES:
                texts = [b[0] + " " + code for b in batch]
                plen = [len(tok(b[0])["input_ids"]) for b in batch]
                enc = encode(texts)
                # only code-token positions need lm_head (speed)
                hidden = model.model(**enc).last_hidden_state
                clen = len(tok(" " + code, add_special_tokens=False)["input_ids"])
                rows, tgts = [], []
                for j in range(len(batch)):
                    rows.append(hidden[j, plen[j]-1:plen[j]-1+clen])
                    tgts.append(enc["input_ids"][j, plen[j]:plen[j]+clen])
                h = torch.stack(rows)  # B x clen x d
                logits = model.lm_head(h).float()
                lp = F.log_softmax(logits, -1)
                tgt = torch.stack(tgts)
                cand_scores.append(
                    lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(1))
            pred = torch.stack(cand_scores, 1).argmax(1).tolist()
            correct += sum(int(pred[j] == batch[j][2]) for j in range(len(batch)))
        return correct / len(held)

    @torch.no_grad()
    def general_kl():
        """mean per-token KL(base || current) on GENERAL texts."""
        model.eval()
        total, ntok = 0.0, 0
        for i in range(0, len(GENERAL), 8):
            enc = encode(GENERAL[i:i+8])
            for w in wrappers.values():
                w.enabled = False
            base_logits = model(**enc).logits.float()
            for w in wrappers.values():
                w.enabled = True
            arm_logits = model(**enc).logits.float()
            mask = enc["attention_mask"][:, 1:].bool()
            blp = F.log_softmax(base_logits[:, :-1], -1)
            alp = F.log_softmax(arm_logits[:, :-1], -1)
            kl = (blp.exp() * (blp - alp)).sum(-1)
            total += float(kl[mask].sum()); ntok += int(mask.sum())
            del base_logits, arm_logits, blp, alp, kl
        return total / ntok

    def record(arm, extra=None):
        acc, kl = domain_acc(), general_kl()
        row = dict(arm=arm, domain_acc=round(acc, 4), general_kl=round(kl, 5))
        if extra:
            row.update(extra)
        ROWS.append(row); RESULTS["arms"][arm] = row
        log("ARM", row); flush()
        return acc, kl

    for w in wrappers.values():
        w.enabled = False
    record("base")
    for w in wrappers.values():
        w.enabled = True

    # --- train LoRA ---
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    opt = torch.optim.AdamW(
        [p for w in wrappers.values() for p in (w.A, w.B)], lr=LR)
    rng = random.Random(42)
    step = 0
    for epoch in range(EPOCHS):
        order = list(range(len(train))); rng.shuffle(order)
        for i in range(0, len(order), BATCH):
            batch = [train[j] for j in order[i:i+BATCH]]
            texts = [p + " " + c for p, c, _ in batch]
            plen = [len(tok(p)["input_ids"]) for p, _, _ in batch]
            enc = encode(texts)
            labels = enc["input_ids"].clone()
            for j in range(len(batch)):
                labels[j, :plen[j]] = -100
                labels[j, enc["attention_mask"][j].sum():] = -100
            out = model(**enc, labels=labels)
            out.loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 16 == 0:
                log(f"step {step} loss {float(out.loss):.4f}")
    model.gradient_checkpointing_disable()
    log("training done steps", step)
    orig_A = {n: w.A.detach().clone() for n, w in wrappers.items()}
    lora_acc, lora_kl = record("lora")

    # --- WiSE arms ---
    for alpha in ALPHAS:
        for n, w in wrappers.items():
            with torch.no_grad():
                w.A.copy_(alpha * orig_A[n])
        record(f"wise_{alpha}", dict(alpha=alpha))
    for n, w in wrappers.items():
        with torch.no_grad():
            w.A.copy_(orig_A[n])

    # --- CCF covariances, layer chunks, original adapter active ---
    # group key: (layer, group) where q/k/v share input, gate/up share
    def group_of(name):
        parts = name.split(".")
        layer = int(parts[parts.index("layers") + 1])
        leaf = parts[-1]
        grp = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in",
               "o_proj": "attn_out", "gate_proj": "mlp_in",
               "up_proj": "mlp_in"}[leaf]
        return layer, grp

    groups = {}
    for n in wrappers:
        groups.setdefault(group_of(n), []).append(n)
    layers = sorted({l for l, _ in groups})
    log("groups", len(groups), "layers", len(layers))

    probe_texts_c = [p + " " + c for p, c, _ in probes_c]
    probe_texts_g = GENERAL + GENERAL[:16]  # 64 general probes

    def run_probes(texts):
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                model(**encode(texts[i:i+16]))

    # A_prime[mu][name]
    a_prime = {mu: {} for mu in MUS}
    CHUNK = 6
    for ci in range(0, len(layers), CHUNK):
        chunk_layers = set(layers[ci:ci+CHUNK])
        acc = {}  # group -> [Tc, Tg] fp64 on CPU
        for gk, names in groups.items():
            if gk[0] not in chunk_layers:
                continue
            d = wrappers[names[0]].in_features
            acc[gk] = [torch.zeros(d, d, dtype=torch.float64),
                       torch.zeros(d, d, dtype=torch.float64)]
        for gk, names in groups.items():
            if gk not in acc:
                continue
            # collect once per group via first module (shared input);
            # o_proj is its own group.
            rep = wrappers[names[0]]
            state = {"which": 0}
            def make_collect(gk=gk, state=state):
                def collect(x):
                    xf = x.float().cpu().double()
                    acc[gk][state["which"]] += xf.T @ xf
                return collect
            rep.collect = make_collect()
            rep._ccf_state = state
        for which, texts in enumerate([probe_texts_c, probe_texts_g]):
            for gk, names in groups.items():
                if gk in acc:
                    wrappers[names[0]]._ccf_state["which"] = which
            run_probes(texts)
        for gk, names in groups.items():
            if gk in acc:
                wrappers[names[0]].collect = None
        for gk, (tc, tg) in acc.items():
            sc = tc / tc.trace(); sg = tg / tg.trace()
            d = sc.shape[0]; eps = 0.1 / d
            eye = torch.eye(d, dtype=torch.float64)
            ct = sc + eps * eye
            for mu in MUS:
                m = ct + mu * sg
                m = 0.5 * (m + m.T)
                L = torch.linalg.cholesky(m)
                for name in groups[gk]:
                    rhs = ct @ orig_A[name].float().cpu().double().T
                    x = torch.cholesky_solve(rhs, L)
                    a_prime[mu][name] = x.T.float().cuda()
        log(f"ccf chunk layers {sorted(chunk_layers)} done "
            f"vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")
        del acc

    for mu in MUS:
        for n, w in wrappers.items():
            with torch.no_grad():
                w.A.copy_(a_prime[mu][n])
        record(f"ccf_mu{mu}", dict(mu=mu))
    for n, w in wrappers.items():
        with torch.no_grad():
            w.A.copy_(orig_A[n])
    RESULTS["done"] = True
    flush()
    log("ALL DONE")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
