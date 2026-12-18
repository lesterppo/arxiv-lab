#!/usr/bin/env python3
"""Loss normalization (arXiv:2612.28456) bounded live test on Colab T4.

Paper claim: predicting environment observations alongside actions can
degrade multi-turn agent control because sequence-level token pooling
weights observations over actions by their length ratio; inflated,
near-orthogonal observation gradients crowd out action updates through
AdamW's shared second moments. Decoupling action and observation loss
averages restores control (pooled loss -14.05pp ScienceWorld success in
their sealed tasks).

PREREGISTRATION (fixed before launch, 2026-12-18):
- Model: Qwen/Qwen3.5-9B NF4 QLoRA, manual LoRA (no peft) r=16,
  alpha=32 (scaling 2), targets q/k/v/o/gate/up/down_proj, A frozen /
  B trains (disclosed simplification, same as recent sessions). Latest
  feasible current-gen 8-9B, proven GREEN on T4 2026-12-12..17.
- Task: synthetic environment. State = 3 nonce words (8 options each
  position); correct action (1 token, A-H) = (i + 2j + 3k) mod 8,
  held-out state combinations disjoint from training combinations.
  Observation = 32 nonce words (~64 tokens) deterministically hashed
  from (state, action): learnable only by memorization, so observation
  CE stays unsaturated while action CE can saturate -- the paper's
  stated precondition. Token length ratio obs:action ~64:1.
- Arms (identical init, data order, steps; batch 8, lr 2e-4 AdamW,
  grad clip 1.0, 60 steps/arm planned):
  pooled      loss = token-mean CE over action+obs tokens combined
              (standard LM pooling).
  decoupled   loss = 0.5*mean_action_CE + 0.5*mean_obs_CE.
  action_only loss = mean_action_CE (obs masked; reference ceiling).
  Pace rule: if projected total > 80 min after pooled step 6, shrink
  steps equally for all arms (min 36) before any arm is evaluated.
- Mechanism diagnostic (before training, B=0): gradient norms of the
  action-mean and obs-mean losses wrt LoRA B, and their cosine.
- Metrics: held-out action accuracy (256 states, argmax over A-H),
  held-out obs CE (64 states, teacher-forced), train losses.
- Criteria (exactly one verdict):
  INCONCLUSIVE = neither decoupled nor action_only reaches
    base+20pp (task not learned), or pooled >= 90% (ceiling).
  SUPPORTED = decoupled >= pooled+10pp AND decoupled within 10pp of
    action_only.
  NEGATIVE = decoupled <= pooled+3pp (no restoration) under a
    discriminating test.
  PARTIAL = anything in between.
  BLOCKED per carry-over; ONE automatic fallback with Qwen/Qwen3-8B
  (MODEL_ID env) if this run blocks; then stop.
- Prints TRAIN_DONE last; writes /content/lossnorm_metrics.csv +
  /content/lossnorm_results.json incrementally after each arm.
"""
import csv, hashlib, json, math, os, random, subprocess, sys, time, zlib

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV, OUT_JSON = "/content/lossnorm_metrics.csv", "/content/lossnorm_results.json"
BATCH, LR = 8, 2e-4
STEPS0 = int(os.environ.get("STEPS", "60"))
R, SCALING = 16, 2.0
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
           "gate_proj", "up_proj", "down_proj")
LABELS = list("ABCDEFGH")
T0 = time.time()
RESULTS = dict(model=MODEL, batch=BATCH, steps_planned=STEPS0, lr=LR, r=R,
               arms={}, losses={}, diagnostics={}, amendments=[])
ROWS = []

SYL = ["zor", "quin", "mav", "sel", "tor", "ulm", "fen", "orl", "bra",
       "kel", "dra", "nov", "pel", "gar", "hil", "jun", "vex", "wun",
       "yap", "zis"]
SUF = ["a", "en", "ik", "or", "um", "esh", "alt", "und", "ire", "ost"]


def build_data():
    rng = random.Random(20261218)
    used = set()

    def words(n):
        out = []
        while len(out) < n:
            w = rng.choice(SYL) + rng.choice(SYL) + rng.choice(SUF)
            if w not in used:
                used.add(w); out.append(w)
        return out

    pos_words = [words(8) for _ in range(3)]      # state word per position
    obs_vocab = words(512)
    combos = [(i, j, k) for i in range(8) for j in range(8)
              for k in range(8)]
    rng.shuffle(combos)
    held_combos, train_combos = combos[:256], combos[256:]

    def example(combo):
        i, j, k = combo
        action = (i + 2 * j + 3 * k) % 8
        state = " ".join([pos_words[0][i], pos_words[1][j],
                          pos_words[2][k]])
        prompt = (f"Environment state: {state}. "
                  f"Choose the correct action (A-H). Action:")
        h = hashlib.sha256(f"{combo}-{action}".encode()).digest()
        obs_words = []
        for n in range(32):
            obs_words.append(obs_vocab[(h[n % 32] * 2 + n) % 512])
        obs = " Observation: " + " ".join(obs_words) + "."
        return dict(combo=combo, action=action, prompt=prompt, obs=obs)

    train = [example(c) for c in train_combos]     # 256 combos, resampled
    held = [example(c) for c in held_combos]       # 256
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
    RESULTS["data"] = dict(n_train_combos=len(train), n_held=len(held),
                           example_prompt=train[0]["prompt"],
                           example_obs_tokens_approx=64)
    log("data ready", len(train), len(held), train[0]["prompt"])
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
    label_ids = [tok.encode(" " + c, add_special_tokens=False)[0]
                 for c in LABELS]
    assert all(len(tok.encode(" " + c, add_special_tokens=False)) == 1
               for c in LABELS)
    log("label_ids", label_ids)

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
    assert backbone is not None and lm_head is not None, \
        (type(model), [n for n, _ in model.named_children()])

    targets = {}
    for name, mod in model.named_modules():
        if name.rsplit(".", 1)[-1] in TARGETS and hasattr(mod, "in_features"):
            targets[name] = mod
    assert len(targets) >= 100, len(targets)
    shapes = {n: (m.in_features, m.out_features) for n, m in targets.items()}
    RESULTS["params"] = dict(n_modules=len(targets))
    log("target modules", len(targets)); flush()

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
    log(f"wrappers installed vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    # Pre-tokenize: full sequence, action position, obs target positions.
    def prep(examples):
        out = []
        for ex in examples:
            p_ids = tok.encode(ex["prompt"], add_special_tokens=False)
            a_id = label_ids[ex["action"]]
            o_ids = tok.encode(ex["obs"], add_special_tokens=False)
            ids = p_ids + [a_id] + o_ids
            out.append(dict(ids=ids, action_pos=len(p_ids),
                            obs_start=len(p_ids) + 1, action=ex["action"]))
        return out

    train_tok, held_tok = prep(train), prep(held)
    RESULTS["data"]["seq_len"] = len(train_tok[0]["ids"])
    RESULTS["data"]["obs_tokens"] = (len(train_tok[0]["ids"])
                                     - train_tok[0]["obs_start"])
    log("seq_len", RESULTS["data"]["seq_len"],
        "obs_tokens", RESULTS["data"]["obs_tokens"])

    def batch_tensors(batch):
        maxlen = max(len(b["ids"]) for b in batch)
        pad = tok.pad_token_id
        ids = torch.full((len(batch), maxlen), pad, dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, :len(b["ids"])] = torch.tensor(b["ids"])
            attn[i, :len(b["ids"])] = 1
        return ids.cuda(), attn.cuda()

    def losses_for(batch):
        """Return (action_mean_CE, obs_mean_CE, pooled_CE)."""
        ids, attn = batch_tensors(batch)
        hidden = backbone(input_ids=ids, attention_mask=attn).last_hidden_state
        # target position p is predicted from hidden at p-1
        act_h, act_y, obs_h, obs_y = [], [], [], []
        for i, b in enumerate(batch):
            act_h.append(hidden[i, b["action_pos"] - 1])
            act_y.append(b["ids"][b["action_pos"]])
            obs_h.append(hidden[i, b["obs_start"] - 1:len(b["ids"]) - 1])
            obs_y += b["ids"][b["obs_start"]:]
        act_logits = lm_head(torch.stack(act_h)).float()
        obs_logits = lm_head(torch.cat(obs_h)).float()
        act_y = torch.tensor(act_y, device="cuda")
        obs_y = torch.tensor(obs_y, device="cuda")
        la = F.cross_entropy(act_logits, act_y)
        lo = F.cross_entropy(obs_logits, obs_y)
        pooled = (la * len(act_y) + lo * len(obs_y)) / (len(act_y)
                                                        + len(obs_y))
        return la, lo, pooled

    @torch.no_grad()
    def eval_arm(tag):
        model.eval(); model.gradient_checkpointing_disable()
        correct = 0
        for i in range(0, len(held_tok), 32):
            batch = held_tok[i:i + 32]
            ids, attn = batch_tensors(
                [dict(ids=b["ids"][:b["action_pos"]],
                      action_pos=b["action_pos"], obs_start=0,
                      action=b["action"]) for b in batch])
            # right padding: last real token index = prompt_len-1
            hidden = backbone(input_ids=ids,
                              attention_mask=attn).last_hidden_state
            idx = torch.tensor([b["action_pos"] - 1 for b in batch],
                               device="cuda")
            h = hidden[torch.arange(len(batch), device="cuda"), idx]
            logits = lm_head(h).float()[:, label_ids]
            pred = logits.argmax(-1).cpu().tolist()
            correct += sum(int(p == b["action"])
                           for p, b in zip(pred, batch))
        acc = correct / len(held_tok)
        obs_ces = []
        for i in range(0, 64, 8):
            _, lo, _ = losses_for(held_tok[i:i + 8])
            obs_ces.append(float(lo))
        ev = dict(action_acc=round(acc, 4),
                  obs_ce=round(sum(obs_ces) / len(obs_ces), 4),
                  elapsed_s=round(time.time() - T0))
        RESULTS["arms"][tag] = ev
        ROWS.append(dict(arm=tag, **ev))
        log("EVAL", tag, json.dumps(ev)); flush()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        return ev

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    for w in wrappers.values():
        w.enabled = False
    eval_arm("base")

    # Mechanism diagnostic: grad norms / cosine at B=0.
    with torch.no_grad():
        for w in wrappers.values():
            w.enabled = True
            w.B.zero_()
    params = [w.B for w in wrappers.values()]
    rng = random.Random(4242)
    diag_batch = [train_tok[rng.randrange(len(train_tok))]
                  for _ in range(BATCH)]
    model.train()
    grads = {}
    for name, idx in (("action", 0), ("obs", 1)):
        for p in params:
            p.grad = None
        la, lo, _ = losses_for(diag_batch)
        (la if idx == 0 else lo).backward()
        grads[name] = torch.cat([p.grad.flatten().float().cpu()
                                 if p.grad is not None
                                 else torch.zeros(p.numel())
                                 for p in params])
        log("diag", name, "loss", round(float(la if idx == 0 else lo), 4))
    ga, go = grads["action"], grads["obs"]
    RESULTS["diagnostics"] = dict(
        grad_norm_action_mean=round(float(ga.norm()), 4),
        grad_norm_obs_mean=round(float(go.norm()), 4),
        grad_cosine=round(float(F.cosine_similarity(ga, go, dim=0)), 4),
        pooled_action_token_share=round(
            1.0 / (1.0 + RESULTS["data"]["obs_tokens"]), 4))
    log("DIAG", json.dumps(RESULTS["diagnostics"])); flush()
    del ga, go, grads
    torch.cuda.empty_cache()

    steps = STEPS0

    def train_arm(tag):
        nonlocal steps
        with torch.no_grad():
            for w in wrappers.values():
                w.B.zero_(); w.enabled = True
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        rng = random.Random(4242)          # identical data order all arms
        losses = []
        model.train()
        t_step = time.time()
        step = 0
        while step < steps:
            for gp in opt.param_groups:
                gp["lr"] = LR * min(1.0, (step + 1) / 3)
            batch = [train_tok[rng.randrange(len(train_tok))]
                     for _ in range(BATCH)]
            la, lo, pooled = losses_for(batch)
            if tag == "pooled":
                loss = pooled
            elif tag == "decoupled":
                loss = 0.5 * la + 0.5 * lo
            else:
                loss = la
            opt.zero_grad(); loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            losses.append((float(la), float(lo)))
            if step in (0, 9, 19, 39, steps - 1):
                log(tag, "step", step, "loss_action",
                    round(losses[-1][0], 4), "loss_obs",
                    round(losses[-1][1], 4), "grad_norm", round(gn, 3))
            step += 1
            if tag == "pooled" and step == 6:
                sps = (time.time() - t_step) / 6
                projected = (time.time() - T0) + sps * (3 * steps - 6) \
                    + 4 * 120 + 120
                RESULTS["pace"] = dict(s_per_step=round(sps, 2),
                                       projected_total_min=round(
                                           projected / 60, 1))
                log("PACE", json.dumps(RESULTS["pace"]))
                if projected > 80 * 60:
                    budget = int((80 * 60 - (time.time() - T0) - 600)
                                 // (3 * sps))
                    new_steps = max(36, min(steps, budget))
                    if new_steps < steps:
                        RESULTS["amendments"].append(
                            f"pace rule: s/step={sps:.2f}, projected "
                            f"{projected/60:.1f}min > 80min; steps/arm "
                            f"{steps} -> {new_steps} (equal all arms, "
                            f"before any arm evaluated)")
                        steps = new_steps
                        log("AMENDMENT", RESULTS["amendments"][-1])
                RESULTS["steps_actual"] = steps
                flush()
        RESULTS["losses"][tag] = dict(
            action_first5=round(sum(x[0] for x in losses[:5]) / 5, 4),
            action_last5=round(sum(x[0] for x in losses[-5:]) / 5, 4),
            obs_first5=round(sum(x[1] for x in losses[:5]) / 5, 4),
            obs_last5=round(sum(x[1] for x in losses[-5:]) / 5, 4),
            steps_run=len(losses), wall_s=round(time.time() - t_step))
        del opt
        torch.cuda.empty_cache(); flush()

    for tag in ("pooled", "decoupled", "action_only"):
        train_arm(tag)
        eval_arm(tag)

    A = RESULTS["arms"]
    learned = (max(A["decoupled"]["action_acc"],
                   A["action_only"]["action_acc"])
               >= A["base"]["action_acc"] + 0.20)
    ceiling = A["pooled"]["action_acc"] >= 0.90
    gain = A["decoupled"]["action_acc"] - A["pooled"]["action_acc"]
    lag = A["action_only"]["action_acc"] - A["decoupled"]["action_acc"]
    if not learned or ceiling:
        verdict = "INCONCLUSIVE"
    elif gain >= 0.10 and lag <= 0.10:
        verdict = "SUPPORTED"
    elif gain <= 0.03:
        verdict = "NEGATIVE"
    else:
        verdict = "PARTIAL"
    RESULTS["criteria"] = dict(learned=learned, ceiling=ceiling,
                               decoupled_gain_pp=round(gain * 100, 2),
                               decoupled_lag_vs_action_only_pp=round(
                                   lag * 100, 2))
    RESULTS["verdict"] = verdict
    RESULTS["steps_actual"] = steps
    RESULTS["wall_sec"] = round(time.time() - T0)
    RESULTS["peak_vram_gb"] = round(
        torch.cuda.max_memory_allocated() / 1e9, 2)
    flush()
    log("SUMMARY", json.dumps(dict(verdict=verdict,
                                   criteria=RESULTS["criteria"])))
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    if "--local-check" in sys.argv:
        tr, he = build_data()
        print(len(tr), len(he))
        print(tr[0]); print(he[0])
        assert not ({x["combo"] for x in tr} & {x["combo"] for x in he})
    else:
        main()
