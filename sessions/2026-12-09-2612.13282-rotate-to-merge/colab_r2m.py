#!/usr/bin/env python3
"""R2M Rotate-to-Merge (arXiv:2612.13282) bounded live test on Colab T4.

Paper claim (from abstract): merging task-specific parameter updates suffers
cross-task interference; aggregate task-vector alignment conceals local
conflicts between individual singular components (positive/negative
interactions offset). R2M jointly learns orthogonal rotations of the left and
right singular vectors of each task update under a singular-value-weighted
alignment objective encouraging pairwise directional agreement on input and
output sides, optimized on the orthogonal manifold, plus energy-aware
aggregation that reduces the influence of high-magnitude updates.

Bounded implementation (documented simplifications vs the paper):
- Task updates are LoRA deltas (rank 16) of Qwen3.5-9B NF4 QLoRA, two
  synthetic cue-conditioned triple-classification tasks with overlapping
  inputs/tokens and correlated-but-distinct rules:
    ALPHA: A if x<y<z (increasing) else B
    BETA : A if x>z else B          (3-digit triples)
  512 train / 192 held-out per task, answer-token loss, batch 16, 80 steps
  (attempt 3 OOM'd at batch 32 on first step; same example count),
  lr 2e-4 cosine, 2 seeds (paired LoRA init across tasks within a seed).
- Per target module, exact thin SVD of each delta via QR of the LoRA factors
  (rank-16 space). Rotations RaL/RaR/RbL/RbR are 16x16 orthogonal matrices
  parameterized as expm(skew-symmetric), learned jointly for all modules by
  Adam (300 steps) on:
    loss = -alignment + LAMBDA * preservation
    alignment    = <Da',Db'>_F / (||Da||_F ||Db||_F)
                   = sum_ij sa_i sb_j (Ua'^T Ub')_ij (Va'^T Vb')_ij / norms
                   (the singular-value-weighted pairwise directional
                   agreement of the abstract, both sides)
    preservation = 0.5*(||Da'-Da||^2/||Da||^2 + ||Db'-Db||^2/||Db||^2)
  with Da' = Ua RaL diag(sa) RaR^T Va^T (column/row subspaces and singular
  values exactly preserved; only component pairing/orientation changes).
  LAMBDA=1.0 primary, pre-registered before any real-delta data (attempt 1
  died at model load: transformers<5.0 has no qwen3_5; its synthetic check at
  lambda=0.5 gave distortion 0.67, motivating lambda=1.0 primary plus 0.5/2.0
  sensitivity arms; proven recipe transformers==5.20.2/peft==0.22.0).
  The abstract does not state a preservation term;
  without one the alignment term alone can rotate a delta arbitrarily far
  from its task function, which no merging method intends).
- Energy-aware aggregation: per module, ca = (1/Ea)/(1/Ea+1/Eb),
  cb = (1/Eb)/(1/Ea+1/Eb), E = ||delta||_F^2 (high-magnitude update gets
  proportionally less weight; ca+cb=1).
- Merged deltas are injected exactly as rank-32 LoRA adapters
  (B=[sqrt(ca) Ua Ma, sqrt(cb) Ub Mb], A=[sqrt(ca) Va^T; sqrt(cb) Vb^T],
  alpha=r=32 so scale=1), Ma = RaL diag(sa) RaR^T or diag(sa) unrotated.

Arms (per seed): base, A only, B only, naive_mean (0.5/0.5), naive_sum
(1/1), energy_only, r2m_rot (rotated, 0.5/0.5), r2m_full (rotated +
energy-aware). Metrics: held-out acc per task + mean gold-logit margin
(continuous, discriminates at acc ceiling), alignment cosine and weighted
negative-interaction fraction before/after rotation, rotation
orthogonality error, relative delta distortion from rotation.

Synthetic mechanism check (banked first): constructed delta pair whose
aggregate cosine is positive while a large weighted fraction of singular
component interactions is negative; the same R2M optimizer must raise the
alignment cosine at bounded distortion.

Pre-registered criteria:
- Premise: mean single-task acc >= 0.85 on both tasks AND naive_mean merged
  avg acc >= 3pp below the single-task avg (or margin retention < 0.8).
- SUPPORTED: premise holds, alignment cosine improves, and r2m_full merged
  avg acc >= naive_mean + 2pp (mean of seeds), or acc within 1pp of
  naive_mean with mean margin >= 10% relatively higher.
- NEGATIVE: premise holds, alignment improves, but r2m_full merged avg acc
  <= naive_mean - 2pp (and margin not higher).
- INCONCLUSIVE: premise fails (tasks not learned, or no measurable naive
  interference to resolve).
"""
import csv, json, math, os, random, subprocess, sys, time

MODEL = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-9B")
OUT_CSV = "/content/r2m_metrics.csv"
OUT_JSON = "/content/r2m_results.json"
BATCH, STEPS, LR, SEEDS = 16, 80, 2e-4, [0, 1]  # attempt3 OOM batch32; same examples
LAMBDA, ROT_STEPS, ROT_LR = 1.0, 300, 0.05  # primary; sensitivity arms 0.5/2.0
RANK = 16
T0 = time.time()
RESULTS = dict(model=MODEL, batch=BATCH, steps=STEPS, lr=LR, seeds=SEEDS,
               lambda_preserve=LAMBDA, arms={}, synthetic=None, merge_stats={})
ROWS = []

def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

def flush():
    if ROWS:
        with open(OUT_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
            w.writeheader(); w.writerows(ROWS)
    with open(OUT_JSON, "w") as f:
        json.dump(RESULTS, f, indent=2)

# ---------------------------------------------------------------- data
def gen_triples_balanced(task, n, seed, seen):
    # per-task balanced labels (attempt 2 aborted pre-training: shared random
    # triples give ALPHA 85/15 labels, masking interference; joint balance is
    # impossible since increasing => x<z, so each task gets its own balanced
    # triple set from the same distribution)
    rng = random.Random(seed)
    out, need = [], {0: n // 2, 1: n - n // 2}
    while len(out) < n:
        t = tuple(rng.randint(100, 999) for _ in range(3))
        if len(set(t)) < 3 or tuple(sorted(t)) in seen or need[label(task, t)] == 0:
            continue
        seen.add(tuple(sorted(t))); need[label(task, t)] -= 1; out.append(t)
    rng.shuffle(out)
    return out

def label(task, t):
    if task == "ALPHA":
        return 0 if t[0] < t[1] < t[2] else 1
    return 0 if t[0] > t[2] else 1

def prompt(task, t):
    return f"{task} task: classify the triple {t[0]}, {t[1]}, {t[2]} ->"

# ---------------------------------------------------------------- R2M core
def r2m_optimize(torch, GaL, Gr, sa, sb, steps=ROT_STEPS, lr=ROT_LR, lam=LAMBDA):
    """GaL (N,r,r)=Ua^T Ub, Gr (N,r,r)=Va^T Vb, sa/sb (N,r).
    Returns Ma, Mb (N,r,r) rotated cores, stats dict."""
    dev = GaL.device
    N, r, _ = GaL.shape
    X = [torch.zeros(N, r, r, device=dev, requires_grad=True) for _ in range(4)]
    opt = torch.optim.Adam(X, lr=lr)
    Sa = torch.diag_embed(sa); Sb = torch.diag_embed(sb)
    na = (sa ** 2).sum(1).sqrt(); nb = (sb ** 2).sum(1).sqrt()

    def cores():
        RaL, RaR, RbL, RbR = [torch.matrix_exp(x - x.transpose(1, 2)) for x in X]
        Ma = RaL @ Sa @ RaR.transpose(1, 2)
        Mb = RbL @ Sb @ RbR.transpose(1, 2)
        return Ma, Mb, (RaL, RaR, RbL, RbR)

    def stats(Ma, Mb):
        # <Da',Db'> = trace(Ma^T GaL Mb Gr^T)
        inner = torch.einsum('nij,njk,nkl,nil->n', Ma, GaL, Mb, Gr)
        align = inner / (na * nb)
        dist_a = ((Ma - Sa) ** 2).sum((1, 2)) / (na ** 2)
        dist_b = ((Mb - Sb) ** 2).sum((1, 2)) / (nb ** 2)
        return align, dist_a, dist_b

    with torch.no_grad():
        a0, _, _ = stats(Sa, Sb)
    for step in range(steps):
        Ma, Mb, _ = cores()
        align, da, db = stats(Ma, Mb)
        loss = (-align + lam * 0.5 * (da + db)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Ma, Mb, Rs = cores()
        a1, da, db = stats(Ma, Mb)
        orth = max(float((R.transpose(1, 2) @ R -
                          torch.eye(r, device=dev)).abs().max()) for R in Rs)
    st = dict(align_before=float(a0.mean()), align_after=float(a1.mean()),
              align_before_min=float(a0.min()), align_after_min=float(a1.min()),
              frac_modules_align_improved=float((a1 > a0).float().mean()),
              distortion_a=float(da.sqrt().mean()), distortion_b=float(db.sqrt().mean()),
              orth_err=orth)
    return Ma.detach(), Mb.detach(), st

def neg_interaction_frac(torch, GaL, Gr, sa, sb):
    """Weighted fraction of singular-component pairwise interactions that are
    negative: P_ij = sa_i sb_j (Ua^T Ub)_ij (Va^T Vb)_ij."""
    P = sa.unsqueeze(2) * sb.unsqueeze(1) * GaL * Gr
    neg = -P[P < 0].sum(); tot = P.abs().sum()
    return float(neg / tot) if tot > 0 else 0.0

def synthetic_check(torch):
    g = torch.Generator().manual_seed(0)
    d, r = 64, 8
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    Ua, Va = Q[:, :r], Q[:, r:2 * r]
    sa = torch.tensor([4., 2, 1.5, 1, 0.8, 0.6, 0.5, 0.4])
    Ub, Vb = Ua.clone(), Va.clone()
    for i in range(1, r):
        Ub[:, i] = -Ua[:, i] if i % 2 else Q[:, 2 * r + i]
    sb = sa.clone()
    GaL = (Ua.T @ Ub).unsqueeze(0); Gr = (Va.T @ Vb).unsqueeze(0)
    neg0 = neg_interaction_frac(torch, GaL, Gr, sa.unsqueeze(0), sb.unsqueeze(0))
    Ma, Mb, st = r2m_optimize(torch, GaL, Gr, sa.unsqueeze(0), sb.unsqueeze(0))
    # after-rotation component interactions in rotated bases are not directly
    # P_ij; report alignment/distortion from optimizer stats instead.
    out = dict(agg_cosine_before=st["align_before"],
               weighted_neg_frac_before=neg0,
               align_after=st["align_after"],
               distortion_a=st["distortion_a"], distortion_b=st["distortion_b"],
               orth_err=st["orth_err"])
    log("SYNTHETIC", json.dumps(out))
    return out

# ---------------------------------------------------------------- main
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
    RESULTS["synthetic"] = synthetic_check(torch)
    flush()
    install()
    log("deps installed")
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    a_id = tok.encode(" A", add_special_tokens=False)
    b_id = tok.encode(" B", add_special_tokens=False)
    assert len(a_id) == 1 and len(b_id) == 1, (a_id, b_id)
    ans_ids = [a_id[0], b_id[0]]

    data = {}
    for task in ("ALPHA", "BETA"):
        seen = set()
        train_t = gen_triples_balanced(task, 512, 100, seen)
        test_t = gen_triples_balanced(task, 192, 200, seen)
        data[task] = dict(
            train_p=[prompt(task, t) for t in train_t],
            train_y=[label(task, t) for t in train_t],
            test_p=[prompt(task, t) for t in test_t],
            test_y=[label(task, t) for t in test_t])
    for task in data:
        log(task, "train label balance", sum(data[task]["train_y"]) / 512,
            "test", sum(data[task]["test_y"]) / 192)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False
    model.eval()
    log(f"model loaded vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    def last_logits(m, enc):
        try:
            return m(**enc, logits_to_keep=1).logits[:, -1, :]
        except TypeError:
            return m(**enc).logits[:, -1, :]

    @torch.no_grad()
    def eval_task(task):
        prompts, y = data[task]["test_p"], data[task]["test_y"]
        outs = []
        for i in range(0, len(prompts), 32):
            enc = tok(prompts[i:i + 32], return_tensors="pt",
                      padding=True).to("cuda")
            outs.append(last_logits(model, enc).float().cpu())
        lg = torch.cat(outs)[:, ans_ids]
        pred = lg.argmax(1).tolist()
        acc = sum(int(p == t) for p, t in zip(pred, y)) / len(y)
        gold = lg[range(len(y)), y]
        other = lg[range(len(y)), [1 - t for t in y]]
        return acc, float((gold - other).mean())

    def record(arm, seed):
        accA, marA = eval_task("ALPHA")
        accB, marB = eval_task("BETA")
        row = dict(arm=arm, seed=seed, acc_alpha=round(accA, 4),
                   acc_beta=round(accB, 4), avg_acc=round((accA + accB) / 2, 4),
                   margin_alpha=round(marA, 4), margin_beta=round(marB, 4),
                   avg_margin=round((marA + marB) / 2, 4),
                   elapsed_s=round(time.time() - T0))
        ROWS.append(row); RESULTS["arms"][f"{arm}_s{seed}"] = row; flush()
        log("ARM", json.dumps(row))
        return row

    # adapters: task adapters r16; merged adapters r32 created later
    lora16 = LoraConfig(r=RANK, lora_alpha=32, lora_dropout=0.0, bias="none",
                        task_type="CAUSAL_LM",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                        "gate_proj", "up_proj", "down_proj"])
    torch.manual_seed(1234)
    model = get_peft_model(model, lora16, adapter_name="ALPHA_s0")
    for name in ["BETA_s0", "ALPHA_s1", "BETA_s1"]:
        torch.manual_seed(1234)  # paired init
        model.add_adapter(name, lora16)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    with model.disable_adapter():
        record("base", -1)

    # ---- train task adapters ----
    for seed in SEEDS:
        for task in ("ALPHA", "BETA"):
            name = f"{task}_s{seed}"
            model.set_adapter(name); model.train()
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
            rng = random.Random(1000 + seed)
            order = []
            while len(order) < STEPS * BATCH:
                idx = list(range(512)); rng.shuffle(idx); order += idx
            batches = [order[i * BATCH:(i + 1) * BATCH] for i in range(STEPS)]
            gold_all = torch.tensor([ans_ids[y] for y in data[task]["train_y"]])
            losses = []
            for step, idx in enumerate(batches):
                for gparam in opt.param_groups:
                    if step < 4:
                        gparam["lr"] = LR * (step + 1) / 4
                    else:
                        p = (step - 4) / max(1, STEPS - 4)
                        gparam["lr"] = LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
                enc = tok([data[task]["train_p"][i] for i in idx],
                          return_tensors="pt", padding=True).to("cuda")
                logits = last_logits(model, enc).float()
                loss = F.cross_entropy(logits, gold_all[idx].to("cuda"))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); losses.append(float(loss.item()))
                if step % 10 == 0 or step == STEPS - 1:
                    log(name, "step", step, "loss", round(losses[-1], 4))
            model.eval()
            RESULTS.setdefault("train_loss", {})[name] = round(
                sum(losses[-8:]) / len(losses[-8:]), 4)
            record(task.lower() + "_only", seed)

    # ---- extract deltas, build merged arms ----
    modules = {}  # name -> module with lora_A/B
    for mname, mod in model.named_modules():
        if hasattr(mod, "lora_A") and "ALPHA_s0" in mod.lora_A:
            modules[mname] = mod
    log("lora modules:", len(modules))
    RESULTS["n_lora_modules"] = len(modules)

    def thin_svd(adapter, mname):
        mod = modules[mname]
        A = mod.lora_A[adapter].weight.detach().float()   # (r, in)
        B = mod.lora_B[adapter].weight.detach().float()   # (out, r)
        scale = 32 / RANK
        Qb, Rb = torch.linalg.qr(B)                       # (out,r),(r,r)
        Qa, Ra = torch.linalg.qr(A.T)                     # (in,r),(r,r)
        Uc, S, Vc = torch.linalg.svd(scale * Rb @ Ra.T)
        return Qb @ Uc, S, Qa @ Vc                        # U, s, V

    lora32 = LoraConfig(r=2 * RANK, lora_alpha=2 * RANK, lora_dropout=0.0,
                        bias="none", task_type="CAUSAL_LM",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                        "gate_proj", "up_proj", "down_proj"])
    for seed in SEEDS:
        names = list(modules.keys())
        Ua_l, sa_l, Va_l, Ub_l, sb_l, Vb_l = [], [], [], [], [], []
        for mname in names:
            Ua, sa, Va = thin_svd(f"ALPHA_s{seed}", mname)
            Ub, sb, Vb = thin_svd(f"BETA_s{seed}", mname)
            Ua_l.append(Ua); sa_l.append(sa); Va_l.append(Va)
            Ub_l.append(Ub); sb_l.append(sb); Vb_l.append(Vb)
        sa_t = torch.stack(sa_l); sb_t = torch.stack(sb_l)
        GaL = torch.stack([Ua_l[i].T @ Ub_l[i] for i in range(len(names))])
        Gr = torch.stack([Va_l[i].T @ Vb_l[i] for i in range(len(names))])
        neg0 = neg_interaction_frac(torch, GaL, Gr, sa_t, sb_t)
        Ma_rot, Mb_rot, st = r2m_optimize(torch, GaL, Gr, sa_t, sb_t)
        st["weighted_neg_frac_before"] = neg0
        st["mean_singular_a_top"] = float(sa_t[:, 0].mean())
        st["mean_singular_b_top"] = float(sb_t[:, 0].mean())
        RESULTS["merge_stats"][f"seed{seed}"] = st; flush()
        log(f"MERGE_STATS seed{seed}", json.dumps(st))

        Ea = (sa_t ** 2).sum(1); Eb = (sb_t ** 2).sum(1)
        ca_e = (1 / Ea) / (1 / Ea + 1 / Eb)
        cb_e = (1 / Eb) / (1 / Ea + 1 / Eb)
        Sa_t = torch.diag_embed(sa_t); Sb_t = torch.diag_embed(sb_t)
        ones = torch.ones(len(names)); half = 0.5 * ones
        arms = {
            "naive_mean": (Sa_t, Sb_t, half, half),
            "naive_sum": (Sa_t, Sb_t, ones, ones),
            "energy_only": (Sa_t, Sb_t, ca_e, cb_e),
            "r2m_rot": (Ma_rot, Mb_rot, half, half),
            "r2m_full": (Ma_rot, Mb_rot, ca_e, cb_e),
        }
        for lam_s, tag in ((0.5, "r2m_full_lam05"), (2.0, "r2m_full_lam2")):
            Ma_s, Mb_s, st_s = r2m_optimize(torch, GaL, Gr, sa_t, sb_t, lam=lam_s)
            RESULTS["merge_stats"][f"seed{seed}_{tag}"] = st_s
            log(f"MERGE_STATS seed{seed} {tag}", json.dumps(st_s))
            arms[tag] = (Ma_s, Mb_s, ca_e, cb_e)
        flush()
        for arm, (Ma, Mb, ca, cb) in arms.items():
            aname = f"{arm}_s{seed}"
            torch.manual_seed(7)
            model.add_adapter(aname, lora32)
            with torch.no_grad():
                for i, mname in enumerate(names):
                    mod = modules[mname]
                    Bm = torch.cat([math.sqrt(float(ca[i])) * (Ua_l[i] @ Ma[i]),
                                    math.sqrt(float(cb[i])) * (Ub_l[i] @ Mb[i])],
                                   dim=1)                     # (out, 32)
                    Am = torch.cat([math.sqrt(float(ca[i])) * Va_l[i].T,
                                    math.sqrt(float(cb[i])) * Vb_l[i].T],
                                   dim=0)                     # (32, in)
                    mod.lora_B[aname].weight.copy_(
                        Bm.to(mod.lora_B[aname].weight.dtype))
                    mod.lora_A[aname].weight.copy_(
                        Am.to(mod.lora_A[aname].weight.dtype))
            model.set_adapter(aname); model.eval()
            record(arm, seed)

    RESULTS["wall_sec"] = round(time.time() - T0)
    RESULTS["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    flush()
    log("SUMMARY", json.dumps(RESULTS["arms"]))
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
