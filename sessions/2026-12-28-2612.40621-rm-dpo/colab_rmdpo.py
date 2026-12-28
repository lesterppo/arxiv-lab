#!/usr/bin/env python3
"""RM-DPO (arXiv:2612.40621) bounded Colab T4 test. See PREREG.md.
Env: MODEL (default Qwen/Qwen3.5-9B), N_PAIRS, N_HELD, EPOCHS, DRY=1 (data+scorer only).
Writes /content/rmdpo_metrics.csv and /content/rmdpo_results.json; prints TRAIN_DONE last.
"""
import os, re, json, csv, math, random, subprocess, sys
from collections import defaultdict

MODEL = os.environ.get("MODEL", "Qwen/Qwen3.5-9B")
N_PAIRS = int(os.environ.get("N_PAIRS", "320"))
N_HELD = int(os.environ.get("N_HELD", "120"))
EPOCHS = int(os.environ.get("EPOCHS", "2"))
DRY = os.environ.get("DRY") == "1"
OUT = "/content" if os.path.isdir("/content") else "."

# ---------- synthetic schemas ----------
# table -> (columns, fk: col -> ref_table)
DOMAINS = {
 "shop": {
  "customers": ["customer_id","full_name","email","city","status","created_at"],
  "customer_accounts": ["account_id","customer_id","balance","status","created_at"],
  "orders": ["order_id","customer_id","total_amount","status","created_at"],
  "order_items": ["item_id","order_id","product_id","quantity","unit_price"],
  "order_history": ["history_id","order_id","event_type","status","created_at"],
  "products": ["product_id","product_name","category","price","stock_count","status"],
  "product_reviews": ["review_id","product_id","customer_id","rating","review_text","created_at"],
  "shipments": ["shipment_id","order_id","carrier","tracking_code","status","shipped_at"],
  "payments": ["payment_id","order_id","method","amount","status","paid_at"],
  "suppliers": ["supplier_id","supplier_name","city","status","created_at"],
  "supplier_products": ["supplier_id","product_id","cost_price","lead_days"],
 },
 "clinic": {
  "patients": ["patient_id","full_name","date_of_birth","city","status","created_at"],
  "patient_visits": ["visit_id","patient_id","doctor_id","visit_date","status"],
  "visit_notes": ["note_id","visit_id","author_id","note_text","created_at"],
  "doctors": ["doctor_id","full_name","specialty","department_id","status"],
  "departments": ["department_id","department_name","floor","status"],
  "appointments": ["appointment_id","patient_id","doctor_id","scheduled_at","status"],
  "prescriptions": ["prescription_id","visit_id","drug_id","dosage","status"],
  "drugs": ["drug_id","drug_name","category","unit_price","stock_count"],
  "lab_results": ["result_id","visit_id","test_name","result_value","status","created_at"],
  "invoices": ["invoice_id","patient_id","visit_id","amount","status","issued_at"],
  "invoice_items": ["item_id","invoice_id","description","amount","quantity"],
 },
 "school": {
  "students": ["student_id","full_name","class_id","city","status","created_at"],
  "student_grades": ["grade_id","student_id","course_id","score","term","status"],
  "courses": ["course_id","course_name","teacher_id","category","credits","status"],
  "course_materials": ["material_id","course_id","title","material_type","created_at"],
  "teachers": ["teacher_id","full_name","department_id","email","status"],
  "departments": ["department_id","department_name","building","status"],
  "enrollments": ["enrollment_id","student_id","course_id","enrolled_at","status"],
  "classrooms": ["classroom_id","building","capacity","status"],
  "classes": ["class_id","class_name","teacher_id","classroom_id","status"],
  "assignments": ["assignment_id","course_id","title","due_date","status"],
  "submissions": ["submission_id","assignment_id","student_id","submitted_at","status"],
 },
}
# FK edges (child.col -> parent table), parent key = first col of parent
FKS = {
 "customer_accounts":[("customer_id","customers")], "orders":[("customer_id","customers")],
 "order_items":[("order_id","orders"),("product_id","products")],
 "order_history":[("order_id","orders")],
 "product_reviews":[("product_id","products"),("customer_id","customers")],
 "shipments":[("order_id","orders")], "payments":[("order_id","orders")],
 "supplier_products":[("supplier_id","suppliers"),("product_id","products")],
 "patient_visits":[("patient_id","patients"),("doctor_id","doctors")],
 "visit_notes":[("visit_id","patient_visits")],
 "doctors":[("department_id","departments")],
 "appointments":[("patient_id","patients"),("doctor_id","doctors")],
 "prescriptions":[("visit_id","patient_visits"),("drug_id","drugs")],
 "lab_results":[("visit_id","patient_visits")],
 "invoices":[("patient_id","patients"),("visit_id","patient_visits")],
 "invoice_items":[("invoice_id","invoices")],
 "students":[("class_id","classes")],
 "student_grades":[("student_id","students"),("course_id","courses")],
 "courses":[("teacher_id","teachers")],
 "course_materials":[("course_id","courses")],
 "teachers":[("department_id","departments")],
 "enrollments":[("student_id","students"),("course_id","courses")],
 "classes":[("teacher_id","teachers"),("classroom_id","classrooms")],
 "assignments":[("course_id","courses")],
 "submissions":[("assignment_id","assignments"),("student_id","students")],
}

def schema_text(dom):
    lines = []
    for t, cols in DOMAINS[dom].items():
        fk = "; ".join(f"{c} -> {p}.{DOMAINS[dom][p][0]}" for c, p in FKS.get(t, []))
        lines.append(f"{t}({', '.join(cols)})" + (f"  FK: {fk}" if fk else ""))
    return "\n".join(lines)

def make_question(rng, dom):
    """Pick a chain/path of 2-3 tables via FK edges; template question + gold SQL."""
    tables = DOMAINS[dom]
    edges = []  # (child, col, parent)
    for child, fks in FKS.items():
        if child in tables:
            for col, parent in fks:
                edges.append((child, col, parent))
    e1 = rng.choice(edges)
    chain = [e1]  # joins
    used = {e1[0], e1[2]}
    if rng.random() < 0.65:  # extend to 3 tables
        cands = [e for e in edges if (e[0] in used) != (e[2] in used)]
        if cands:
            e2 = rng.choice(cands); chain.append(e2); used |= {e2[0], e2[2]}
    tabs = sorted(used)
    alias = {t: "t%d" % i for i, t in enumerate(tabs)}
    # select 2 non-key display columns from two different tables
    disp = []
    for t in tabs:
        cs = [c for c in tables[t] if not c.endswith("_id")]
        if cs: disp.append((t, rng.choice(cs)))
    rng.shuffle(disp); disp = disp[:2]
    # filter on a status/category/city-like column if present
    filt = None
    for t in tabs:
        for c in tables[t]:
            if c in ("status", "category", "city"):
                filt = (t, c, rng.choice(["active","pending","completed","north","general"])); break
        if filt: break
    from_t = tabs[0]
    joins = []
    joined = {from_t}
    pending = list(chain)
    while pending:
        for e in list(pending):
            child, col, parent = e
            if child in joined and parent not in joined:
                joins.append(f"JOIN {parent} {alias[parent]} ON {alias[child]}.{col} = {alias[parent]}.{tables[parent][0]}")
                joined.add(parent); pending.remove(e)
            elif parent in joined and child not in joined:
                joins.append(f"JOIN {child} {alias[child]} ON {alias[child]}.{col} = {alias[parent]}.{tables[parent][0]}")
                joined.add(child); pending.remove(e)
    sel = ", ".join(f"{alias[t]}.{c}" for t, c in disp)
    sql = f"SELECT {sel} FROM {from_t} {alias[from_t]} " + " ".join(joins)
    if filt: sql += f" WHERE {alias[filt[0]]}.{filt[1]} = '{filt[2]}'"
    q = (f"List {disp[0][1]} from {disp[0][0]} and {disp[1][1]} from {disp[1][0]}"
         + (f" where {filt[0]}.{filt[1]} is '{filt[2]}'" if filt else "")
         + f", joining through {', '.join(tabs)}. Use table aliases.")
    return {"domain": dom, "question": q, "gold": sql, "tables": tabs, "alias": alias, "disp": disp, "filt": filt}

def prompt_of(item):
    return (f"Schema:\n{schema_text(item['domain'])}\n\nQuestion: {item['question']}\n"
            "Write one SQL query using only tables and columns in the schema, "
            "with qualified column names and explicit JOIN ... ON conditions. Output only the SQL.")

# ---------- schema-risk scorer (schema alone, no execution, no gold) ----------
def risk_score(sql, dom):
    tables = DOMAINS[dom]
    s = " " + sql.strip().rstrip(";") + " "
    alias2tab, used_tabs = {}, []
    for m in re.finditer(r"\b(?:FROM|JOIN)\s+([a-z_][a-z0-9_]*)(?:\s+(?:AS\s+)?([a-z_][a-z0-9_]*))?", s, re.I):
        t, a = m.group(1).lower(), (m.group(2).lower() if m.group(2) else None)
        if a in ("on","where","join","group","order","limit"): a = None
        used_tabs.append(t); alias2tab[a or t] = t
    fab_tab = sum(1 for t in used_tabs if t not in tables)
    fab_col = wrong_col = 0
    all_cols = defaultdict(set)
    for t, cs in tables.items():
        for c in cs: all_cols[c].add(t)
    for m in re.finditer(r"\b([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\b", s, re.I):
        a, c = m.group(1).lower(), m.group(2).lower()
        t = alias2tab.get(a)
        if t is None or t not in tables:
            fab_col += 1
        elif c not in tables[t]:
            if c in all_cols: wrong_col += 1
            else: fab_col += 1
    # unqualified ambiguous columns in SELECT/WHERE (bare identifiers matching >1 used table)
    amb = 0
    body = re.sub(r"'[^']*'", "''", s)
    for m in re.finditer(r"(?<![\w.])([a-z_][a-z0-9_]*)(?![\w(])", body, re.I):
        w = m.group(1).lower()
        if w in all_cols and sum(1 for t in set(used_tabs) if t in tables and w in tables[t]) > 1:
            amb += 1
    # join graph connectivity over used real tables
    real = [t for t in dict.fromkeys(used_tabs) if t in tables]
    parent = {t: t for t in real}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for m in re.finditer(r"\b([a-z_][a-z0-9_]*)\.[a-z_][a-z0-9_]*\s*=\s*([a-z_][a-z0-9_]*)\.[a-z_][a-z0-9_]*", s, re.I):
        t1, t2 = alias2tab.get(m.group(1).lower()), alias2tab.get(m.group(2).lower())
        if t1 in parent and t2 in parent: parent[find(t1)] = find(t2)
    comps = len({find(t) for t in real}) if real else 1
    risk = 3*fab_tab + 2*fab_col + 2*wrong_col + 2*max(0, comps-1) + amb
    topo = fab_tab > 0 or fab_col > 0 or wrong_col > 0 or comps > 1
    parse_ok = bool(re.search(r"\bSELECT\b", s, re.I) and re.search(r"\bFROM\b", s, re.I) and used_tabs)
    return {"risk": risk, "topo": topo, "parse_ok": parse_ok, "fab_tab": fab_tab,
            "fab_col": fab_col, "wrong_col": wrong_col, "components": comps, "ambiguous": amb}

# ---------- candidates / pairs ----------
FAKE_COLS = ["total_price","customer_name","created_date","amount_total","owner_id","region_name","updated_at","display_name"]
FAKE_TABS = ["user_orders","customer_orders","order_details","patient_records","course_info","main_table","data_records"]
def candidates(rng, item):
    gold, dom, tabs, alias = item["gold"], item["domain"], item["tables"], item["alias"]
    cands = [("gold", gold)]
    # clean non-gold variant: swap select order
    m = re.match(r"SELECT (.+?), (.+?) FROM (.*)", gold)
    if m: cands.append(("clean_variant", f"SELECT {m.group(2)}, {m.group(1)} FROM {m.group(3)}"))
    t0, c0 = item["disp"][0]
    cands.append(("fab_col", gold.replace(f"{alias[t0]}.{c0}", f"{alias[t0]}.{rng.choice(FAKE_COLS)}", 1)))
    cands.append(("fab_tab", gold.replace(f"FROM {tabs[0]}", f"FROM {rng.choice(FAKE_TABS)}", 1)))
    if " ON " in gold:  # dropped join condition -> disconnected
        cands.append(("disconnected", re.sub(r" ON [^ ]+ = [^ ]+", "", gold, count=1)))
    # wrong-table column: column existing in another schema table but not this one
    others = [c for t, cs in DOMAINS[dom].items() if t != t0 for c in cs
              if c not in DOMAINS[dom][t0] and not c.endswith("_id")]
    if others:
        cands.append(("wrong_col", gold.replace(f"{alias[t0]}.{c0}", f"{alias[t0]}.{rng.choice(others)}", 1)))
    return [(k, sql, risk_score(sql, dom)) for k, sql in cands]

def build_data():
    rng = random.Random(20261228)
    doms = list(DOMAINS)
    train_items, seen = [], set()
    while len(train_items) < N_PAIRS:
        it = make_question(rng, rng.choice(doms))
        if it["question"] in seen: continue
        seen.add(it["question"]); train_items.append(it)
    pairs, pool = [], []
    for it in train_items:
        cands = candidates(rng, it)
        for kind, sql, r in cands:
            pool.append((r["risk"], 0 if kind in ("gold","clean_variant") else 1))
        lo = min(r["risk"] for _, _, r in cands); hi = max(r["risk"] for _, _, r in cands)
        chosen = rng.choice([c for c in cands if c[2]["risk"] == lo])
        rejected = rng.choice([c for c in cands if c[2]["risk"] > 0])  # random minimally-edited hallucination type
        pairs.append({"item": it, "chosen": chosen[1], "rejected": rejected[1],
                      "chosen_kind": chosen[0], "rejected_kind": rejected[0],
                      "risk_chosen": lo, "risk_rejected": rejected[2]["risk"]})
    # held-out: disjoint seed; in-distribution sanity: train-domain fresh questions
    rng_h = random.Random(987654)
    held, seen_h = [], set()
    while len(held) < N_HELD:
        it = make_question(rng_h, rng_h.choice(doms))
        if it["question"] in seen or it["question"] in seen_h: continue
        seen_h.add(it["question"]); held.append(it)
    held_pairs = []
    for it in held[:60]:
        cands = candidates(rng_h, it)
        lo = min(r["risk"] for _, _, r in cands); hi = max(r["risk"] for _, _, r in cands)
        held_pairs.append({"item": it,
                           "chosen": rng_h.choice([c for c in cands if c[2]["risk"]==lo])[1],
                           "rejected": rng_h.choice([c for c in cands if c[2]["risk"]==hi])[1]})
    # AUC of risk for hallucinated label
    pos = [r for r, y in pool if y == 1]; neg = [r for r, y in pool if y == 0]
    auc = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg) / (len(pos)*len(neg))
    return pairs, held, held_pairs, auc, len(pool)

def main():
    pairs, held, held_pairs, auc, pool_n = build_data()
    print(f"DATA pairs={len(pairs)} held={len(held)} pool={pool_n} auc={auc:.4f}", flush=True)
    from collections import Counter
    print("chosen kinds", Counter(p["chosen_kind"] for p in pairs),
          "rejected kinds", Counter(p["rejected_kind"] for p in pairs), flush=True)
    if DRY:
        print("example prompt:\n", prompt_of(pairs[0]["item"])[:800])
        print("chosen:", pairs[0]["chosen"]); print("rejected:", pairs[0]["rejected"])
        print("DRY_OK"); return

    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    os.environ.get("TF_SPEC","transformers>=4.57,<5.0"), "peft", "bitsandbytes", "accelerate"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model
    print("torch", torch.__version__, "cuda", torch.cuda.get_device_name(0), flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
    except Exception as e:
        print("AutoModelForCausalLM failed, trying ImageTextToText:", repr(e)[:300], flush=True)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    model = get_peft_model(model, lora)
    if os.environ.get('NO_GC') != '1':
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    def chat_prompt(item):
        msgs = [{"role": "user", "content": prompt_of(item)}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            return prompt_of(item) + "\nSQL:"

    def encode(item, completion):
        p = tok(chat_prompt(item), add_special_tokens=False)["input_ids"]
        c = tok(completion, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = (p + c)[:448]
        labels = ([-100]*len(p) + c)[:448]
        return ids, labels

    def seq_logprob(ids, labels):
        x = torch.tensor([ids], device=model.device)
        out = model(input_ids=x)
        tgt = torch.tensor(labels[1:], device=model.device)
        mask = tgt != -100
        logits = out.logits[0, :-1][mask].float()  # completion positions only
        lp = torch.log_softmax(logits, -1)
        return lp[torch.arange(mask.sum(), device=model.device), tgt[mask]].sum()

    @torch.no_grad()
    def margin(pairs_):
        model.eval(); ms = []
        for p in pairs_:
            ci, cl = encode(p["item"], p["chosen"]); ri, rl = encode(p["item"], p["rejected"])
            ms.append(float(seq_logprob(ci, cl) - seq_logprob(ri, rl)))
        return sum(ms)/len(ms)

    @torch.no_grad()
    def evaluate(items, tag):
        model.eval(); rows = []
        tok.padding_side = "left"
        for i in range(0, len(items), 8):
            batch = items[i:i+8]
            enc = tok([chat_prompt(it) for it in batch], return_tensors="pt",
                      padding=True, add_special_tokens=False).to(model.device)
            gen = model.generate(**enc, max_new_tokens=90, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
            for j, it in enumerate(batch):
                txt = tok.decode(gen[j][enc["input_ids"].shape[1]:], skip_special_tokens=True)
                m = re.search(r"SELECT\b.*?;", txt, re.I | re.S) or re.search(r"SELECT\b.*", txt, re.I | re.S)
                sql = (m.group(0) if m else txt).strip()
                r = risk_score(sql, it["domain"]); r["sql"] = sql[:300]
                rows.append(r)
        tok.padding_side = "right"
        agg = {"stage": tag, "n": len(rows),
               "hallucination_rate": round(sum(r["topo"] for r in rows)/len(rows), 4),
               "parse_rate": round(sum(r["parse_ok"] for r in rows)/len(rows), 4),
               "mean_risk": round(sum(r["risk"] for r in rows)/len(rows), 4)}
        print("EVAL", json.dumps(agg), flush=True)
        print("SAMPLE", tag, rows[0]["sql"], flush=True)
        return agg

    rows = []
    base_margin = margin(held_pairs); print("MARGIN base", round(base_margin, 3), flush=True)
    rows.append(evaluate(held, "base_held"))
    rows.append(evaluate([p["item"] for p in pairs[:40]], "base_indist"))

    # ---- DPO training ----
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=7e-5)
    rng = random.Random(7); step = 0; losses = []
    enc_pairs = [(encode(p["item"], p["chosen"]), encode(p["item"], p["rejected"]),
                  0.5*(p["risk_rejected"]-p["risk_chosen"])/(1+p["risk_rejected"])) for p in pairs]
    for ep in range(EPOCHS):
        order = list(range(len(enc_pairs))); rng.shuffle(order)
        for bi in range(0, len(order), 2):
            opt.zero_grad(); loss_sum = 0.0
            for idx in order[bi:bi+2]:
                (ci, cl), (ri, rl), marg = enc_pairs[idx]
                model.train()
                pc = seq_logprob(ci, cl); pr = seq_logprob(ri, rl)
                with torch.no_grad():
                    with model.disable_adapter():
                        rc = seq_logprob(ci, cl); rr = seq_logprob(ri, rl)
                loss = -torch.nn.functional.logsigmoid(0.1*((pc-rc)-(pr-rr)) - marg)
                (loss/2).backward(); loss_sum += float(loss)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); step += 1; losses.append(loss_sum/2)
            if step % 40 == 0:
                print(f"TRAIN step {step} loss {sum(losses[-40:])/len(losses[-40:]):.4f}", flush=True)
    print(f"TRAIN done steps={step} loss_first40={sum(losses[:40])/40:.4f} loss_last40={sum(losses[-40:])/40:.4f}", flush=True)

    dpo_margin = margin(held_pairs); print("MARGIN dpo", round(dpo_margin, 3), flush=True)
    rows.append(evaluate(held, "dpo_held"))
    rows.append(evaluate([p["item"] for p in pairs[:40]], "dpo_indist"))

    b = next(r for r in rows if r["stage"] == "base_held")
    d = next(r for r in rows if r["stage"] == "dpo_held")
    rel = (b["hallucination_rate"]-d["hallucination_rate"])/b["hallucination_rate"] if b["hallucination_rate"] else 0.0
    crit = {"C1_auc>=0.95": auc >= 0.95,
            "C2_base_measured": True, "C2_ceiling_base<0.05": b["hallucination_rate"] < 0.05,
            "C3_reduction": bool(rel >= 0.30 or (b["hallucination_rate"]-d["hallucination_rate"]) >= 0.05),
            "C4_margin_up": dpo_margin > base_margin,
            "C5_parse>=0.90": d["parse_rate"] >= 0.90}
    verdict = ("SUPPORTED" if all([crit["C1_auc>=0.95"], crit["C3_reduction"],
                                   crit["C4_margin_up"], crit["C5_parse>=0.90"]])
               else "PARTIAL")
    summary = {"model": MODEL, "n_pairs": len(pairs), "n_held": len(held), "epochs": EPOCHS,
               "steps": step, "candidate_pool": pool_n, "risk_auc": round(auc, 4),
               "margin_base": round(base_margin, 3), "margin_dpo": round(dpo_margin, 3),
               "rel_reduction": round(rel, 4), "rows": rows, "criteria": crit,
               "driver_verdict": verdict,
               "peak_vram_gb": round(torch.cuda.max_memory_allocated()/1e9, 2)}
    with open(f"{OUT}/rmdpo_results.json", "w") as f: json.dump(summary, f, indent=1)
    with open(f"{OUT}/rmdpo_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stage","n","hallucination_rate","parse_rate","mean_risk"])
        w.writeheader(); w.writerows(rows)
    print("SUMMARY", json.dumps(summary), flush=True)
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
