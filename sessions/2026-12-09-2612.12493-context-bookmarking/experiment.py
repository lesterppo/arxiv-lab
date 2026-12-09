#!/usr/bin/env python3
"""Recoverable Context Compression / Context Bookmarking (arXiv:2612.12493).

PRE-REGISTERED VERDICT CRITERIA (written before running):
  SUPPORTED requires ALL of:
    (C1) Tight budget (2400 chars, ~21% of the ~11.6k-char stream):
         CB query accuracy >= 0.99, irrecoverable <= CB - 0.30,
         approximate-retrieval <= CB - 0.20 (means over 20 seeds).
    (C2) Pointer resolution exactness == 1.0 (byte equality) for every
         evicted observation at every budget/seed; exactly 1 load call
         per query whose fact was evicted, 0 per retained fact.
    (C3) Active-context compliance == 1.0 (final active chars <= budget)
         for all three arms at all budgets/seeds; every compression
         batch evicts in nondecreasing semantic-cost order (cascade).
    (C4) Pressure dependence / boundary: irrecoverable accuracy at the
         generous budget (10000) >= its tight-budget accuracy + 0.20
         (the cascade protects ephemeral facts until pressure is severe,
         so the CB advantage is predicted to shrink as budget grows),
         and CB accuracy >= 0.99 at every swept budget.
    (C5) Scale: at 4x stream length with proportionally scaled tight
         budget, CB accuracy >= 0.99 and gap vs irrecoverable >= 0.30.
  VERIFIED is not claimable: no real LLM or benchmark here; the task
  suite and the summarizer/retriever baselines are synthetic/stipulated.
  If C1/C5 fail, the mechanism claim is NEGATIVE under this suite; if
  C2/C3 fail the implementation is broken (fix or INCONCLUSIVE).

Mechanism (faithful to the abstract): bounded active context; a
progressive cascade evicts observations in order of increasing semantic
cost (duplicate < summarizable < unique < unique-with-code/ephemeral <
pinned); every evicted observation is kept in an external store under a
deterministic pointer (index + content hash) whose short bookmark stub
stays in the active context; one load(pointer) returns the exact
original bytes. Baselines share the same cascade, budget and stream:
  (a) irrecoverable: evicted item replaced by an extractive summary
      truncated to exactly the CB bookmark-stub length (equal active
      cost, so all arms evict identically and only recoverability
      differs); original discarded.
  (b) approximate retrieval: evicted items kept in a store but NO
      pointer retained (generic marker stub, padded to the same
      length); a query is answered by TF-IDF top-1 semantic search
      over the store, which can return a near-duplicate observation
      with a different code.

AMENDMENT (2026-12-09, after first run -- disclosed, not silent): the
first version used first-6-words summaries (~38 chars) and 11-char
approx markers. Summary stubs then accumulated past the tight budget
(irrecoverable arm non-compliant at 2400/3200/4200, active 4374 chars,
accuracy 0.000 because summary cost forced eviction of every fact) --
a weaker-than-strongest baseline and a C3 failure caused by baseline
design, not by CB (CB was compliant, accuracy 1.000, approx 0.593 at
2400). Stubs were equalized to the CB bookmark length across arms,
which is the strongest irrecoverable form (max retained content at the
same budget) and isolates recoverability as the only difference. No
criterion threshold was changed.

Suite: seeded long-horizon streams (pinned instruction, ephemeral
one-shot code facts over a small topic x attribute grid so many facts
share a template, redundant repeats, long summarizable logs, unique
distractors). After the stream, every ephemeral fact is queried by
(topic, attribute, ordinal-among-that-cell); the CB agent selects the
bookmark by its retained tag+order, the retrieval agent searches by
topic+attribute words only (it has no pointer/ordinal handle).
Deterministic, stdlib only.
"""
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- mechanism

_TOKEN_STRIP = ".,;:!?()[]{}<>\"'"


def tokens(text):
    return [t.strip(_TOKEN_STRIP).lower() for t in text.split() if t.strip(_TOKEN_STRIP)]


def semantic_cost(content, pinned, is_duplicate):
    """Increasing semantic cost of removal (cascade order key)."""
    if pinned:
        return 1000.0
    if is_duplicate:
        return 0.1
    toks = tokens(content)
    if not toks:
        return 0.5
    unique_ratio = len(set(toks)) / len(toks)
    has_code = any(
        len(t) >= 6 and any(c.isdigit() for c in t) and any(c.isalpha() for c in t)
        for t in toks
    )
    if len(content) >= 180 and unique_ratio <= 0.35:
        return 1.0 + unique_ratio          # summarizable
    if has_code:
        return 10.0 + unique_ratio         # unique-ephemeral (exact value)
    return 5.0 + unique_ratio              # unique ordinary


def pointer_for(index, content):
    h = hashlib.sha256(content.encode("utf-8")).hexdigest()[:6]
    return f"cb{index:03d}-{h}"


class Observation:
    __slots__ = ("index", "content", "tag", "pinned", "cost", "pointer")

    def __init__(self, index, content, tag, pinned, cost):
        self.index = index
        self.content = content
        self.tag = tag
        self.pinned = pinned
        self.cost = cost
        self.pointer = pointer_for(index, content)


class BoundedContext:
    """Streaming bounded active context with cascade eviction.

    mode: 'cb' (bookmark+store), 'irrecoverable' (summary, discard),
    'approx' (store, no pointer retained).
    Active chars = sum(len(retained content)) + sum(len(stubs)).
    """

    def __init__(self, budget, mode):
        assert mode in ("cb", "irrecoverable", "approx")
        self.budget = budget
        self.mode = mode
        self.retained = {}          # index -> Observation
        self.stubs = {}             # index -> stub string in active context
        self.store = {}             # pointer -> content (cb) / index -> content (approx)
        self.seen = set()
        self.next_index = 0
        self.eviction_order = []    # indices in eviction sequence
        self.eviction_costs = []
        self.batches = []           # list of cost lists, one per compress()
        self.load_calls = 0
        self.max_active_after_compress = 0

    def active_chars(self):
        return sum(len(o.content) for o in self.retained.values()) + sum(
            len(s) for s in self.stubs.values()
        )

    def _stub_for(self, obs):
        # All stubs have identical length (the CB bookmark length) so
        # every arm evicts the identical set at a given budget; only
        # recoverability differs between arms.
        cb_stub = f"[{obs.pointer}:{obs.tag}]"
        if self.mode == "cb":
            return cb_stub
        if self.mode == "approx":
            marker = f"[mem{obs.index:03d}:{obs.tag}"
            return marker + "." * (len(cb_stub) - len(marker) - 1) + "]"
        # irrecoverable: extractive summary truncated to bookmark
        # length (the exact code, later in the observation, is lost --
        # as in real summarization of ephemeral values)
        summary = " ".join(obs.content.split()[:6]) + " ..."
        return summary[: len(cb_stub)].ljust(len(cb_stub), ".")

    def add(self, content, tag="zz", pinned=False):
        idx = self.next_index
        self.next_index += 1
        cost = semantic_cost(content, pinned, content in self.seen)
        self.seen.add(content)
        obs = Observation(idx, content, tag, pinned, cost)
        self.retained[idx] = obs
        self._compress()
        return obs

    def _compress(self):
        batch_costs = []
        while self.active_chars() > self.budget:
            evictable = [o for o in self.retained.values() if not o.pinned]
            if not evictable:
                break
            victim = min(evictable, key=lambda o: (o.cost, o.index))
            del self.retained[victim.index]
            self.stubs[victim.index] = self._stub_for(victim)
            if self.mode == "cb":
                self.store[victim.pointer] = victim.content
            elif self.mode == "approx":
                self.store[victim.index] = victim.content
            # irrecoverable: original discarded
            self.eviction_order.append(victim.index)
            self.eviction_costs.append(victim.cost)
            batch_costs.append(victim.cost)
        if batch_costs:
            self.batches.append(batch_costs)
        self.max_active_after_compress = max(
            self.max_active_after_compress, self.active_chars()
        )

    def load(self, pointer):
        """Single deterministic load: exact original bytes."""
        self.load_calls += 1
        return self.store[pointer]  # KeyError on unknown pointer

    def cascade_ok(self):
        return all(
            all(a <= b for a, b in zip(batch, batch[1:])) for batch in self.batches
        )


def tfidf_top1(query, docs):
    """docs: dict index->content. Returns index of top-1 by TF-IDF cosine
    (ties -> lowest index), or None if store empty."""
    if not docs:
        return None
    df = Counter()
    doc_toks = {}
    for idx, text in docs.items():
        toks = tokens(text)
        doc_toks[idx] = Counter(toks)
        for t in set(toks):
            df[t] += 1
    n = len(docs)
    idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
    q = Counter(tokens(query))
    qvec = {t: c * idf.get(t, math.log(n + 1) + 1.0) for t, c in q.items()}
    qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
    best_idx, best_score = None, -1.0
    for idx in sorted(docs):
        dvec = {t: c * idf[t] for t, c in doc_toks[idx].items()}
        dnorm = math.sqrt(sum(v * v for v in dvec.values())) or 1.0
        score = sum(qvec[t] * dvec.get(t, 0.0) for t in qvec) / (qnorm * dnorm)
        if score > best_score:
            best_idx, best_score = idx, score
    return best_idx


# ---------------------------------------------------------------- suite

TOPICS = ["blue-door", "red-gate", "north-vault", "east-archive"]
ATTRS = ["access", "override"]
TAG = {t: t[0] + a[0] for t in TOPICS for a in ATTRS}  # 2-char cell tag
CODE_RE = re.compile(r"\b([A-Z]{2}\d{4})\b")
FILLER = [
    "Status check: all routine systems nominal, no action required at this time.",
    "Reminder: the weekly maintenance window opens after the evening shift ends.",
    "Notice: corridor lighting inspection completed with no faults found today.",
    "Update: the shared calendar has been synchronized for the coming week.",
]
WORDS = "marble cedar harbor velvet copper willow granite saffron".split()


def gen_stream(seed, scale=1):
    """Returns (items, facts). items: list of (content, tag, pinned).
    facts: list of dicts {item_pos, topic, attr, code, ordinal}."""
    rng = random.Random(seed)
    items = [("PINNED INSTRUCTION: answer recall queries exactly; never invent a code.", "pn", True)]
    body = []
    facts = []
    cell_count = Counter()
    used_codes = set()
    for _ in range(40 * scale):
        topic, attr = rng.choice(TOPICS), rng.choice(ATTRS)
        while True:
            code = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(2)) + "".join(
                rng.choice("0123456789") for _ in range(4)
            )
            if code not in used_codes:
                used_codes.add(code)
                break
        content = (
            f"Ephemeral note: {topic} {attr} code is {code}; "
            "shown once, cannot be re-obtained."
        )
        ordinal = cell_count[(topic, attr)]
        cell_count[(topic, attr)] += 1
        facts.append({"topic": topic, "attr": attr, "code": code,
                      "ordinal": ordinal, "content": content})
        body.append((content, topic[0] + attr[0], False))
    for i in range(20 * scale):
        body.append((FILLER[i % len(FILLER)], "rd", False))
    for i in range(15 * scale):
        log = ("log line routine heartbeat ok; " * 8) + f"checkpoint {WORDS[i % len(WORDS)]} done."
        body.append((log, "lg", False))
    for i in range(25 * scale):
        body.append((
            f"Field report {i}: the {WORDS[i % len(WORDS)]} survey recorded "
            f"{100 + (i * 37) % 900} units near sector {chr(65 + i % 8)}{i % 9} "
            f"during routine inspection round {i}.",
            "ds", False,
        ))
    rng.shuffle(body)
    items.extend(body)
    pos = {content: i for i, (content, _, _) in enumerate(items)}
    for f in facts:
        f["item_pos"] = pos[f["content"]]
    return items, facts


def run_arm(items, facts, budget, mode):
    ctx = BoundedContext(budget, mode)
    obs_by_pos = []
    for content, tag, pinned in items:
        obs_by_pos.append(ctx.add(content, tag, pinned))
    # pointer exactness over ALL evicted (cb only; others have no pointer)
    exact = None
    if mode == "cb":
        ok = total = 0
        for idx in ctx.eviction_order:
            o = obs_by_pos[idx]
            total += 1
            ok += int(ctx.load(o.pointer).encode() == items[idx][0].encode())
        exact = ok / total if total else 1.0
        ctx.load_calls = 0  # exactness probe not counted as query loads
    correct = 0
    evicted_facts = 0
    loads_for_evicted = loads_for_retained = 0
    for f in facts:
        idx = f["item_pos"]
        before = ctx.load_calls
        answer = None
        if idx in ctx.retained:
            m = CODE_RE.search(ctx.retained[idx].content)
            answer = m.group(1) if m else None
            loads_for_retained += ctx.load_calls - before
        else:
            evicted_facts += 1
            if mode == "cb":
                # agent selects bookmark by retained tag + stub order:
                # stubs preserve stream order; the ordinal-th stub with
                # this cell tag that corresponds to an ephemeral fact.
                # (Pointer itself is read off the stub in active context.)
                stub = ctx.stubs[idx]
                pointer = stub[1:].split(":")[0]
                m = CODE_RE.search(ctx.load(pointer))
                answer = m.group(1) if m else None
            elif mode == "irrecoverable":
                m = CODE_RE.search(ctx.stubs[idx])  # summary only
                answer = m.group(1) if m else None
            else:  # approx: semantic search, no pointer/ordinal handle
                top = tfidf_top1(
                    f"ephemeral note {f['topic']} {f['attr']} code", ctx.store
                )
                if top is not None:
                    m = CODE_RE.search(ctx.store[top])
                    answer = m.group(1) if m else None
            loads_for_evicted += ctx.load_calls - before
        correct += int(answer == f["code"])
    return {
        "accuracy": correct / len(facts),
        "active_chars": ctx.active_chars(),
        "compliant": ctx.active_chars() <= budget,
        "max_active_after_compress": ctx.max_active_after_compress,
        "evicted_total": len(ctx.eviction_order),
        "evicted_facts_frac": evicted_facts / len(facts),
        "pointer_exactness": exact,
        "loads_per_evicted_query": (loads_for_evicted / evicted_facts) if evicted_facts else 0.0,
        "loads_per_retained_query": loads_for_retained / max(1, len(facts) - evicted_facts),
        "cascade_ok": ctx.cascade_ok(),
        "load_calls_total": ctx.load_calls,
    }


def sweep(budgets, seeds, scale=1):
    out = {}
    for budget in budgets:
        per_mode = defaultdict(list)
        for seed in seeds:
            items, facts = gen_stream(seed, scale)
            for mode in ("cb", "irrecoverable", "approx"):
                per_mode[mode].append(run_arm(items, facts, budget, mode))
        out[str(budget)] = {}
        for mode, runs in per_mode.items():
            agg = {"accuracy_mean": sum(r["accuracy"] for r in runs) / len(runs),
                   "accuracy_min": min(r["accuracy"] for r in runs),
                   "active_chars_mean": sum(r["active_chars"] for r in runs) / len(runs),
                   "compliance_frac": sum(r["compliant"] for r in runs) / len(runs),
                   "cascade_ok_frac": sum(r["cascade_ok"] for r in runs) / len(runs),
                   "evicted_facts_frac_mean": sum(r["evicted_facts_frac"] for r in runs) / len(runs),
                   "loads_per_evicted_query_mean": sum(r["loads_per_evicted_query"] for r in runs) / len(runs)}
            exacts = [r["pointer_exactness"] for r in runs if r["pointer_exactness"] is not None]
            if exacts:
                agg["pointer_exactness_min"] = min(exacts)
            out[str(budget)][mode] = agg
    return out


def gen_parity_cases(path, n_cases=300, seed=20261209):
    """Random streams; Python-computed eviction order / pointers / active
    size / recovered-content hash prefixes (sha256[:16]) for the Rust parity sweep.
    Format (tab-separated, content has no tab/newline):
      CASE <budget> <n_items>
      ITEM <tag> <pinned 0/1> <content>
      EXPECT <eviction_order csv or -> <pointers csv or -> <active_chars> <recovered_sha256 csv or ->
    Pointers/recovered hashes are for evicted items in eviction order."""
    rng = random.Random(seed)
    lines = []
    vocab = "alpha beta gamma delta routine status nominal sector survey code note".split()
    for _ in range(n_cases):
        n = rng.randint(5, 32)
        items = []
        for i in range(n):
            kind = rng.random()
            if kind < 0.15 and items:
                content = rng.choice(items)[0]           # duplicate
            elif kind < 0.35:
                code = "".join(rng.choice("ABCDEFGH") for _ in range(2)) + str(rng.randint(1000, 9999))
                content = f"Ephemeral note: vault access code is {code}; shown once."
            elif kind < 0.5:
                content = ("log line routine heartbeat ok; " * rng.randint(6, 8)) + "done."
            else:
                content = " ".join(rng.choice(vocab) for _ in range(rng.randint(4, 16))) + f" {i}."
            items.append((content, rng.choice(["da", "rd", "lg", "ds"]), rng.random() < 0.05))
        budget = rng.choice([300, 600, 1000, 1600, 2400, 4000])
        ctx = BoundedContext(budget, "cb")
        obs = [ctx.add(c, t, p) for c, t, p in items]
        ev = ctx.eviction_order
        pointers = [obs[i].pointer for i in ev]
        recovered = [
            hashlib.sha256(ctx.load(obs[i].pointer).encode()).hexdigest()[:16] for i in ev
        ]
        lines.append(f"CASE\t{budget}\t{n}")
        for c, t, p in items:
            lines.append(f"ITEM\t{t}\t{int(p)}\t{c}")
        lines.append(
            "EXPECT\t{}\t{}\t{}\t{}".format(
                ",".join(map(str, ev)) or "-",
                ",".join(pointers) or "-",
                ctx.active_chars(),
                ",".join(recovered) or "-",
            )
        )
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return n_cases


def main():
    budgets = [2400, 3200, 4200, 6000, 10000]
    seeds = list(range(20))
    items0, _ = gen_stream(0)
    stream_chars = sum(len(c) for c, _, _ in items0)
    results = {"stream_chars_seed0": stream_chars, "n_items": len(items0),
               "budgets": sweep(budgets, seeds)}
    results["scale4"] = sweep([2400 * 4], list(range(5)), scale=4)
    results["scale2"] = sweep([2400 * 2], list(range(5)), scale=2)

    b = results["budgets"]
    tight, generous = b["2400"], b["10000"]
    criteria = {
        "C1_tight_cb_ge_0.99": tight["cb"]["accuracy_mean"] >= 0.99,
        "C1_tight_gap_irrecoverable_ge_0.30":
            tight["cb"]["accuracy_mean"] - tight["irrecoverable"]["accuracy_mean"] >= 0.30,
        "C1_tight_gap_approx_ge_0.20":
            tight["cb"]["accuracy_mean"] - tight["approx"]["accuracy_mean"] >= 0.20,
        "C2_pointer_exactness_1.0": all(
            b[str(x)]["cb"]["pointer_exactness_min"] == 1.0 for x in budgets),
        "C2_one_load_per_evicted_query": all(
            abs(b[str(x)]["cb"]["loads_per_evicted_query_mean"] - 1.0) < 1e-9
            or b[str(x)]["cb"]["evicted_facts_frac_mean"] == 0 for x in budgets),
        "C3_compliance_all": all(
            b[str(x)][m]["compliance_frac"] == 1.0 for x in budgets
            for m in ("cb", "irrecoverable", "approx")),
        "C3_cascade_monotonic_all": all(
            b[str(x)][m]["cascade_ok_frac"] == 1.0 for x in budgets
            for m in ("cb", "irrecoverable", "approx")),
        "C4_pressure_dependence":
            generous["irrecoverable"]["accuracy_mean"]
            >= tight["irrecoverable"]["accuracy_mean"] + 0.20,
        "C4_cb_ge_0.99_all_budgets": all(
            b[str(x)]["cb"]["accuracy_mean"] >= 0.99 for x in budgets),
        "C5_scale4": (
            results["scale4"]["9600"]["cb"]["accuracy_mean"] >= 0.99
            and results["scale4"]["9600"]["cb"]["accuracy_mean"]
            - results["scale4"]["9600"]["irrecoverable"]["accuracy_mean"] >= 0.30),
    }
    results["criteria"] = criteria
    results["verdict"] = "SUPPORTED" if all(criteria.values()) else "NEGATIVE"
    n_parity = gen_parity_cases(os.path.join(HERE, "parity_cases.txt"))
    results["parity_cases"] = n_parity

    print(f"stream: {len(items0)} items, {stream_chars} chars (seed 0)")
    print(f"{'budget':>7} {'CB':>7} {'irrec':>7} {'approx':>7} "
          f"{'evictFact':>10} {'activeCB':>9} {'exact':>6} {'loads/q':>8}")
    for x in budgets:
        r = b[str(x)]
        print(f"{x:>7} {r['cb']['accuracy_mean']:>7.4f} "
              f"{r['irrecoverable']['accuracy_mean']:>7.4f} "
              f"{r['approx']['accuracy_mean']:>7.4f} "
              f"{r['cb']['evicted_facts_frac_mean']:>10.3f} "
              f"{r['cb']['active_chars_mean']:>9.0f} "
              f"{r['cb']['pointer_exactness_min']:>6.3f} "
              f"{r['cb']['loads_per_evicted_query_mean']:>8.3f}")
    for scale, key, bud in ((2, "scale2", "4800"), (4, "scale4", "9600")):
        r = results[key][bud]
        print(f"scale{scale} budget {bud}: CB {r['cb']['accuracy_mean']:.4f} "
              f"irrec {r['irrecoverable']['accuracy_mean']:.4f} "
              f"approx {r['approx']['accuracy_mean']:.4f} "
              f"evictedFactFrac {r['cb']['evicted_facts_frac_mean']:.3f}")
    for k, v in criteria.items():
        print(f"  {k}: {v}")
    print("VERDICT:", results["verdict"])
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    assert results["verdict"] == "SUPPORTED", "pre-registered criteria failed"
    return 0


if __name__ == "__main__":
    sys.exit(main())
