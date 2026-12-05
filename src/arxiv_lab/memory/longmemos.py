"""LongMemOS: zero-LLM-write deterministic long-term memory.

Implements the core mechanism of arXiv:2612.04831 ("LongMemOS: Zero-LLM-Write
Deterministic Long-Term Memory for Enterprise AI Agents"):

* Write path with ZERO LLM calls and ZERO learned embeddings: incoming turns
  are persisted in an append-only store split at 32 KiB UTF-8 boundaries,
  with monotonic sequence numbers and SHA-256 verification.
* Conflict tracking decoupled from writes via explicit SUPERSEDES chains:
  a newer fact about the same (entity, attribute) supersedes the older one,
  which stays in the chain (provenance + history queries), instead of being
  overwritten or left to compete in similarity retrieval.
* Multi-path retrieval (exact-key path, lexical path, entity-graph path)
  over the deterministic index; no model in the loop.

Paper numbers (one frozen Rust binary, 10,957 evaluations): 95.40%
LongMemEval-S, 92.40% LongMemEval-M, 92.86% LoCoMo Cat 1-4, 167 ms cold
start, USD 0 write-time model fee. Those benchmark numbers need the full
suites and are NOT reproduced here. What this module tests is the structural
claim underneath them, on a seeded synthetic multi-session world with known
ground truth: deterministic supersedes tracking answers CURRENT-fact queries
without stale-fact errors, answers PREVIOUS-value (history) queries that
overwrite/summary memories cannot, abstains on never-stated facts, detects
tampering via the hash chain, and does it with zero write-time model calls —
where similarity-RAG (top-1/top-k lexical) systematically returns superseded
values and a lossy rolling-summary memory (simulated LLM-write baseline)
drops updates.

Deliberate divergences: fact extraction here is regex over the synthetic
world's templates (the paper's extractor is not specified in the abstract);
the LLM-write baseline is a parameterized simulation (extraction-drop rate +
capacity eviction), swept in the test, not a real LLM; encryption at rest is
out of scope (hash-chain integrity is implemented, confidentiality is not).

Stdlib only. Deterministic: SplitMix64 RNG, so the Rust port reproduces the
benchmark bit-for-bit.
"""

import hashlib
import re

_MASK64 = (1 << 64) - 1


class SplitMix64:
    def __init__(self, seed):
        self.state = seed & _MASK64

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return z ^ (z >> 31)

    def randbelow(self, n):
        return self.next_u64() % n

    def random(self):
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))


# ------------------------------------------------------------------- store
def split_utf8_chunks(text, max_bytes=32 * 1024):
    """Split text into chunks of at most max_bytes UTF-8 bytes, never
    splitting a multi-byte character (paper: 32 KiB UTF-8 boundaries)."""
    chunks = []
    cur = ""
    cur_bytes = 0
    for ch in text:
        b = len(ch.encode("utf-8"))
        if cur_bytes + b > max_bytes and cur:
            chunks.append(cur)
            cur, cur_bytes = "", 0
        cur += ch
        cur_bytes += b
    if cur or not chunks:
        chunks.append(cur)
    return chunks


class AppendOnlyStore:
    """Append-only turn store: monotonic seq, SHA-256 hash chain."""

    def __init__(self):
        self.records = []          # list of (seq, text, sha256_hex)
        self._prev_hash = "0" * 64

    def append(self, text):
        seq = len(self.records)
        h = hashlib.sha256(
            (self._prev_hash + "|" + str(seq) + "|" + text).encode("utf-8")
        ).hexdigest()
        self.records.append((seq, text, h))
        self._prev_hash = h
        return seq

    def verify(self):
        prev = "0" * 64
        for seq, text, h in self.records:
            expect = hashlib.sha256(
                (prev + "|" + str(seq) + "|" + text).encode("utf-8")
            ).hexdigest()
            if expect != h:
                return False
            prev = h
        return True

    def storage_bytes(self):
        return sum(len(t.encode("utf-8")) + 72 for _, t, _ in self.records)


# ------------------------------------------------------- deterministic extract
_PATTERNS = [
    re.compile(r"^(\w+)'s (\w+) is (?:now )?([\w-]+)\.$"),
    re.compile(r"^Update: (\w+)'s (\w+) is now ([\w-]+)\.$"),
    re.compile(r"^Note that (\w+) changed (\w+) to ([\w-]+)\.$"),
    re.compile(r"^(\w+) told me their (\w+) is ([\w-]+)\.$"),
]


def extract_fact(text):
    """Zero-LLM deterministic extraction. Returns (entity, attr, value)|None."""
    for pat in _PATTERNS:
        m = pat.match(text)
        if m:
            return m.group(1), m.group(2), m.group(3)
    return None


class LongMemOS:
    """Append-only store + supersedes chains + multi-path retrieval."""

    write_model_calls_per_turn = 0

    def __init__(self):
        self.store = AppendOnlyStore()
        self.chains = {}           # (entity, attr) -> [(seq, value), ...]
        self.entity_keys = {}      # entity -> set of attrs (graph index)

    def write(self, text):
        seq = self.store.append(text)
        fact = extract_fact(text)
        if fact is not None:
            entity, attr, value = fact
            self.chains.setdefault((entity, attr), []).append((seq, value))
            self.entity_keys.setdefault(entity, set()).add(attr)
        return seq

    def current(self, entity, attr):
        chain = self.chains.get((entity, attr))
        return chain[-1][1] if chain else None

    def previous(self, entity, attr):
        """Previous DISTINCT value before the current one, or None."""
        chain = self.chains.get((entity, attr), [])
        if not chain:
            return None
        cur = chain[-1][1]
        for _, value in reversed(chain[:-1]):
            if value != cur:
                return value
        return None

    def provenance(self, entity, attr):
        chain = self.chains.get((entity, attr))
        if not chain:
            return None
        seq, value = chain[-1]
        return {"seq": seq, "value": value,
                "sha256": self.store.records[seq][2],
                "chain_len": len(chain)}

    def retrieve_lexical(self, query, k=5):
        """Lexical path: token-overlap over stored turns (deterministic)."""
        q = set(query.lower().split())
        scored = []
        for seq, text, _ in self.store.records:
            overlap = len(q & set(text.lower().replace(".", " ").split()))
            if overlap:
                scored.append((-overlap, seq, text))
        scored.sort()
        return [(seq, text) for _, seq, text in scored[:k]]

    def graph_neighbors(self, entity):
        """Graph path: attributes known for an entity + their current values."""
        return {attr: self.current(entity, attr)
                for attr in sorted(self.entity_keys.get(entity, ()))}


# ---------------------------------------------------------------- baselines
class LexicalRAG:
    """Similarity retrieval over raw turns, no supersedes tracking.
    top1: answer from the single most similar turn (ties -> earliest).
    topk_majority: majority value among top-k similar fact turns."""

    write_model_calls_per_turn = 0

    def __init__(self, mode="top1", k=5):
        self.turns = []
        self.mode = mode
        self.k = k
        self._cache = {}

    def write(self, text):
        self.turns.append(text)

    def _ranked_facts(self, entity, attr):
        if (entity, attr) in self._cache:
            return self._cache[(entity, attr)]
        q = {entity.lower(), attr.lower()}
        scored = []
        for seq, text in enumerate(self.turns):
            overlap = len(q & set(text.lower().replace(".", " ").split()))
            if overlap:
                scored.append((-overlap, seq, text))
        scored.sort()
        facts = []
        for _, seq, text in scored:
            fact = extract_fact(text)
            if fact and fact[0] == entity and fact[1] == attr:
                facts.append(fact[2])
        self._cache[(entity, attr)] = facts
        return facts

    def current(self, entity, attr):
        facts = self._ranked_facts(entity, attr)
        if not facts:
            return None
        if self.mode == "top1":
            return facts[0]
        top = facts[: self.k]
        best, best_n = None, -1
        for v in top:
            n = top.count(v)
            if n > best_n:
                best, best_n = v, n
        return best

    def previous(self, entity, attr):
        return None      # no chain: history queries unanswerable


class RollingSummary:
    """Simulated LLM-write memory: per-turn model extraction (1 call/turn)
    into a capacity-limited fact summary. Extraction drops a fact/update
    with prob eps; overflow evicts the oldest-inserted key. Overwrites
    destroy history. Parameterized simulation, swept in the test."""

    write_model_calls_per_turn = 1

    def __init__(self, capacity=24, eps=0.10, rng=None):
        self.capacity = capacity
        self.eps = eps
        self.rng = rng or SplitMix64(1)
        self.facts = {}            # (entity, attr) -> value, insertion ordered
        self.model_calls = 0

    def write(self, text):
        self.model_calls += 1
        fact = extract_fact(text)
        if fact is None:
            return
        if self.rng.random() < self.eps:
            return                 # extraction missed the update
        key = (fact[0], fact[1])
        if key not in self.facts and len(self.facts) >= self.capacity:
            oldest = next(iter(self.facts))
            del self.facts[oldest]
        self.facts[key] = fact[2]

    def current(self, entity, attr):
        return self.facts.get((entity, attr))

    def previous(self, entity, attr):
        return None


class TruncatedContext:
    """Only the last N turns are visible (context-window memory)."""

    write_model_calls_per_turn = 0

    def __init__(self, window=40):
        self.window = window
        self.turns = []

    def write(self, text):
        self.turns.append(text)

    def _visible(self):
        if getattr(self, "_cached", None) is None:
            mem = LongMemOS()
            for text in self.turns[-self.window:]:
                mem.write(text)
            self._cached = mem
        return self._cached

    def current(self, entity, attr):
        return self._visible().current(entity, attr)

    def previous(self, entity, attr):
        return self._visible().previous(entity, attr)


# ------------------------------------------------------------------- world
ENTITIES = ["Ana", "Ben", "Cora", "Dan", "Eli", "Fay",
            "Gil", "Hana", "Ivan", "June", "Kurt", "Lena"]
ATTRS = {
    "city": ["Oslo", "Perth", "Quito", "Riga", "Suva", "Turin", "Umea", "Vigo"],
    "employer": ["Acme", "Bolt", "Cinder", "Drift", "Ember", "Fable", "Grove", "Harbor"],
    "dentist": ["Lee", "Park", "Ng", "Shaw", "Reyes", "Khan", "Frost", "Bose"],
    "gym": ["Pulse", "Forge", "Atlas", "Vertex", "Summit", "Core", "Flex", "Iron"],
    "bank": ["North", "Union", "Metro", "Harbor", "Summit", "Pioneer", "Civic", "Atlas"],
    "school": ["Elm", "Oak", "Pine", "Cedar", "Maple", "Birch", "Ash", "Willow"],
    "pharmacy": ["Care", "Medi", "Vita", "Nova", "Pure", "Heal", "Plus", "Well"],
    "landlord": ["Smith", "Jones", "Brown", "Taylor", "Wilson", "Davis", "Evans", "Thomas"],
}
ATTR_NAMES = sorted(ATTRS.keys())
TEMPLATES = [
    "{e}'s {a} is {v}.",
    "Update: {e}'s {a} is now {v}.",
    "Note that {e} changed {a} to {v}.",
    "{e} told me their {a} is {v}.",
]
CHATTER = [
    "{e} talked about {a} stuff today.",
    "We discussed {a} options with {e}.",
    "{e} mentioned the {a} topic again.",
]


def gen_history(rng, turns=240, fact_prob=0.55, update_prob=0.45,
                unseen_prob=0.0):
    """One multi-session history. Returns (texts, truth) where truth maps
    (entity, attr) -> list of distinct values in order of first setting."""
    texts = []
    current = {}
    history = {}
    for _ in range(turns):
        entity = ENTITIES[rng.randbelow(len(ENTITIES))]
        attr = ATTR_NAMES[rng.randbelow(len(ATTR_NAMES))]
        key = (entity, attr)
        if rng.random() < fact_prob:
            values = ATTRS[attr]
            if key in current and rng.random() >= update_prob:
                value = current[key]                       # repeat current
            else:
                value = values[rng.randbelow(len(values))]
                if key in current and value == current[key]:
                    value = values[(values.index(value) + 1) % len(values)]
            if rng.random() < unseen_prob:
                # phrasing the deterministic extractor does not know
                texts.append(f"FYI {entity} -- {attr}: {value}.")
            else:
                template = TEMPLATES[rng.randbelow(len(TEMPLATES))]
                texts.append(template.format(e=entity, a=attr, v=value))
            if key not in history:
                history[key] = [value]
            elif history[key][-1] != value:
                history[key].append(value)
            current[key] = value
        else:
            template = CHATTER[rng.randbelow(len(CHATTER))]
            texts.append(template.format(e=entity, a=attr))
    return texts, history


def run_benchmark(users=300, turns=240, seed=20261205, summary_eps=0.10,
                  summary_capacity=24, unseen_prob=0.0):
    """Returns dict system -> metrics. Deterministic given seed."""
    systems = ["longmemos", "rag_top1", "rag_top5_majority",
               "rolling_summary", "truncated40"]
    agg = {s: {"cur_ok": 0, "cur_n": 0, "upd_ok": 0, "upd_n": 0,
               "prev_ok": 0, "prev_n": 0, "abstain_ok": 0, "abstain_n": 0,
               "stale": 0}
           for s in systems}
    total_turns = 0
    for u in range(users):
        rng = SplitMix64(seed + u)
        texts, history = gen_history(rng, turns=turns, unseen_prob=unseen_prob)
        total_turns += len(texts)
        mems = {
            "longmemos": LongMemOS(),
            "rag_top1": LexicalRAG("top1"),
            "rag_top5_majority": LexicalRAG("topk", k=5),
            "rolling_summary": RollingSummary(
                capacity=summary_capacity, eps=summary_eps,
                rng=SplitMix64(seed * 7 + u)),
            "truncated40": TruncatedContext(window=40),
        }
        for text in texts:
            for mem in mems.values():
                mem.write(text)
        for entity in ENTITIES:
            for attr in ATTR_NAMES:
                key = (entity, attr)
                if key in history:
                    truth_cur = history[key][-1]
                    updated = len(history[key]) >= 2
                    truth_prev = history[key][-2] if updated else None
                    for name, mem in mems.items():
                        a = agg[name]
                        got = mem.current(entity, attr)
                        a["cur_n"] += 1
                        a["cur_ok"] += int(got == truth_cur)
                        if updated:
                            a["upd_n"] += 1
                            a["upd_ok"] += int(got == truth_cur)
                            a["stale"] += int(got != truth_cur and got in history[key][:-1])
                            a["prev_n"] += 1
                            a["prev_ok"] += int(
                                mem.previous(entity, attr) == truth_prev)
                else:
                    for name, mem in mems.items():
                        a = agg[name]
                        a["abstain_n"] += 1
                        a["abstain_ok"] += int(mem.current(entity, attr) is None)
    out = {}
    for name, a in agg.items():
        out[name] = {
            "current_acc": a["cur_ok"] / max(a["cur_n"], 1),
            "updated_acc": a["upd_ok"] / max(a["upd_n"], 1),
            "stale_rate_updated": a["stale"] / max(a["upd_n"], 1),
            "previous_acc": a["prev_ok"] / max(a["prev_n"], 1),
            "abstain_acc": a["abstain_ok"] / max(a["abstain_n"], 1),
            "n_current": a["cur_n"], "n_updated": a["upd_n"],
            "write_model_calls": total_turns * (
                1 if name == "rolling_summary" else 0),
        }
    out["_meta"] = {"users": users, "turns_per_user": turns,
                    "total_turns": total_turns, "seed": seed,
                    "summary_eps": summary_eps,
                    "summary_capacity": summary_capacity, "unseen_prob": unseen_prob}
    return out
