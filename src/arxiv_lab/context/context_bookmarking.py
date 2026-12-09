"""Context Bookmarking (arXiv:2612.12493) -- recoverable context
compression for long-horizon LLM agents.

Claim implemented: training-free recoverable compression via a
progressive cascade that removes content in order of increasing
semantic cost, while every removed observation stays accessible through
a deterministic pointer resolved by a single load call returning the
exact original -- unlike irrecoverable compression (original lost) or
approximate memory retrieval (top-1 may be a near-duplicate).

Semantic cost tiers (increasing): exact duplicate (0.1) <
summarizable long-repetitive (1 + unique-token ratio) < unique
ordinary (5 + ratio) < unique carrying an exact code/value
(10 + ratio, "ephemeral") < pinned (1000, never evicted).
Pointer: ``cb<index:03d>-<sha256(content)[:6]>``; the bookmark stub
``[<pointer>:<tag>]`` stays in the bounded active context and counts
toward the budget. Baselines share cascade/budget/stream and use
equal-length stubs so only recoverability differs.
Stdlib only, deterministic.
"""
import hashlib
import math
from collections import Counter

_TOKEN_STRIP = ".,;:!?()[]{}<>\"'"


def tokens(text):
    return [t.strip(_TOKEN_STRIP).lower()
            for t in text.split() if t.strip(_TOKEN_STRIP)]


def semantic_cost(content, pinned=False, is_duplicate=False):
    """Increasing semantic cost of removing an observation."""
    if pinned:
        return 1000.0
    if is_duplicate:
        return 0.1
    toks = tokens(content)
    if not toks:
        return 0.5
    unique_ratio = len(set(toks)) / len(toks)
    has_code = any(
        len(t) >= 6 and any(c.isdigit() for c in t)
        and any(c.isalpha() for c in t)
        for t in toks
    )
    if len(content) >= 180 and unique_ratio <= 0.35:
        return 1.0 + unique_ratio
    if has_code:
        return 10.0 + unique_ratio
    return 5.0 + unique_ratio


def pointer_for(index, content):
    """Deterministic pointer: stream index + content hash prefix."""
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

    mode: 'cb' (bookmark stub + external store, single-load exact
    recovery), 'irrecoverable' (equal-length truncated summary,
    original discarded), 'approx' (store kept, no pointer retained;
    answer by TF-IDF top-1). Active chars = retained content + stubs.
    """

    def __init__(self, budget, mode="cb"):
        if mode not in ("cb", "irrecoverable", "approx"):
            raise ValueError(f"unknown mode {mode!r}")
        self.budget = budget
        self.mode = mode
        self.retained = {}
        self.stubs = {}
        self.store = {}
        self.seen = set()
        self.next_index = 0
        self.eviction_order = []
        self.eviction_costs = []
        self.batches = []
        self.load_calls = 0

    def active_chars(self):
        return (sum(len(o.content) for o in self.retained.values())
                + sum(len(s) for s in self.stubs.values()))

    def _stub_for(self, obs):
        cb_stub = f"[{obs.pointer}:{obs.tag}]"
        if self.mode == "cb":
            return cb_stub
        if self.mode == "approx":
            marker = f"[mem{obs.index:03d}:{obs.tag}"
            return marker + "." * (len(cb_stub) - len(marker) - 1) + "]"
        summary = " ".join(obs.content.split()[:6]) + " ..."
        return summary[:len(cb_stub)].ljust(len(cb_stub), ".")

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
            self.eviction_order.append(victim.index)
            self.eviction_costs.append(victim.cost)
            batch_costs.append(victim.cost)
        if batch_costs:
            self.batches.append(batch_costs)

    def load(self, pointer):
        """Single deterministic load: exact original bytes.
        Raises KeyError for an unknown pointer."""
        self.load_calls += 1
        return self.store[pointer]

    def cascade_ok(self):
        """Every compression batch evicted in nondecreasing cost order."""
        return all(all(a <= b for a, b in zip(batch, batch[1:]))
                   for batch in self.batches)


def tfidf_top1(query, docs):
    """Index of the TF-IDF-cosine top-1 doc (ties -> lowest index)."""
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
    qvec = {t: c * idf.get(t, math.log(n + 1) + 1.0)
            for t, c in Counter(tokens(query)).items()}
    qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
    best_idx, best_score = None, -1.0
    for idx in sorted(docs):
        dvec = {t: c * idf[t] for t, c in doc_toks[idx].items()}
        dnorm = math.sqrt(sum(v * v for v in dvec.values())) or 1.0
        score = sum(qvec[t] * dvec.get(t, 0.0)
                    for t in qvec) / (qnorm * dnorm)
        if score > best_score:
            best_idx, best_score = idx, score
    return best_idx


__all__ = [
    "tokens", "semantic_cost", "pointer_for", "Observation",
    "BoundedContext", "tfidf_top1",
]
