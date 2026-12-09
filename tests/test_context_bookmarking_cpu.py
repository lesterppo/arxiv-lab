"""CPU test for arXiv:2612.12493 -- Recoverable Context Compression
(Context Bookmarking) for long-horizon LLM agents.

Claims under test:
 1. Cascade eviction removes content in increasing semantic-cost order
    (duplicate < summarizable < unique < ephemeral-code < pinned;
    pinned never evicted) and the active context stays within budget.
 2. Every evicted observation is recoverable exactly (byte equality)
    via its deterministic pointer in a single load call.
 3. At the same budget/cascade, irrecoverable compression cannot
    answer queries for evicted ephemeral facts, and approximate
    TF-IDF retrieval can return a near-duplicate with the wrong code,
    while CB answers all of them.
Deterministic, stdlib only.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.context.context_bookmarking import (
    BoundedContext, pointer_for, semantic_cost, tfidf_top1,
)


def test_cost_tiers():
    dup = semantic_cost("anything at all here", is_duplicate=True)
    summ = semantic_cost("log line routine heartbeat ok; " * 8 + "done.")
    uniq = semantic_cost("Field report: the marble survey recorded units.")
    eph = semantic_cost("Ephemeral note: vault access code is KX4821; once.")
    pin = semantic_cost("instruction", pinned=True)
    assert dup < summ < uniq < eph < pin, (dup, summ, uniq, eph, pin)


def test_pointer_deterministic_and_load_exact():
    ctx = BoundedContext(budget=200, mode="cb")
    obs = [ctx.add(f"Ephemeral note: blue-door access code is AB{1000+i}; shown once.", "ba")
           for i in range(10)]
    assert ctx.active_chars() <= 200
    assert ctx.cascade_ok()
    for o in obs:
        assert o.pointer == pointer_for(o.index, o.content)
        if o.index in ctx.stubs:
            before = ctx.load_calls
            assert ctx.load(o.pointer).encode() == o.content.encode()
            assert ctx.load_calls == before + 1  # single load
    try:
        ctx.load("cb999-000000")
        raise AssertionError("unknown pointer must raise")
    except KeyError:
        pass


def test_pinned_never_evicted_and_compliance():
    ctx = BoundedContext(budget=700, mode="cb")
    pin = ctx.add("PINNED INSTRUCTION: never invent a code.", "pn", pinned=True)
    for i in range(30):
        ctx.add(f"Field report {i}: routine survey units near sector B{i % 9}.", "ds")
        assert ctx.active_chars() <= 700
    assert pin.index in ctx.retained
    assert ctx.cascade_ok()


def test_baselines_lose_ephemeral_facts():
    # Same stream/budget/cascade for all arms; equal-length stubs.
    facts = []
    stream = [("PINNED INSTRUCTION: answer exactly.", "pn", True)]
    for i in range(20):
        code = f"AB{2000 + i}"
        facts.append(code)
        stream.append((f"Ephemeral note: blue-door access code is {code}; "
                       "shown once, cannot be re-obtained.", "ba", False))
    for i in range(10):
        stream.append(("Status check: all routine systems nominal today.", "rd", False))
    results = {}
    for mode in ("cb", "irrecoverable", "approx"):
        ctx = BoundedContext(budget=600, mode=mode)
        obs = [ctx.add(c, t, p) for c, t, p in stream]
        assert ctx.active_chars() <= 600 and ctx.cascade_ok()
        correct = 0
        for j, code in enumerate(facts):
            idx = j + 1
            if idx in ctx.retained:
                correct += int(code in ctx.retained[idx].content)
            elif mode == "cb":
                pointer = ctx.stubs[idx][1:].split(":")[0]
                correct += int(code in ctx.load(pointer))
            elif mode == "irrecoverable":
                correct += int(code in ctx.stubs[idx])
            else:
                top = tfidf_top1("ephemeral note blue-door access code", ctx.store)
                correct += int(top is not None and code in ctx.store[top])
        results[mode] = correct / len(facts)
    assert results["cb"] == 1.0, results
    assert results["irrecoverable"] < 0.6, results
    assert results["approx"] < 1.0, results


def test_property_sweep():
    rng = random.Random(261212493)
    vocab = "alpha beta gamma routine status nominal sector survey".split()
    for trial in range(200):
        budget = rng.choice([300, 600, 1000, 2000])
        ctx = BoundedContext(budget=budget, mode="cb")
        contents = []
        for i in range(rng.randint(5, 50)):
            if contents and rng.random() < 0.2:
                content = rng.choice(contents)
            elif rng.random() < 0.3:
                content = f"Ephemeral note: vault code is ZX{rng.randint(1000,9999)}; once."
            else:
                content = " ".join(rng.choice(vocab)
                                   for _ in range(rng.randint(4, 14))) + f" {i}."
            contents.append(content)
            ctx.add(content, "zz", pinned=(i == 0))
        # compliance unless only pinned+stubs remain over budget
        evictable_left = any(not o.pinned for o in ctx.retained.values())
        assert ctx.active_chars() <= budget or not evictable_left
        assert ctx.cascade_ok()
        for idx in ctx.eviction_order:
            pointer = ctx.stubs[idx][1:].split(":")[0]
            assert ctx.load(pointer) == contents[idx]


if __name__ == "__main__":
    test_cost_tiers()
    test_pointer_deterministic_and_load_exact()
    test_pinned_never_evicted_and_compliance()
    test_baselines_lose_ephemeral_facts()
    test_property_sweep()
    print("test_context_bookmarking_cpu: ALL PASS")
