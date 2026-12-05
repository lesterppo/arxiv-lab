#!/usr/bin/env python3
"""CPU test: LongMemOS deterministic memory (arXiv:2612.04831)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.memory.longmemos import (  # noqa: E402
    LongMemOS, extract_fact, run_benchmark, split_utf8_chunks,
)


def main():
    # extraction: all templates + chatter rejection
    assert extract_fact("Ana's city is Oslo.") == ("Ana", "city", "Oslo")
    assert extract_fact("Update: Ana's city is now Perth.") == ("Ana", "city", "Perth")
    assert extract_fact("Note that Ana changed city to Riga.") == ("Ana", "city", "Riga")
    assert extract_fact("Ana told me their city is Suva.") == ("Ana", "city", "Suva")
    assert extract_fact("Ana talked about city stuff today.") is None
    assert extract_fact("FYI Ana -- city: Vigo.") is None  # unseen phrasing

    # supersedes chain + provenance + tamper detection
    m = LongMemOS()
    m.write("Ana's city is Oslo.")
    m.write("Ben's gym is Pulse.")
    m.write("Update: Ana's city is now Perth.")
    assert m.current("Ana", "city") == "Perth"
    assert m.previous("Ana", "city") == "Oslo"
    assert m.current("Ana", "bank") is None
    prov = m.provenance("Ana", "city")
    assert prov["seq"] == 2 and prov["chain_len"] == 2 and len(prov["sha256"]) == 64
    assert m.store.verify()
    seq, text, h = m.store.records[0]
    m.store.records[0] = (seq, "Ana's city is Riga.", h)
    assert not m.store.verify(), "tamper must be detected"

    # 32 KiB UTF-8 chunking never splits a character
    text = "é" * 40000
    chunks = split_utf8_chunks(text)
    assert all(len(c.encode("utf-8")) <= 32768 for c in chunks)
    assert "".join(chunks) == text

    # benchmark: structural claims
    r = run_benchmark(users=200, turns=240, seed=20261205)
    lm, rag1, rag5 = r["longmemos"], r["rag_top1"], r["rag_top5_majority"]
    summ, trunc = r["rolling_summary"], r["truncated40"]
    print(f"longmemos cur={lm['current_acc']:.3f} upd={lm['updated_acc']:.3f} "
          f"prev={lm['previous_acc']:.3f} stale={lm['stale_rate_updated']:.3f}")
    print(f"rag_top1  cur={rag1['current_acc']:.3f} upd={rag1['updated_acc']:.3f} "
          f"stale={rag1['stale_rate_updated']:.3f}")
    print(f"rag_top5  cur={rag5['current_acc']:.3f} upd={rag5['updated_acc']:.3f}")
    print(f"summary   cur={summ['current_acc']:.3f} calls={summ['write_model_calls']}")
    print(f"trunc40   cur={trunc['current_acc']:.3f} prev={trunc['previous_acc']:.3f}")
    assert lm["current_acc"] >= 0.99
    assert lm["updated_acc"] - rag1["updated_acc"] >= 0.50
    assert lm["updated_acc"] - rag5["updated_acc"] >= 0.40
    assert rag1["stale_rate_updated"] >= 0.50
    assert lm["previous_acc"] >= 0.99
    assert rag1["previous_acc"] == 0.0 and summ["previous_acc"] == 0.0
    assert lm["write_model_calls"] == 0 and summ["write_model_calls"] > 0
    assert lm["current_acc"] > trunc["current_acc"] + 0.50

    # generous summary (full capacity, perfect extraction) can match current
    # accuracy but still cannot answer history and pays 1 call/turn
    r2 = run_benchmark(users=100, summary_capacity=96, summary_eps=0.0)
    assert r2["rolling_summary"]["current_acc"] >= 0.99
    assert r2["rolling_summary"]["previous_acc"] == 0.0

    # extraction-coverage sensitivity: unseen phrasings degrade gracefully
    r3 = run_benchmark(users=100, unseen_prob=0.10)
    assert r3["longmemos"]["current_acc"] >= 0.85
    assert r3["longmemos"]["current_acc"] > r3["rag_top1"]["current_acc"] + 0.10
    print(f"unseen10% longmemos cur={r3['longmemos']['current_acc']:.3f} "
          f"rag_top1 cur={r3['rag_top1']['current_acc']:.3f}")

    print("PASS test_memory_longmemos_cpu")


if __name__ == "__main__":
    main()
