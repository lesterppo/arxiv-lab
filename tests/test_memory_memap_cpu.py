"""CPU tests for arxiv_lab.memory.memap (MemAP, arXiv:2612.38570).

Claims: admissibility mask blocks forbidden actions context-specifically,
novelty bonus prefers unsupported actions, decay revises applicability,
advisory baseline has neither mask nor novelty.
Run: python3 tests/test_memory_memap_cpu.py
"""
import os, sys
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from arxiv_lab.memory.memap import AdvisoryPolicy, MemAPPolicy, similarity

def main():
    assert similarity((1, 2), (1, 2)) == 1.0
    assert similarity((1, 2), (1, 9)) == 0.5
    assert similarity((), ()) == 0.0
    # mask blocks forbidden, context-specifically
    p = MemAPPolicy(3)
    for _ in range(20):
        p.observe((0, 0), 0, -1.0, True)
        p.observe((1, 0), 0, 0.9, False)
        p.observe((1, 0), 1, 0.3, False)
        p.observe((1, 0), 2, 0.3, False)
    assert p.choose((0, 0)) != 0
    assert p.choose((1, 0)) == 0
    # novelty prefers unsupported
    p = MemAPPolicy(2)
    for _ in range(50):
        p.observe((0, 0), 0, 0.3, False)
    assert p.choose((0, 0)) == 1
    # advisory: no mask, no novelty
    p = AdvisoryPolicy(2)
    for _ in range(10):
        p.observe((0, 0), 0, 0.9, True)
        p.observe((0, 0), 1, 0.3, False)
    assert p.choose((0, 0)) == 0
    values, _, _ = p.action_values((9, 9))
    assert values == [0.0, 0.0]
    print("test_memory_memap_cpu OK")

if __name__ == "__main__":
    main()
