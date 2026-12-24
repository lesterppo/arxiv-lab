#!/usr/bin/env python3
"""Python-vs-Rust parity sweep: random observe sequences + queries,
compare chosen action exactly and action values to 1e-9."""
import os, random, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
from arxiv_lab.memory.memap import MemAPPolicy

def main(n_seq=300):
    rng = random.Random(20261224)
    mismatches = 0
    for seq in range(n_seq):
        ops = []
        for _ in range(rng.randint(5, 120)):
            ops.append((rng.randrange(6), rng.randrange(4), rng.randrange(6),
                        round(rng.uniform(-1, 1), 6), rng.random() < 0.25))
        queries = [(rng.randrange(6), rng.randrange(4)) for _ in range(12)]
        pol = MemAPPolicy(6)
        for s, i, a, r, v in ops:
            pol.observe((s, i), a, r, v)
        py = []
        for s, i in queries:
            values, _, _ = pol.action_values((s, i))
            py.append((pol.choose((s, i)), values))
        inp = [f"O {s} {i} {a} {r} {int(v)}" for s, i, a, r, v in ops]
        inp += [f"C {s} {i}" for s, i in queries]
        exe = os.path.join(os.path.dirname(__file__), "target", "release", "memap")
        out = subprocess.run([exe, "parity"], input="\n".join(inp),
                             capture_output=True, text=True, check=True
                             ).stdout.strip().splitlines()
        assert len(out) == len(py)
        for (pa, pv), line in zip(py, out):
            parts = line.split()
            ra, rv = int(parts[0]), [float(x) for x in parts[1:]]
            if ra != pa or any(abs(x - y) > 1e-9 for x, y in zip(pv, rv)):
                mismatches += 1
                print("MISMATCH seq", seq, pa, ra, pv, rv)
    print(f"parity sequences={n_seq} mismatches={mismatches}")
    assert mismatches == 0

if __name__ == "__main__":
    main()
