#!/usr/bin/env python3
"""Python side of Python-vs-Rust parity: identical LCG scenario stream
to rust/src/lib.rs `run_sweep`. Prints aggregate error counts."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from arxiv_lab.memory.revocation import (WriterOnlyStore, SupportSetStore,
                                          FusedSupportStore, revocation_errors)
MASK = (1 << 64) - 1
class Lcg:
    def __init__(self, seed): self.x = seed & MASK
    def below(self, n):
        self.x = (6364136223846793005 * self.x + 1442695040888963407) & MASK
        return (self.x >> 33) % n

def run_sweep(n_scenarios, seed0=1):
    agg = {k: [0, 0, 0, 0] for k in ("writer_only", "support_set", "fused_record")}
    trials = 0
    for i in range(n_scenarios):
        rng = Lcg(seed0 + i)
        n_src = 2 + rng.below(5)
        n_claims = 10 + rng.below(51)
        support = {}
        for c in range(n_claims):
            mask = 1 + rng.below((1 << n_src) - 1)
            support[c] = {s for s in range(n_src) if mask >> s & 1}
        records, idx = [], 0
        order = list(range(n_claims))
        for j in range(n_claims - 1, 0, -1):          # Fisher-Yates
            k = rng.below(j + 1); order[j], order[k] = order[k], order[j]
        while idx < n_claims:
            size = 1 + rng.below(6)
            chunk = order[idx:idx + size]; idx += size
            writers = sorted(set().union(*(support[c] for c in chunk)))
            records.append((writers[rng.below(len(writers))], chunk))
        for revoked in range(n_src):
            if not any(revoked in s for s in support.values()):
                continue
            trials += 1
            for name, cls in (("writer_only", WriterOnlyStore),
                              ("support_set", SupportSetStore),
                              ("fused_record", FusedSupportStore)):
                store = cls()
                for claim, srcs in support.items(): store.add_claim(claim, srcs)
                for rid, (w, cs) in enumerate(records): store.add_record(rid, w, cs)
                store.revoke(revoked)
                ret, red, n_ro, n_ss = revocation_errors(
                    store.visible_claims(), support, revoked)
                a = agg[name]; a[0] += ret; a[1] += red; a[2] += n_ro; a[3] += n_ss
    return {"trials": trials, "stores": agg}

if __name__ == "__main__":
    print(json.dumps(run_sweep(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)))
