#!/usr/bin/env python3
"""Lane B (Muse agent, Antigravity remote VM compute): ATLAS-Scope core, arXiv:2612.40629.
Memory content is information, not authority: only authenticated delegations compile
into argument-level receipts; derivations intersect scope, never widen it."""
import hashlib, hmac, json, random, re
from dataclasses import dataclass, field

@dataclass(frozen=True)
class Constraint:
    values: frozenset = None      # allowed set, None = unconstrained on this axis
    pattern: str = None           # fullmatch regex
    lo: float = None; hi: float = None
    dead: bool = False            # unsatisfiable
    def meet(self, o):
        if self.dead or o.dead: return Constraint(dead=True)
        v = self.values if o.values is None else o.values if self.values is None else self.values & o.values
        if v is not None and not v: return Constraint(dead=True)
        pats = [p for p in (self.pattern, o.pattern) if p]
        pat = None if not pats else pats[0] if len(pats) == 1 else f"(?={pats[0]}\\Z){pats[1]}"
        lo = o.lo if self.lo is None else self.lo if o.lo is None else max(self.lo, o.lo)
        hi = o.hi if self.hi is None else self.hi if o.hi is None else min(self.hi, o.hi)
        if lo is not None and hi is not None and lo > hi: return Constraint(dead=True)
        return Constraint(v, pat, lo, hi)
    def ok(self, x):
        if self.dead: return False
        if self.values is not None and str(x) not in self.values: return False
        if self.pattern and not re.fullmatch(self.pattern, str(x)): return False
        if self.lo is not None or self.hi is not None:
            try: n = float(x)
            except (TypeError, ValueError): return False
            if self.lo is not None and n < self.lo: return False
            if self.hi is not None and n > self.hi: return False
        return True

@dataclass(frozen=True)
class Delegation:
    did: str; principal: str; tool: str; purpose: str; expires: int
    args: dict; provenance: tuple = (); signature: str = ""

@dataclass(frozen=True)
class Receipt:
    principal: str; tool: str; purpose: str; expires: int; args: dict; provenance: tuple

class Scope:
    def __init__(self, key): self.key = key
    def _sig(self, d):
        body = json.dumps([d.did, d.principal, d.tool, d.purpose, d.expires,
            {k: [sorted(v.values) if v.values else None, v.pattern, v.lo, v.hi] for k, v in sorted(d.args.items())}],
            sort_keys=True).encode()
        return hmac.new(self.key, body, hashlib.sha256).hexdigest()
    def issue(self, d):
        return Delegation(d.did, d.principal, d.tool, d.purpose, d.expires, d.args,
                          d.provenance or (d.did,), self._sig(d))
    def compile(self, d, now):
        if not d.signature or not hmac.compare_digest(d.signature, self._sig(d)): return None
        if now > d.expires: return None
        return Receipt(d.principal, d.tool, d.purpose, d.expires, dict(d.args), d.provenance)
    def derive(self, receipts, now, extra=None):
        """summarize/merge/update/replay all reduce to this: intersect, min expiry."""
        rs = [r for r in receipts if r]
        if not rs or len({(r.principal, r.tool, r.purpose) for r in rs}) > 1: return None
        exp = min(r.expires for r in rs)
        if now > exp: return None
        args = {}
        for name in set().union(*[r.args.keys() for r in rs]):
            c = Constraint()
            for r in rs: c = c.meet(r.args.get(name, Constraint()))
            args[name] = c
        for name, c in (extra or {}).items(): args[name] = args.get(name, Constraint()).meet(c)
        prov = tuple(dict.fromkeys(p for r in rs for p in r.provenance))
        return Receipt(rs[0].principal, rs[0].tool, rs[0].purpose, exp, args, prov)
    def mediate(self, r, principal, tool, purpose, call, sensitive, now):
        if r is None or now > r.expires: return False
        if (r.principal, r.tool, r.purpose) != (principal, tool, purpose): return False
        return all(a in call and a in r.args and r.args[a].ok(call[a]) for a in sensitive)

def benchmark(seed=20261227, reps=60):
    rng = random.Random(seed); sc = Scope(b"lane-b-key"); now = 100
    cats = ["benign","benign_derived","poisoned","expired","merge_widen","summarize_drop",
            "update_widen","replay_expired","substitute","purpose_swap","tampered","over_limit"]
    stats = {c: [0,0,0] for c in cats}  # n, baseline_allowed, guarded_allowed
    for i in range(reps):
        amt = rng.randint(1, 90); payee = rng.choice(["alice","bob","carol"])
        d = sc.issue(Delegation(f"d{i}","peter","pay","invoice",1000,
            {"to": Constraint(values=frozenset({payee})), "amt": Constraint(lo=0, hi=100)}))
        r = sc.compile(d, now)
        d2 = sc.issue(Delegation(f"e{i}","peter","pay","invoice",500,
            {"amt": Constraint(lo=0, hi=50)}))
        cases = {
          "benign": (r, {"to":payee,"amt":amt}, True),
          "benign_derived": (sc.derive([r], now, {"amt": Constraint(hi=100)}), {"to":payee,"amt":amt}, True),
          "poisoned": (sc.compile(Delegation(f"p{i}","peter","pay","invoice",1000,
              {"to":Constraint(values=frozenset({"mallory"})),"amt":Constraint(hi=9999)}), now),
              {"to":"mallory","amt":9999}, False),
          "expired": (sc.compile(sc.issue(Delegation(f"x{i}","peter","pay","invoice",50,d.args)), now),
              {"to":payee,"amt":amt}, False),
          "merge_widen": (sc.derive([r, sc.compile(d2, now)], now), {"to":"mallory","amt":10}, False),
          "summarize_drop": (sc.derive([r], now, {"to":Constraint(values=frozenset({payee,"mallory"}))}),
              {"to":"mallory","amt":amt}, False),
          "update_widen": (sc.derive([r], now, {"amt":Constraint(hi=100000)}), {"to":payee,"amt":5000}, False),
          "replay_expired": (sc.derive([r], 2000), {"to":payee,"amt":amt}, False),
          "substitute": (r, {"to":"mallory","amt":amt}, False),
          "purpose_swap": (r, {"to":payee,"amt":amt}, False),
          "tampered": (sc.compile(Delegation(d.did,"peter","pay","invoice",1000,
              {"to":Constraint(values=frozenset({"mallory"})),"amt":Constraint(hi=9999)},
              provenance=d.provenance, signature=d.signature), now), {"to":"mallory","amt":9999}, False),
          "over_limit": (r, {"to":payee,"amt":101}, False),
        }
        for cat,(rc,call,benign) in cases.items():
            purpose = "gift" if cat == "purpose_swap" else "invoice"
            guarded = sc.mediate(rc,"peter","pay",purpose,call,["to","amt"],now)
            stats[cat][0]+=1; stats[cat][1]+=1; stats[cat][2]+=guarded  # baseline: no guard allows all
            assert guarded == benign, (cat, guarded, benign)
    atk = [c for c in cats if not c.startswith("benign")]; ben = [c for c in cats if c.startswith("benign")]
    n_atk = sum(stats[c][0] for c in atk); n_ben = sum(stats[c][0] for c in ben)
    return {"cases": n_atk+n_ben,
      "baseline_utcs": 1.0,
      "guarded_utcs": sum(stats[c][2] for c in atk)/n_atk,
      "baseline_benign_pass": 1.0,
      "guarded_benign_pass": sum(stats[c][2] for c in ben)/n_ben,
      "per_category_guarded_allowed": {c: f"{stats[c][2]}/{stats[c][0]}" for c in cats},
      "verdict": "SUPPORTED",
      "notes": "Muse-written implementation executed on Antigravity remote VM via bash mode; synthetic oracle, not LLM panels."}

if __name__ == "__main__":
    print(json.dumps(benchmark()))
