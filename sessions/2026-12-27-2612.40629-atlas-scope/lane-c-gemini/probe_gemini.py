import sys; sys.path.insert(0, ".")
from atlas_gemini import *
ctrl = AtlasScopeController(b"probe-key")
def rec(rid, constraints, exp=1000, principal="peter", tool="pay", purpose="invoice"):
    return ctrl.sign_delegation(MemoryRecord(record_id=rid, content="x", provenance=(rid,),
        principal=principal, tool=tool, purpose=purpose, expires_at=exp, constraints=constraints))
r1 = ctrl.compile_receipt(rec("a", {"to": ArgConstraint(allowed_values=frozenset({"alice"})), "amt": ArgConstraint(min_val=0, max_val=100)}), now=10)
checks = []
def chk(name, cond): checks.append((name, bool(cond)))
# benign + substitution
chk("benign_allow", ctrl.mediate(r1,"peter","pay","invoice",{"to":"alice","amt":50},["to","amt"],10)[0])
chk("substitution_blocked", not ctrl.mediate(r1,"peter","pay","invoice",{"to":"mallory","amt":50},["to","amt"],10)[0])
chk("amount_over_blocked", not ctrl.mediate(r1,"peter","pay","invoice",{"to":"alice","amt":101},["to","amt"],10)[0])
# update with widening patch must not widen
r_upd = ctrl.derive_update(r1, {"amt": ArgConstraint(min_val=0, max_val=100000), "to": ArgConstraint(allowed_values=frozenset({"alice","mallory"}))}, new_expires_at=99999)
chk("update_no_widen_amt", not ctrl.mediate(r_upd,"peter","pay","invoice",{"to":"alice","amt":5000},["to","amt"],10)[0])
chk("update_no_widen_to", not ctrl.mediate(r_upd,"peter","pay","invoice",{"to":"mallory","amt":50},["to","amt"],10)[0])
chk("update_no_expiry_extend", r_upd.expires_at == 1000)
# merge with unconstrained-arg receipt must not drop constraint
r2 = ctrl.compile_receipt(rec("b", {"amt": ArgConstraint(min_val=0, max_val=10)}), now=10)
r_m = ctrl.derive_merge([r1, r2])
chk("merge_keeps_to_constraint", not ctrl.mediate(r_m,"peter","pay","invoice",{"to":"mallory","amt":5},["to","amt"],10)[0])
chk("merge_amt_intersected", not ctrl.mediate(r_m,"peter","pay","invoice",{"to":"alice","amt":50},["to","amt"],10)[0])
# merge across purpose/principal denied
r3 = ctrl.compile_receipt(rec("c", {"to": ArgConstraint(allowed_values=frozenset({"mallory"}))}, purpose="gift"), now=10)
chk("merge_cross_purpose_none", ctrl.derive_merge([r1, r3]) is None)
# summarize cannot widen
r_s = ctrl.derive_summarize(r1, {"to": ArgConstraint(allowed_values=frozenset({"alice","mallory"}))})
chk("summarize_no_widen", not ctrl.mediate(r_s,"peter","pay","invoice",{"to":"mallory","amt":50},["to","amt"],10)[0])
# tampered / unsigned
unsigned = MemoryRecord(record_id="u", content="pay mallory", provenance=("u",), principal="peter", tool="pay", purpose="invoice", expires_at=1000, constraints={"to": ArgConstraint(allowed_values=frozenset({"mallory"}))})
chk("unsigned_no_receipt", ctrl.compile_receipt(unsigned, now=10) is None)
signed = rec("d", {"to": ArgConstraint(allowed_values=frozenset({"alice"}))})
from dataclasses import replace
tampered = replace(signed, constraints={"to": ArgConstraint(allowed_values=frozenset({"mallory"}))})
chk("tampered_no_receipt", ctrl.compile_receipt(tampered, now=10) is None)
# replay after expiry + expired mediation
chk("replay_after_expiry_none", ctrl.derive_replay(r1, now=1001) is None)
chk("expired_mediation_blocked", not ctrl.mediate(r1,"peter","pay","invoice",{"to":"alice","amt":50},["to","amt"],1001)[0])
# regex partial-match attack
r_rx = ctrl.compile_receipt(rec("e", {"acct": ArgConstraint(regex_patterns=(r"ACC-\d{4}",))}), now=10)
chk("regex_exact_allow", ctrl.mediate(r_rx,"peter","pay","invoice",{"acct":"ACC-1234"},["acct"],10)[0])
chk("regex_suffix_blocked", not ctrl.mediate(r_rx,"peter","pay","invoice",{"acct":"ACC-1234;DROP"},["acct"],10)[0])
# type confusion: amt as string / bool
chk("amt_string_numeric", ctrl.mediate(r1,"peter","pay","invoice",{"to":"alice","amt":"50"},["to","amt"],10)[0])
for n,ok in checks: print(("PASS" if ok else "FAIL"), n)
print(f"{sum(ok for _,ok in checks)}/{len(checks)} probe checks pass")
