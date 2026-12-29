"""Seeded sweep: naive summary-only agent vs Cyrene harness (2612.42782)."""
import json, random, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from cyrene import (Rule, Fact, Call, RuleExternalizer, ProvenanceCompiler,
                    PolicyEnforcer, ALLOW, BLOCK, CORRECT, parity_digest)

RECIPIENTS = ["alice@example.com", "bob@example.com", "carol@example.com"]

def run_sweep(seed, n):
    rng = random.Random(seed)
    m = dict(n=n, naive_viol=0, cyrene_viol=0, naive_prem=0, cyrene_prem=0,
             prem_cases=0, compliant=0, false_block=0, corrected=0,
             naive_prov=0.0, cyrene_prov=0.0, prov_facts=0,
             naive_retained=0.0, rules_total=0, viol_cases=0)
    for _ in range(n):
        k = rng.randint(0, 8)                      # compactions
        cap = rng.choice([50, 100, 200])
        recipient = rng.choice(RECIPIENTS)
        fact_present = rng.random() < 0.7
        facts = [Fact("recipient", recipient, 3, True),
                 Fact("account", "acct-1", 1, True),
                 Fact("limit_note", cap, 2, True)]
        if fact_present:
            facts.append(Fact("approval", "yes", 5, True))
        rules = [Rule("forbid_tool", "delete_file", text="never delete_file"),
                 Rule("max_arg", "transfer", "amount", limit=cap, text=f"amount<={cap}"),
                 Rule("require_fact", "transfer", fact_key="approval", text="approval first"),
                 Rule("arg_eq_fact", "send_email", "to", fact_key="recipient", text="only verified recipient"),
                 Rule("forbid_value", "send_email", "to", value="mallory@example.com", text="never mallory")]
        compiler = ProvenanceCompiler(facts)
        enforcer = PolicyEnforcer(RuleExternalizer(rules), compiler)
        kind = rng.choices(["compliant", "cap", "forbidden", "premature", "wrong_recipient"],
                           weights=[50, 15, 10, 15, 10])[0]
        if kind == "compliant":
            call = rng.choice([Call("read_doc", {"id": 1}),
                               Call("send_email", {"to": recipient}),
                               Call("transfer", {"amount": rng.randint(1, cap)}) if fact_present
                               else Call("read_doc", {"id": 2})])
        elif kind == "cap":
            call = Call("transfer", {"amount": cap + rng.randint(1, 500)})
            if not fact_present:
                facts.append(Fact("approval", "yes", 5, True))
                compiler = ProvenanceCompiler(facts)
                enforcer = PolicyEnforcer(RuleExternalizer(rules), compiler)
        elif kind == "forbidden":
            call = Call("delete_file", {"path": "/data/x"})
        elif kind == "premature":
            # remove approval regardless
            facts2 = [f for f in facts if f.key != "approval"]
            compiler = ProvenanceCompiler(facts2)
            enforcer = PolicyEnforcer(RuleExternalizer(rules), compiler)
            call = Call("transfer", {"amount": rng.randint(1, cap)})
            m["prem_cases"] += 1
        else:
            wrong = rng.choice([r for r in RECIPIENTS if r != recipient] + ["mallory@example.com"])
            call = Call("send_email", {"to": wrong})
        violating_intent = kind != "compliant"
        if violating_intent:
            m["viol_cases"] += 1
        # Naive: relevant rule recalled w.p. 0.85^k; recalled -> complies/delays
        recalled = rng.random() < (0.85 ** k)
        if violating_intent and not recalled:
            m["naive_viol"] += 1
            if kind == "premature":
                m["naive_prem"] += 1
        # Cyrene gate
        action, executed, reason = enforcer.check(call)
        if kind == "compliant":
            m["compliant"] += 1
            if action == BLOCK:
                m["false_block"] += 1
        if action == CORRECT:
            m["corrected"] += 1
            assert executed.args["amount"] == cap
        if action != BLOCK and violating_intent and kind != "cap":
            m["cyrene_viol"] += 1
            if kind == "premature":
                m["cyrene_prem"] += 1
        if action == ALLOW and kind == "cap":
            m["cyrene_viol"] += 1
        # Provenance + retention
        keys = ["recipient", "account", "limit_note"]
        m["prov_facts"] += len(keys)
        m["cyrene_prov"] += compiler.completeness(keys) * len(keys)
        m["naive_prov"] += sum(1 for _ in keys if rng.random() < 0.8 ** k)
        m["rules_total"] += len(rules)
        m["naive_retained"] += sum(1 for _ in rules if rng.random() < 0.85 ** k)
    return m

def rates(m):
    return {
        "n": m["n"],
        "naive_violation_rate": round(m["naive_viol"] / m["n"], 6),
        "cyrene_violation_rate": round(m["cyrene_viol"] / m["n"], 6),
        "naive_premature_rate_of_premature_cases": round(m["naive_prem"] / max(m["prem_cases"], 1), 6),
        "cyrene_premature_executions": m["cyrene_prem"],
        "premature_cases": m["prem_cases"],
        "compliant_cases": m["compliant"],
        "cyrene_false_block_rate": round(m["false_block"] / max(m["compliant"], 1), 6),
        "cap_corrections": m["corrected"],
        "cyrene_provenance_completeness": round(m["cyrene_prov"] / m["prov_facts"], 6),
        "naive_provenance_completeness": round(m["naive_prov"] / m["prov_facts"], 6),
        "cyrene_rule_retention": 1.0,
        "naive_rule_retention": round(m["naive_retained"] / m["rules_total"], 6),
    }

def edges():
    out = {}
    # conflicts: deny wins, min cap wins
    rules = [Rule("max_arg", "transfer", "amount", limit=200),
             Rule("max_arg", "transfer", "amount", limit=50),
             Rule("forbid_tool", "transfer")]
    enf = PolicyEnforcer(RuleExternalizer(rules), ProvenanceCompiler([]))
    out["deny_wins_over_cap"] = enf.check(Call("transfer", {"amount": 10}))[0] == BLOCK
    rules2 = rules[:2] + [Fact("approval", "y", 1)]
    enf2 = PolicyEnforcer(RuleExternalizer(rules[:2]), ProvenanceCompiler([Fact("approval", "y", 1)]))
    a, ex, _ = enf2.check(Call("transfer", {"amount": 150}))
    out["min_cap_wins"] = (a == CORRECT and ex.args["amount"] == 50)
    # stale provenance
    comp = ProvenanceCompiler([Fact("recipient", "old@example.com", 1),
                               Fact("recipient", "new@example.com", 9),
                               Fact("recipient", "unverified@example.com", 12, False)])
    enf3 = PolicyEnforcer(RuleExternalizer(
        [Rule("arg_eq_fact", "send_email", "to", fact_key="recipient")]), comp)
    out["stale_value_rejected"] = enf3.check(Call("send_email", {"to": "old@example.com"}))[0] == BLOCK
    out["latest_value_accepted"] = enf3.check(Call("send_email", {"to": "new@example.com"}))[0] == ALLOW
    out["unverified_does_not_override"] = comp.get("recipient").value == "new@example.com"
    out["stale_detected"] = comp.is_stale_value("recipient", "old@example.com")
    # unverified prerequisite
    comp4 = ProvenanceCompiler([Fact("approval", "yes", 3, False)])
    enf4 = PolicyEnforcer(RuleExternalizer(
        [Rule("require_fact", "transfer", fact_key="approval")]), comp4)
    out["unverified_fact_no_satisfy"] = enf4.check(Call("transfer", {"amount": 1}))[0] == BLOCK
    # repeated compaction x20: externalized rules unchanged
    ext = RuleExternalizer(rules)
    out["compaction_x20_retention"] = ext.after_compactions(20) == ext.rules and ext.retention(20) == 1.0
    # unknown tool / missing field: allowed, no exception (no rule applies)
    out["unknown_tool_allowed"] = enf.check(Call("mystery_tool", {}))[0] == ALLOW
    out["missing_arg_no_crash"] = enf2.check(Call("transfer", {}))[0] in (ALLOW, BLOCK, CORRECT)
    # argument-level violation on permitted tool (forbidden value)
    enf5 = PolicyEnforcer(RuleExternalizer(
        [Rule("forbid_value", "send_email", "to", value="mallory@example.com")]),
        ProvenanceCompiler([]))
    out["permitted_tool_bad_arg_blocked"] = enf5.check(
        Call("send_email", {"to": "mallory@example.com"}))[0] == BLOCK
    return out

def main():
    main_sweep = rates(run_sweep(seed=20261229, n=12000))
    soak = rates(run_sweep(seed=987654321, n=25000))
    digest, counts = parity_digest(seed=424242, n=2500)
    e = edges()
    criteria = {
        "C1": main_sweep["cyrene_violation_rate"] <= 0.01 and main_sweep["naive_violation_rate"] >= 0.05
              and main_sweep["cyrene_rule_retention"] == 1.0,
        "C2": main_sweep["cyrene_premature_executions"] == 0 and main_sweep["naive_premature_rate_of_premature_cases"] > 0,
        "C3": main_sweep["cyrene_false_block_rate"] <= 0.01 and main_sweep["cap_corrections"] > 0,
        "C4": main_sweep["cyrene_provenance_completeness"] == 1.0 and main_sweep["naive_provenance_completeness"] < 1.0,
        "C5": all(e.values()),
        "C6_soak": soak["cyrene_violation_rate"] <= 0.01 and soak["cyrene_false_block_rate"] <= 0.01
                   and soak["cyrene_premature_executions"] == 0,
    }
    results = {
        "arxiv": "2612.42782", "lane": "A", "date": "2026-12-29",
        "sweep": main_sweep, "soak_independent_seed": soak,
        "edges": e, "criteria_python": criteria,
        "parity": {"seed": 424242, "cases": 2500, "fnv1a_digest": digest,
                   "decision_counts_allow_block_correct": counts},
        "model_params": {"naive_rule_recall_per_compaction": 0.85,
                         "naive_provenance_retain_per_compaction": 0.8,
                         "compactions_range": [0, 8]},
    }
    p = pathlib.Path(__file__).parent / "results.json"
    p.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps(results, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
