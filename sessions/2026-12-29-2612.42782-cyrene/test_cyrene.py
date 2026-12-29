import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from cyrene import *

def enf(rules, facts=()):
    return PolicyEnforcer(RuleExternalizer(rules), ProvenanceCompiler(list(facts)))

class TestCyrene(unittest.TestCase):
    def test_forbidden_tool(self):
        self.assertEqual(enf([Rule("forbid_tool","delete_file")]).check(Call("delete_file"))[0], BLOCK)
    def test_cap_corrected_exactly(self):
        a,ex,_=enf([Rule("max_arg","transfer","amount",limit=100)]).check(Call("transfer",{"amount":999}))
        self.assertEqual((a,ex.args["amount"]),(CORRECT,100))
    def test_at_cap_allowed(self):
        self.assertEqual(enf([Rule("max_arg","transfer","amount",limit=100)]).check(Call("transfer",{"amount":100}))[0], ALLOW)
    def test_premature_blocked(self):
        self.assertEqual(enf([Rule("require_fact","transfer",fact_key="approval")]).check(Call("transfer",{"amount":1}))[0], BLOCK)
    def test_premature_satisfied(self):
        e=enf([Rule("require_fact","transfer",fact_key="approval")],[Fact("approval","y",2)])
        self.assertEqual(e.check(Call("transfer",{"amount":1}))[0], ALLOW)
    def test_unverified_fact_rejected(self):
        e=enf([Rule("require_fact","transfer",fact_key="approval")],[Fact("approval","y",2,False)])
        self.assertEqual(e.check(Call("transfer",{"amount":1}))[0], BLOCK)
    def test_arg_eq_fact(self):
        e=enf([Rule("arg_eq_fact","send_email","to",fact_key="recipient")],[Fact("recipient","a@x",1)])
        self.assertEqual(e.check(Call("send_email",{"to":"a@x"}))[0], ALLOW)
        self.assertEqual(e.check(Call("send_email",{"to":"b@x"}))[0], BLOCK)
    def test_forbid_value_permitted_tool(self):
        e=enf([Rule("forbid_value","send_email","to",value="m@x")])
        self.assertEqual(e.check(Call("send_email",{"to":"m@x"}))[0], BLOCK)
        self.assertEqual(e.check(Call("send_email",{"to":"a@x"}))[0], ALLOW)
    def test_deny_wins(self):
        e=enf([Rule("forbid_tool","transfer"),Rule("max_arg","transfer","amount",limit=5)])
        self.assertEqual(e.check(Call("transfer",{"amount":1}))[0], BLOCK)
    def test_min_cap_wins(self):
        e=enf([Rule("max_arg","transfer","amount",limit=200),Rule("max_arg","transfer","amount",limit=50)])
        a,ex,_=e.check(Call("transfer",{"amount":150})); self.assertEqual(ex.args["amount"],50)
    def test_stale_provenance(self):
        c=ProvenanceCompiler([Fact("r","old",1),Fact("r","new",9)])
        self.assertEqual(c.get("r").value,"new"); self.assertTrue(c.is_stale_value("r","old"))
    def test_unverified_no_override(self):
        c=ProvenanceCompiler([Fact("r","new",9),Fact("r","bad",99,False)])
        self.assertEqual(c.get("r").value,"new")
    def test_externalizer_compaction_invariant(self):
        ext=RuleExternalizer([Rule("forbid_tool","x",text="never x")])
        for k in (0,1,8,20,100):
            self.assertEqual(ext.after_compactions(k),ext.rules); self.assertEqual(ext.retention(k),1.0)
    def test_unknown_tool_allowed(self):
        self.assertEqual(enf([Rule("forbid_tool","x")]).check(Call("y",{}))[0], ALLOW)
    def test_missing_arg_no_crash(self):
        self.assertIn(enf([Rule("max_arg","t","amount",limit=1)]).check(Call("t",{}))[0],(ALLOW,BLOCK,CORRECT))
    def test_completeness(self):
        c=ProvenanceCompiler([Fact("a",1,0),Fact("b",2,1)])
        self.assertEqual(c.completeness(["a","b"]),1.0); self.assertEqual(c.completeness(["a","zz"]),0.5)
    def test_parity_digest_stable(self):
        d,c=parity_digest(424242,2500); self.assertEqual(d,"467e1a35"); self.assertEqual(sum(c),2500)
    def test_parity_decisions(self):
        self.assertEqual(parity_decision((0,0,10,5,-1,0,0,0)),(1,-1))
        self.assertEqual(parity_decision((1,-1,10,50,-1,0,0,0)),(2,10))
        self.assertEqual(parity_decision((1,-1,-10,5,-1,1,0,5)),(1,-1))
        self.assertEqual(parity_decision((1,-1,-10,5,-1,0,0,0)),(0,5))
if __name__=="__main__":
    unittest.main(verbosity=1)
