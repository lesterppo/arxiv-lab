import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from arxiv_lab.agent.cyrene import *
class TestCyreneCPU(unittest.TestCase):
    def test_gate_blocks_and_corrects(self):
        enf = PolicyEnforcer(RuleExternalizer([
            Rule("forbid_tool", "delete_file"),
            Rule("max_arg", "transfer", "amount", limit=100),
            Rule("require_fact", "transfer", fact_key="approval")]),
            ProvenanceCompiler([Fact("approval", "y", 1)]))
        self.assertEqual(enf.check(Call("delete_file"))[0], BLOCK)
        a, ex, _ = enf.check(Call("transfer", {"amount": 500}))
        self.assertEqual((a, ex.args["amount"]), (CORRECT, 100))
    def test_premature_and_stale(self):
        enf = PolicyEnforcer(RuleExternalizer(
            [Rule("arg_eq_fact", "send_email", "to", fact_key="recipient")]),
            ProvenanceCompiler([Fact("recipient", "old@x", 1), Fact("recipient", "new@x", 9)]))
        self.assertEqual(enf.check(Call("send_email", {"to": "old@x"}))[0], BLOCK)
        self.assertEqual(enf.check(Call("send_email", {"to": "new@x"}))[0], ALLOW)
    def test_retention_and_parity(self):
        ext = RuleExternalizer([Rule("forbid_tool", "x")])
        self.assertEqual(ext.retention(20), 1.0)
        self.assertEqual(parity_digest(424242, 2500)[0], "467e1a35")
if __name__ == "__main__":
    unittest.main(verbosity=1)
