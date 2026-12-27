"""Unit tests for exact PACT + optional Rust parity comparison."""
import json
import os
import subprocess
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(__file__))
from pact import PACT, ipsc_violations, seq_phragmen


def test_example1():
    ballots = [{"a": 0, "b": 1}, {"a": 0, "b": 1}, {"b": 0, "a": 1}]
    p = PACT(["a", "b"], ballots, lambda W: len(W) <= 2)
    assert p.run() == ["a", "b"]
    assert p.chains[0][1] == [(("a", "b"), Fraction(1)), (("a",), Fraction(3, 2))]
    assert p.chains[1][1] == [(("a", "b"), Fraction(2)), (("b",), Fraction(3))]


def test_approval_equals_phragmen_small():
    ballots = [{0: 0, 1: 0}, {0: 0}, {1: 0, 2: 0}, {2: 0}, {0: 0, 2: 0}]
    got = PACT([0, 1, 2], ballots, lambda W: len(W) <= 2).run()
    assert got == seq_phragmen([0, 1, 2], ballots, 2)


def test_ipsc_checker_catches_violation():
    # 2 voters approve only a; 1 approves only b; k=1. Electing b
    # violates IPSC for coalition {0,1} X={a} (bound |T|<=1/2 -> T=empty,
    # and {a} is extendable).
    ballots = [{0: 0}, {0: 0}, {1: 0}]
    assert ipsc_violations([0, 1], ballots, [1], lambda W: len(W) <= 1)
    assert not ipsc_violations([0, 1], ballots, [0], lambda W: len(W) <= 1)
    assert PACT([0, 1], ballots, lambda W: len(W) <= 1).run() == [0]


def test_minimax_z():
    z = PACT.minimax_z([Fraction(0), Fraction(0), Fraction(1)])
    assert z == Fraction(1, 2)
    assert sum(max(z - e, Fraction(0)) for e in
               [Fraction(0), Fraction(0), Fraction(1)]) == 1


def test_rust_parity_if_built():
    here = os.path.dirname(__file__)
    binary = os.path.join(here, "rust", "target", "release", "pact-parity")
    if not os.path.exists(binary):
        print("rust binary not built here; parity leg runs in VM")
        return
    out = subprocess.run([binary, os.path.join(here, "instances.txt")],
                         capture_output=True, text=True, check=True).stdout
    results = json.load(open(os.path.join(here, "results.json")))
    assert f"approval_digest={results['c2_approval_phragmen']['digest']}" in out
    assert "ipsc_instances=60 ipsc_violations=0" in out


if __name__ == "__main__":
    test_example1()
    test_approval_equals_phragmen_small()
    test_ipsc_checker_catches_violation()
    test_minimax_z()
    test_rust_parity_if_built()
    print("5/5 pact tests pass")
