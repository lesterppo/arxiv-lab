"""CPU test for arXiv:2612.14219 -- TMerge validated replay.

Claims under test:
 1. TMerge final workspace == serial oracle, incl. under high conflict.
 2. Naive last-writer-wins merge of concurrent forks diverges from
    serial under conflict, but is exact with disjoint private keys.
 3. Merge re-calls the model only where the rebuilt input changed:
    zero re-calls with no conflicts, strictly fewer than full serial
    re-execution under moderate conflict; simulated wall cost beats
    serial at low conflict.
Deterministic, stdlib only.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arxiv_lab.multiagent.tmerge import (
    AgentTask, Step, input_hash, model_reply, naive_merge,
    serial_execute, tmerge,
)


def make_group(rng, p_conflict, hot=4, private=6):
    n_agents = rng.randint(2, 5)
    initial = tuple(rng.randint(0, 99)
                    for _ in range(hot + private * n_agents))
    tasks = []
    for a in range(n_agents):
        priv = list(range(hot + private * a, hot + private * (a + 1)))

        def pick():
            return rng.randrange(hot) if rng.random() < p_conflict \
                else rng.choice(priv)

        steps = tuple(
            Step(tuple(pick() for _ in range(rng.randint(1, 3))),
                 pick(), rng.randint(0, 999))
            for _ in range(rng.randint(4, 10)))
        tasks.append(AgentTask(a, steps))
    return tasks, initial


def test_hash_and_reply_deterministic_and_input_sensitive():
    step = Step((0, 1), 2, 42)
    h1 = input_hash(0, 0, step, (10, 20), -1)
    assert h1 == input_hash(0, 0, step, (10, 20), -1)
    assert h1 != input_hash(0, 0, step, (10, 21), -1)   # read value moved
    assert h1 != input_hash(0, 0, step, (10, 20), 7)    # prev reply moved
    assert model_reply(0, 0, step, (10, 20), -1) == \
        model_reply(0, 0, step, (10, 20), -1)
    assert model_reply(0, 0, step, (10, 20), -1) != \
        model_reply(0, 0, step, (10, 21), -1)


def test_no_conflict_zero_recalls_naive_exact():
    rng = random.Random(7)
    for _ in range(100):
        tasks, initial = make_group(rng, 0.0)
        oracle = serial_execute(tasks, initial)
        tm = tmerge(tasks, initial)
        assert tm.final == oracle.final
        assert tm.merge_model_calls == 0
        assert tm.reused == sum(len(t.steps) for t in tasks)
        assert naive_merge(tasks, initial).final == oracle.final
        assert tm.wall_cost < oracle.wall_cost


def test_high_conflict_tmerge_exact_naive_diverges():
    rng = random.Random(261214219)
    naive_ok = tm_ok = groups = 0
    for _ in range(300):
        tasks, initial = make_group(rng, 0.9)
        oracle = serial_execute(tasks, initial)
        naive_ok += naive_merge(tasks, initial).final == oracle.final
        tm_ok += tmerge(tasks, initial).final == oracle.final
        groups += 1
    assert tm_ok == groups, (tm_ok, groups)
    assert naive_ok / groups < 0.1, naive_ok / groups


def test_moderate_conflict_savings():
    rng = random.Random(99)
    recalls = steps = 0
    for _ in range(300):
        tasks, initial = make_group(rng, 0.2)
        tm = tmerge(tasks, initial)
        assert tm.final == serial_execute(tasks, initial).final
        recalls += tm.merge_model_calls
        steps += sum(len(t.steps) for t in tasks)
    assert 0 < recalls < steps  # some re-calls, far from full re-run
    assert recalls / steps < 0.6, recalls / steps


def test_single_agent_and_empty():
    tasks = [AgentTask(0, (Step((0,), 1, 5), Step((1,), 0, 6)))]
    initial = (3, 4)
    tm = tmerge(tasks, initial)
    assert tm.final == serial_execute(tasks, initial).final
    assert tm.merge_model_calls == 0
    assert tmerge([], initial).final == initial
    assert serial_execute([], initial).final == initial


if __name__ == "__main__":
    test_hash_and_reply_deterministic_and_input_sensitive()
    test_no_conflict_zero_recalls_naive_exact()
    test_high_conflict_tmerge_exact_naive_diverges()
    test_moderate_conflict_savings()
    test_single_agent_and_empty()
    print("test_multiagent_tmerge_cpu: ALL PASS")
