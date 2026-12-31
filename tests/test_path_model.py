import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "path_model"))
from dsl import OPS, SIG, Invalid, practical, sample, step
from search import search
from vectorpro.host import MemoryHostContext


def test_simulator_matches_memory_host_including_failures():
    rng, checked, failed = random.Random(4), 0, 0
    while checked < 3000:
        p = sample(rng, 1)
        if p is None:
            continue
        state = p.start()
        for op, refs in p.program:
            for other, args in rng.sample(list(state.actions()), min(12, len(list(state.actions())))):
                files, dirs = state.fss[0]
                host = MemoryHostContext({k: v.encode() for k, v in files.items()}, directories=set(dirs))
                values = [state.regs[i][1][0] for i in args]
                try:
                    r = host.invoke(other, tuple(host.put(v.encode()) for v in values), 16)
                    expected = (bytes(host.buffers[r]).decode() if SIG[other][1] != "value" else None,
                                {k: v.decode() for k, v in host.files.items()}, host.directories)
                except (OSError, ValueError):
                    expected = None
                try:
                    result, (f, d) = step(other, values, state.fss[0])
                    actual = (result, f, set(d))
                except Invalid:
                    actual, failed = None, failed + 1
                assert actual == expected, (other, values)
                checked += 1
            where = {r: i for i, r in enumerate(state.refs)}
            state = state.apply(op, tuple(where[r] for r in refs))
    assert failed > 100


def test_generated_and_practical_problems_replay_and_search_never_reads_the_program():
    rng = random.Random(8)
    problems = [p for p in (sample(rng, 8) for _ in range(60)) if p] + practical()
    assert all(p.solved_by(p.program) for p in problems)
    copy = practical()[0]
    train = copy.cases(0, 3)
    train.program = None
    for order in ("plain", "dedup", "distance"):
        r = search(train, copy.cases(3, 5).solved_by, order, seconds=10, weight=1)
        assert r["reason"] == "solved" and copy.solved_by(r["program"])


def test_search_reports_failure_for_an_unreachable_goal():
    copy = practical()[0].cases(0, 3)
    copy.after = tuple(({**f, "unexpected": "content"}, d) for f, d in copy.after)
    r = search(copy, lambda _: True, "dedup", seconds=10, max_steps=2)
    assert r["program"] is None and r["reason"] == "exhausted"
