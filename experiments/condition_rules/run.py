"""Conditional file tasks learned from before/after states only. Run against any source tree:

PYTHONPATH=<tree>/src python experiments/condition_rules/run.py OUTPUT.json
"""
from itertools import product
import json
from multiprocessing import Pool
import random
import sys
import time

OPS = ("file.read", "file.write", "path.exists", "file.remove", "file.move", "directory.create")


def copy(files, dirs, a, b):
    files[b] = files[a]


def remove(files, dirs, a, *_):
    del files[a]


def move(files, dirs, a, b):
    files[b] = files.pop(a)


def create(files, dirs, a, *_):
    dirs.add(a)


# name: input types, body calls, facts that vary, condition, effect. Facts "a"/"b": that path exists.
TASKS = {
    "copy if flag": ("ppv", 2, "f", lambda f: f, copy),
    "create directory if absent": ("p", 1, "a", lambda a: not a, create),
    "copy if target absent": ("pp", 2, "b", lambda b: not b, copy),
    "remove if present": ("p", 1, "a", lambda a: a, remove),
    "remove only if backup exists": ("pp", 1, "ab", lambda a, b: a and b, remove),
    "move if source present and target absent": ("pp", 1, "ab", lambda a, b: a and not b, move),
    "copy if flag and target absent": ("ppv", 2, "bf", lambda b, f: f and not b, copy),
    "remove if either flag": ("pvv", 1, "fg", lambda f, g: f or g, remove),
    "remove if exactly one flag": ("pvv", 1, "fg", lambda f, g: f != g, remove),
}


def case(rng, task, facts):
    from vectorpro.learning.stateful import StateExample
    kinds, _, names, condition, effect = TASKS[task]
    word = lambda: "".join(rng.choice("abcdefghijklmnop") for _ in range(6))
    known = dict(zip(names, facts))
    paths, values = [word(), word()][:kinds.count("p")], [int(known.get(n, 0)) * rng.randint(1, 200) for n in "fg"][:kinds.count("v")]
    files, dirs = {"keep": word().encode()}, set()
    for letter, path in zip("ab", paths):
        if known.get(letter, letter == "a" and effect is not create):
            dirs.add(path) if effect is create else files.update({path: word().encode()})
    after, after_dirs = dict(files), set(dirs)
    if condition(*facts):
        effect(after, after_dirs, *paths)
    return StateExample(tuple(paths + values), files, after, before_directories=tuple(sorted(dirs)), after_directories=tuple(sorted(after_dirs)))


def learn(job):
    task, seed, seconds = job
    import torch
    torch.set_num_threads(1)
    from vectorpro.learning.stateful import StateLesson, evaluate, learn_stateful
    from vectorpro.runtime import VectorRuntime
    rng, (kinds, calls, names, *_) = random.Random(seed), TASKS[task]
    combinations = list(product((False, True), repeat=len(names)))
    cases = lambda repeat: [case(rng, task, f) for f in combinations for _ in range(repeat)]
    runtime = VectorRuntime()
    runtime.provide_host_operations(OPS)
    lesson = StateLesson(tuple({"p": "path", "v": "value"}[k] for k in kinds), cases(2), cases(1), max_steps=4, control_flow=True,
                         branches_only=True, candidate_budget=10**9, time_budget_seconds=seconds)
    begin = time.perf_counter()
    outcome = learn_stateful(runtime.registry, "learned", lesson)
    took, last = time.perf_counter() - begin, outcome.history[-1]
    unseen = sum(evaluate(outcome.capability.executable, c, lesson) for c in cases(10)) if outcome.capability else 0
    return {"task": task, "seed": seed, "learned": bool(outcome.capability), "seconds": took, "candidates": last["candidates"],
            "unseen_passed": unseen, "unseen": 10 * len(combinations), "condition": last.get("condition"), "reason": last.get("reason")}


if __name__ == "__main__":
    with Pool(4) as pool:
        rows = pool.map(learn, [(t, s, 30) for t in TASKS for s in range(3)], chunksize=1)
    for t in TASKS:
        mine = [r for r in rows if r["task"] == t]
        print(t.ljust(42), f"learned {sum(r['learned'] for r in mine)}/3", "unseen", [r["unseen_passed"] for r in mine], "of", mine[0]["unseen"],
              "seconds", [round(r["seconds"], 2) for r in mine], "candidates", mine[0]["candidates"], mine[0]["condition"], flush=True)
    json.dump(rows, open(sys.argv[1], "w"), indent=1)
