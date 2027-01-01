"""Does a third value (-1) help? rules | cells | weights | memory. See docs/TERNARY.md."""
from __future__ import annotations

import argparse
from itertools import combinations, product
import json
from multiprocessing import Pool
import os
from pathlib import Path
import pickle
import random
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT / "experiments/path_model"), str(ROOT / "src")]
OUT, PATH = ROOT / "results/ternary", ROOT / "results/path_model"


def save(name, data):
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n")


# --- condition rules ---------------------------------------------------------------------------

def rule_masks(n, values):
    """Every rule over n inputs and the rows it matches. 1 must be true, -1 must be false, 0 ignored."""
    rows = np.array(list(product((0, 1), repeat=n)), np.int8)
    rules = np.array(list(product(values, repeat=n)), np.int8)
    match = np.stack([np.all((r == 0) | (rows == (r > 0)), 1) for r in rules])
    return rules, match


def learn_rules(match, literals, seen, truth):
    """Greedy OR of rules that never match a seen false row. Uncovered true rows are memorized."""
    usable = ~(match[:, seen & ~truth].any(1))
    predicted, left, count = np.zeros(len(truth), bool), seen & truth, 0
    while left.any():
        gain = np.where(usable, match[:, left].sum(1), 0)
        if not gain.max():
            predicted |= left
            count += int(left.sum())
            break
        best = np.flatnonzero(gain == gain.max())
        best = best[np.argmin(literals[best])]
        predicted |= match[best]
        left = left & ~match[best]
        count += 1
    return predicted, count


def target(rng, kind, n):
    rows = np.array(list(product((0, 1), repeat=n)), bool)
    while True:
        if kind == "random table":
            y = np.array([rng.random() < .5 for _ in rows])
        elif kind == "xor of two":
            a, b = rng.sample(range(n), 2)
            y = rows[:, a] ^ rows[:, b]
        else:
            y = np.zeros(len(rows), bool)
            for _ in range(rng.randint(1, 2)):
                term = np.ones(len(rows), bool)
                for i in rng.sample(range(n), rng.randint(1, 3)):
                    term &= rows[:, i] == (kind == "positive rules" or rng.random() < .5)
                y |= term
        if 16 <= y.sum() <= len(y) - 16:
            return y


def rules(_):
    n, sizes, trials = 8, (16, 32, 64, 128), 150
    spaces = {"0/1": rule_masks(n, (0, 1))[::-1], "-1/0/1": rule_masks(n, (-1, 0, 1))[::-1]}
    result = []
    for kind in ("mixed rules", "positive rules", "xor of two", "random table"):
        for m in sizes:
            rng, score, count = random.Random(m), {}, {}
            for _ in range(trials):
                y, seen = target(rng, kind, n), np.zeros(2 ** n, bool)
                seen[rng.sample(range(2 ** n), m)] = True
                guesses = {"table": (np.where(seen, y, y[seen].mean() > .5), m)}
                for name, (match, rule) in spaces.items():
                    guesses[name] = learn_rules(match, np.abs(rule).sum(1), seen, y)
                hidden = ~seen
                for name, (g, c) in guesses.items():
                    # Mean of accuracy on true and false unseen rows: always answering "no" scores 0.5.
                    parts = [np.mean(g[hidden & (y == v)] == v) for v in (False, True) if (hidden & (y == v)).any()]
                    score.setdefault(name, []).append(np.mean(parts))
                    count.setdefault(name, []).append(c)
            row = {"target": kind, "examples": m, "balanced_accuracy": {k: float(np.mean(v)) for k, v in score.items()},
                   "stored_rows": {k: float(np.mean(v)) for k, v in count.items()}}
            result.append(row)
            print(kind.ljust(15), str(m).rjust(4), {k: round(v, 3) for k, v in row["balanced_accuracy"].items()},
                  {k: round(v, 1) for k, v in row["stored_rows"].items()}, flush=True)
    save("rules", result)


def minimum_rows(table):
    """Fewest -1/0/1 rows reproducing a complete table; each row fixes the whole output."""
    n = int(np.log2(len(table)))
    match = rule_masks(n, (-1, 0, 1))[1]
    groups = {}
    for i, r in enumerate(table):
        groups.setdefault(tuple(r), set()).add(i)
    total = 0
    for members in groups.values():
        cubes = [set(np.flatnonzero(m)) for m in match if set(np.flatnonzero(m)) <= members]
        cubes = [c for c in cubes if not any(c < d for d in cubes)]
        total += next(k for k in range(1, len(members) + 1)
                      if any(set().union(*pick) == members for pick in combinations(cubes, k)))
    return total


def cells(_):
    """All distinct learned cell tables stored in this repository."""
    from vectorpro.runtime import VectorRuntime
    found = {}

    def visit(value):
        if isinstance(value, dict):
            if value.get("kind") == "unit" and "table" in value:
                found.setdefault(json.dumps([value["signature"], value["table"]]), None)
            for v in value.values():
                visit(v)
        elif isinstance(value, list):
            for v in value:
                visit(v)

    for p in sorted((ROOT / "results").glob("**/*.json")):
        if p.stat().st_size < 50_000_000:
            try:
                visit(json.loads(p.read_text()))
            except (ValueError, UnicodeDecodeError):
                pass
    for p in sorted((ROOT / "results").glob("**/program.pt")):
        for c in VectorRuntime.load(p).registry:
            visit(c.provenance)
    result = []
    for key in found:
        signature, table = json.loads(key)
        # itertools.product order differs from the stored bit order only by input renaming.
        row = {"signature": signature, "rows": len(table), "ternary_rows": minimum_rows(table), "table": table}
        result.append(row)
        print(signature, row["rows"], "->", row["ternary_rows"], table)
    save("cells", result)


# --- path model weights ------------------------------------------------------------------------

def quantize(w, kind):
    """Forward uses the restricted values times one positive scale per layer; gradients pass through."""
    size = w.abs().mean().detach()
    if kind == "0/1":
        q = (w > 0).float() * 2 * size
    elif kind == "-1/1":
        q = torch.where(w > 0, size, -size)
    else:  # -1/0/1
        keep = w.abs() > .7 * size
        q = w.sign() * keep * (w.abs() * keep).sum().detach() / keep.sum().clamp(min=1)
    return w + (q - w).detach()


class Restricted(nn.Linear):
    kind = None

    def forward(self, x):
        return nn.functional.linear(x, quantize(self.weight, self.kind), self.bias)


def build(kind):
    from model import PathModel
    model = PathModel()
    if kind != "float":
        for block in model.children():
            for i, layer in enumerate(block):
                if isinstance(layer, nn.Linear):
                    block[i].__class__, block[i].kind = Restricted, kind
    return model


DATA = {}


def train_weights(job):
    from run_path import collate, nn_loss
    from model import log_probs
    kind, seed, lr, steps = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng, model, begin = random.Random(seed), build(kind), time.perf_counter()
    opt = torch.optim.Adam(model.parameters(), lr)
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * (1 - s / steps) + lr / 100
        reg, pair, glob, mask, path, y = collate(rng.sample(DATA["rows"], 128), False)
        loss = nn_loss(log_probs(model, reg, pair, glob, mask, path), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
    good = 0
    with torch.no_grad():
        for i in range(0, 3000, 250):
            reg, pair, glob, mask, path, y = collate(DATA["held"][i:i + 250], False)
            good += float((log_probs(model, reg, pair, glob, mask, path).argmax(1) == y).sum())
        zero = np.mean([float((quantize(l.weight, l.kind) == 0).float().mean()) for l in model.modules() if isinstance(l, Restricted)] or [0])
        # Evaluate with plain linear layers holding the restricted values.
        for l in model.modules():
            if isinstance(l, Restricted):
                l.weight.copy_(quantize(l.weight, l.kind))
    return {"kind": kind, "seed": seed, "lr": lr, "steps": steps, "step_accuracy": good / 3000, "zero_fraction": float(zero),
            "train_seconds": time.perf_counter() - begin, "state": model.state_dict()}


def solve_weights(job):
    from model import PathModel, Policy
    from search import search
    split, index, problem, name, state = job
    torch.set_num_threads(1)
    model = PathModel()
    model.load_state_dict(state)
    policy, train, check = Policy(model, False), problem.cases(0, 3), problem.cases(3, 5)
    policy(train.start(), train.after)
    r = search(train, check.solved_by, "policy", 2, max_steps=14 if split == "hard" else 10, policy=policy)
    return {"split": split, "problem": index, "arm": name, "solved": bool(r["program"]) and problem.cases(5, 8).solved_by(r["program"]),
            "candidates": r["candidates"], "seconds": r["seconds"]}


KINDS = ("float", "0/1", "-1/1", "-1/0/1")


def weights(a):
    rows = pickle.load(open(PATH / "train.pkl", "rb"))
    random.Random(0).shuffle(rows)
    DATA.update(held=rows[:3000], rows=rows[3000:])
    import gc
    gc.freeze()  # workers share the data by fork
    with Pool(4) as pool:
        # One learning rate per kind, chosen by step accuracy on a seed that is not reported.
        pilot = pool.map(train_weights, [(k, 10, lr, a.steps // 4) for k in KINDS for lr in (1e-3, 2e-3, 6e-3)], chunksize=1)
        best = {k: max((p for p in pilot if p["kind"] == k), key=lambda p: p["step_accuracy"])["lr"] for k in KINDS}
        print({(p["kind"], p["lr"]): round(p["step_accuracy"], 3) for p in pilot}, flush=True)
        models = pool.map(train_weights, [(k, s, best[k], a.steps) for s in range(3) for k in KINDS], chunksize=1)
        for m in models:
            print(m["kind"], m["seed"], round(m["step_accuracy"], 4), round(m["zero_fraction"], 2), round(m["train_seconds"]), flush=True)
        data = pickle.load(open(PATH / "eval.pkl", "rb"))
        jobs = [(split, i, p, f"{m['kind']} s{m['seed']}", m["state"]) for split in ("test", "hard") for i, p in enumerate(data[split][::2]) for m in models]
        random.Random(3).shuffle(jobs)
        solved = pool.map(solve_weights, jobs, chunksize=4)
    solved.sort(key=lambda r: (r["split"], r["arm"], r["problem"]))
    for split in ("test", "hard"):
        for k in KINDS:
            mine = [[r for r in solved if r["split"] == split and r["arm"] == f"{k} s{s}"] for s in range(3)]
            print(split, k.ljust(7), [sum(r["solved"] for r in x) for x in mine], "of", len(mine[0]),
                  "median candidates", np.median([r["candidates"] for x in mine for r in x if r["solved"]]), flush=True)
    strip = lambda ms: [{k: v for k, v in m.items() if k != "state"} for m in ms]
    save("weights", {"pilot": strip(pilot), "models": strip(models), "solved": solved})


# --- memory of tried steps ---------------------------------------------------------------------

def walk(problem, memory, seconds, seed):
    """Random restarts. none: forgets. failed: one bit per step. three: failed / unknown / worked."""
    from dsl import Invalid, same
    goal, check, rng = problem.cases(0, 3).after, problem.cases(3, 5), random.Random(seed)
    start, begin, tried, repeats, notes, used = problem.cases(0, 3).start(), time.perf_counter(), 0, 0, {}, set()
    while True:
        state = start
        for _ in range(10):
            here = state.key()
            known = notes.setdefault(here, {})
            actions = list(state.actions())
            if memory != "none":
                actions = [x for x in actions if known.get(x) != -1]
            if memory == "three":
                actions = [x for x in actions if x not in known] or actions
            if not actions:
                break
            action = rng.choice(actions)
            if time.perf_counter() - begin > seconds:
                return False, tried, repeats
            tried += 1
            repeats += (here, action) in used
            used.add((here, action))
            try:
                state = state.apply(*action)
            except Invalid:
                known[action] = -1
                continue
            known[action] = 1
            if same(state.fss, goal) and check.solved_by(state.program):
                return problem.cases(5, 8).solved_by(state.program), tried, repeats
    # unreachable


def walk_job(job):
    i, problem, memory, seed = job
    solved, tried, repeats = walk(problem, memory, 2, seed)
    return {"problem": i, "length": problem.length, "memory": memory, "seed": seed, "solved": solved, "candidates": tried, "repeats": repeats}


def memory(_):
    problems = pickle.load(open(PATH / "eval.pkl", "rb"))["test"][::3]
    jobs = [(i, p, m, s) for i, p in enumerate(problems) for m in ("none", "failed", "three") for s in range(3)]
    random.Random(4).shuffle(jobs)
    with Pool(4) as pool:
        rows = pool.map(walk_job, jobs, chunksize=1)
    rows.sort(key=lambda r: (r["memory"], r["seed"], r["problem"]))
    for m in ("none", "failed", "three"):
        mine = [r for r in rows if r["memory"] == m]
        print(m.ljust(7), [sum(r["solved"] for r in mine if r["seed"] == s) for s in range(3)], "of", len(problems),
              "repeated", round(sum(r["repeats"] for r in mine) / sum(r["candidates"] for r in mine), 3),
              "candidates", sum(r["candidates"] for r in mine))
    save("memory", rows)


if __name__ == "__main__":
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_path", ROOT / "experiments/path_model/run.py")
    sys.modules["run_path"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules["run_path"])
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["rules", "cells", "weights", "memory"])
    ap.add_argument("--steps", type=int, default=3000)
    a = ap.parse_args()
    globals()[a.action](a)
