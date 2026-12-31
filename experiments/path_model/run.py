"""generate | train | evaluate | baseline | report. See docs/PATH_MODEL.md for the fixed protocol."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from multiprocessing import Pool
import os
from pathlib import Path
import pickle
import random
import statistics
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

from dsl import OPS, SIG, practical, sample
from model import PathModel, Policy, features, flat_index, log_probs
from search import search

TRAIN_CASES, VALIDATION, HELD_OUT = 3, 2, 3
LENGTHS = range(2, 9)


def shape(p):
    return (p.kinds, p.program)


def gen_train(args):
    """Problems plus featurized (state, goal, next action) steps, goal-aware and goal-blind."""
    seed, count, banned = args
    rng, rows, lengths = random.Random(seed), [], Counter()
    while len(rows) < count:
        p = sample(rng, TRAIN_CASES)
        if p is None or p.length < 1 or shape(p) in banned:
            continue
        # Keep short problems from dominating.
        if p.length <= 2 and rng.random() < .7:
            continue
        lengths[p.length] += 1
        state = p.start()
        for op, refs in p.program:
            where = {r: i for i, r in enumerate(state.refs)}
            action = (op, tuple(where[r] for r in refs))
            kinds = np.array([r[0] == "path" for r in state.regs], np.float32)
            aware, blind = features(state, p.after), features(state, state.fss)
            rows.append((tuple(a.astype(np.float16) for a in aware), tuple(a.astype(np.float16) for a in blind),
                         kinds, action))
            state = state.apply(*action)
    return rows, lengths


def gen_eval(args):
    seed, per_length, lengths = args
    rng, found, seen = random.Random(seed), defaultdict(list), set()
    while any(len(found[k]) < per_length for k in lengths):
        p = sample(rng, TRAIN_CASES + VALIDATION + HELD_OUT)
        if p is None or p.length not in lengths or len(found[p.length]) >= per_length or shape(p) in seen:
            continue
        seen.add(shape(p))
        found[p.length].append(p)
    return [p for k in lengths for p in found[k]]


def generate(out, steps, workers):
    dev = gen_eval((1001, 10, LENGTHS))
    test = gen_eval((2002, 30, LENGTHS))
    banned = {shape(p) for p in dev + test}
    with Pool(workers) as pool:
        parts = pool.map(gen_train, [(5000 + i, steps // workers, banned) for i in range(workers)])
    rows = [r for part, _ in parts for r in part]
    lengths = sum((c for _, c in parts), Counter())
    out.mkdir(parents=True, exist_ok=True)
    pickle.dump({"dev": dev, "test": test, "practical": practical()}, open(out / "eval.pkl", "wb"))
    pickle.dump(rows, open(out / "train.pkl", "wb"))
    info = {"training_steps": len(rows), "training_problems": sum(lengths.values()),
            "training_lengths": dict(sorted(lengths.items())), "dev": len(dev), "test": len(test)}
    (out / "data.json").write_text(json.dumps(info, indent=1))
    print(info)


def harder(out, workers):
    """Longer problems, added after dev but before any test result was seen. Also overlap checks."""
    with Pool(workers) as pool:
        hard = pool.map_async(gen_eval, [(3003 + k, 15, (k,)) for k in range(9, 13)], chunksize=1).get()
    data = pickle.load(open(out / "eval.pkl", "rb"))
    data["hard"] = [p for part in hard for p in part]
    pickle.dump(data, open(out / "eval.pkl", "wb"))
    print("hard", Counter(p.length for p in data["hard"]))


def shapes(args):
    """Replay gen_train's random stream without features to recover the training program shapes."""
    seed, count, banned = args
    rng, rows, kept = random.Random(seed), 0, set()
    while rows < count:
        p = sample(rng, TRAIN_CASES)
        if p is None or p.length < 1 or shape(p) in banned or (p.length <= 2 and rng.random() < .7):
            continue
        rows += p.length
        kept.add(shape(p))
    return kept


def overlap(out, steps, workers):
    data = pickle.load(open(out / "eval.pkl", "rb"))
    banned = {shape(p) for p in data["dev"] + data["test"]}
    with Pool(workers) as pool:
        trained = set().union(*pool.map(shapes, [(5000 + i, steps // workers, banned) for i in range(workers)]))
    ops = {tuple(op for op, _ in program) for _, program in trained}
    info = {"distinct_training_shapes": len(trained)}
    for split, problems in data.items():
        info[split] = {"problems": len(problems), "exact_shape_in_training": sum(shape(p) in trained for p in problems),
                       "same_operation_sequence_in_training": sum(tuple(o for o, _ in p.program) in ops for p in problems)}
        if split == "practical":
            info[split]["exact_names"] = [p.name for p in problems if shape(p) in trained]
    (out / "overlap.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def collate(rows, blind):
    n = max(len(r[2]) for r in rows)
    b = len(rows)
    reg = np.zeros((b, n, rows[0][0][0].shape[1]), np.float32)
    pair = np.zeros((b, n, n, rows[0][0][1].shape[2]), np.float32)
    glob = np.zeros((b, rows[0][0][2].shape[0]), np.float32)
    mask, path, target = np.zeros((b, n), np.float32), np.zeros((b, n), np.float32), []
    for i, r in enumerate(rows):
        a, k = r[1 if blind else 0], len(r[2])
        reg[i, :k], pair[i, :k, :k], glob[i], mask[i, :k], path[i, :k] = a[0], a[1], a[2], 1, r[2]
        target.append(flat_index(*r[3], n))
    return [torch.from_numpy(x) for x in (reg, pair, glob, mask, path)] + [torch.tensor(target)]


def train_one(args):
    out, name, blind, seed, seconds = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rows = pickle.load(open(out / "train.pkl", "rb"))
    random.Random(0).shuffle(rows)
    held, rows = rows[:3000], rows[3000:]
    rng, model = random.Random(seed), PathModel()
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    begin, steps = time.perf_counter(), 0
    while (t := (time.perf_counter() - begin) / seconds) < 1:
        for g in opt.param_groups:
            g["lr"] = 2e-3 * (1 - t) + 2e-5
        reg, pair, glob, mask, path, y = collate(rng.sample(rows, 128), blind)
        loss = nn_loss(log_probs(model, reg, pair, glob, mask, path), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        steps += 1
    model.eval()
    with torch.no_grad():
        nll = acc = 0
        for i in range(0, len(held), 250):
            reg, pair, glob, mask, path, y = collate(held[i:i + 250], blind)
            lp = log_probs(model, reg, pair, glob, mask, path)
            nll += float(nn_loss(lp, y)) * len(y) / len(held)
            acc += float((lp.argmax(1) == y).float().sum()) / len(held)
    torch.save(model.state_dict(), out / f"{name}.pt")
    return name, {"blind": blind, "seed": seed, "steps": steps, "seconds": seconds,
                  "heldout_step_nll": nll, "heldout_step_top1": acc,
                  "parameters": sum(p.numel() for p in model.parameters())}


def nn_loss(lp, y):
    return torch.nn.functional.nll_loss(lp, y)


def train(out, seconds, workers):
    jobs = [(out, "goal_s0", False, 0, seconds), (out, "goal_s1", False, 1, seconds),
            (out, "goal_s2", False, 2, seconds), (out, "blind_s0", True, 0, seconds)]
    with Pool(workers) as pool:
        info = dict(pool.map(train_one, jobs, chunksize=1))
    (out / "training.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


ARMS = {"plain": dict(order="plain"), "dedup": dict(order="dedup"),
        "distance_1": dict(order="distance", weight=1), "distance_3": dict(order="distance", weight=3),
        "distance_10": dict(order="distance", weight=10),
        "blind_s0": dict(order="policy"), "goal_s0": dict(order="policy"),
        "goal_s1": dict(order="policy"), "goal_s2": dict(order="policy")}


def solve(args):
    out, split, index, problem, arm, seconds = args
    torch.set_num_threads(1)
    options = dict(ARMS[arm])
    if options["order"] == "policy":
        model = PathModel()
        model.load_state_dict(torch.load(out / f"{arm}.pt"))
        policy = options["policy"] = Policy(model, arm.startswith("blind"))
        warm = problem.cases(0, TRAIN_CASES)
        policy(warm.start(), warm.after)  # exclude first-call setup
    a, b = TRAIN_CASES, TRAIN_CASES + VALIDATION
    check = problem.cases(a, b)
    r = search(problem.cases(0, a), check.solved_by, seconds=seconds,
               max_steps=14 if split == "hard" else 10, **options)
    r["held_out"] = bool(r["program"]) and problem.cases(b, b + HELD_OUT).solved_by(r["program"])
    r["tensor_ok"] = tensor_check(problem.cases(b, b + HELD_OUT), r["program"]) if r["program"] else None
    return {"split": split, "problem": index, "name": problem.name, "length": problem.length, "arm": arm, **r}


def tensor_check(problem, program):
    """Assemble the found path as a real VectorProgram; run it on the held-out cases in the kernel."""
    from vectorpro.learning.plan import LearningPlan, OutputWidth
    from vectorpro.learning.registry import program_provenance
    from vectorpro.learning.stateful import StateExample, StateLesson, evaluate
    from vectorpro.machine import HALT, Instr, assemble
    from vectorpro.runtime import VectorRuntime
    runtime = VectorRuntime()
    runtime.provide_host_operations(OPS)
    n = len(problem.kinds)
    code = [Instr(op, refs, f"t{i}") for i, (op, refs) in enumerate(program)]
    code[-1] = Instr(code[-1].op, code[-1].args, code[-1].dest, then=HALT, otherwise=HALT)
    registers = {f"x{i}": "zero" for i in range(n)} | {f"t{i}": "zero" for i in range(len(code))}
    tensors = assemble(code, [f"x{i}" for i in range(n)], registers, code[-1].dest, runtime.registry.key_of)
    exe = runtime.registry.build(LearningPlan("found", "found", n, OutputWidth.SAME),
                                 program_provenance(tensors, "path model experiment"))
    cases = as_examples(problem)
    lesson = StateLesson(problem.kinds, cases, cases)
    return all(evaluate(exe, c, lesson) for c in cases)


def as_examples(problem):
    from vectorpro.learning.stateful import StateExample
    enc = lambda files: {p: t.encode() for p, t in files.items()}
    return [StateExample(tuple(v[c] if k == "path" else v[c].encode().hex()
                               for k, v in zip(problem.kinds, problem.inputs)),
                         enc(problem.before[c][0]), enc(problem.after[c][0]),
                         before_directories=tuple(sorted(problem.before[c][1])),
                         after_directories=tuple(sorted(problem.after[c][1])))
            for c in range(len(problem.before))]


def existing(args):
    """The repository's unmodified learn_stateful on the same problem and the same ten operations."""
    split, index, problem, seconds = args
    torch.set_num_threads(1)
    from vectorpro.learning.stateful import StateLesson
    from vectorpro.runtime import VectorRuntime
    runtime = VectorRuntime()
    runtime.provide_host_operations(OPS)
    cases = as_examples(problem)
    lesson = StateLesson(problem.kinds, cases[:3], cases[3:5], max_steps=10, candidate_budget=10**9,
                         time_budget_seconds=seconds)
    begin = time.perf_counter()
    outcome = runtime.teach("found", state_lesson=lesson)
    last = outcome.history[-1]
    return {"split": split, "problem": index, "name": problem.name, "length": problem.length,
            "arm": "learn_stateful", "program": outcome.status == "learned" or None,
            "candidates": last["candidates"], "seconds": time.perf_counter() - begin}


def evaluate_split(out, split, arms, seconds, workers, tag):
    problems = pickle.load(open(out / "eval.pkl", "rb"))[split]
    jobs = [(out, split, i, p, arm, seconds) for i, p in enumerate(problems) for arm in arms]
    random.Random(3).shuffle(jobs)  # arms share machine load evenly
    with Pool(workers) as pool:
        rows = pool.map(solve, jobs, chunksize=1)
    rows.sort(key=lambda r: (r["problem"], r["arm"]))
    (out / f"{tag}.json").write_text(json.dumps(rows))
    summarize(rows)


def summarize(rows):
    arms = sorted({r["arm"] for r in rows})
    lengths = sorted({r["length"] for r in rows})
    print("arm".ljust(15), *[f"L{k}".rjust(6) for k in lengths], "  total  median_cand  median_s  cand/s bad")
    for arm in arms:
        mine = [r for r in rows if r["arm"] == arm]
        won = [r for r in mine if r["program"]]
        cells = [f"{sum(bool(r['program']) for r in mine if r['length'] == k)}/{sum(r['length'] == k for r in mine)}".rjust(6)
                 for k in lengths]
        med = lambda key: statistics.median(r[key] for r in won) if won else float("nan")
        print(arm.ljust(15), *cells, f"{len(won):4}/{len(mine)}", f"{med('candidates'):10.0f} {med('seconds'):10.3f}",
              f"{sum(r['candidates'] for r in mine) / sum(r['seconds'] for r in mine):9.0f}",
              sum(not r.get("held_out", True) or r.get("tensor_ok") is False for r in won))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["generate", "train", "evaluate", "baseline", "harder", "overlap"])
    ap.add_argument("--out", type=Path, default=Path("results/path_model"))
    ap.add_argument("--steps", type=int, default=160000)
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--tag")
    ap.add_argument("--per-length", type=int, default=3)
    a = ap.parse_args()
    if a.action == "generate":
        generate(a.out, a.steps, a.workers)
    elif a.action == "train":
        train(a.out, a.seconds, a.workers)
    elif a.action == "harder":
        harder(a.out, a.workers)
    elif a.action == "overlap":
        overlap(a.out, a.steps, a.workers)
    elif a.action == "evaluate":
        evaluate_split(a.out, a.split, a.arms, a.seconds, a.workers, a.tag or a.split)
    else:
        problems = pickle.load(open(a.out / "eval.pkl", "rb"))[a.split]
        count, jobs = Counter(), []
        for i, p in enumerate(problems):
            count[p.length] += 1
            if a.split == "practical" or (p.length <= 5 and count[p.length] <= a.per_length):
                jobs.append((a.split, i, p, a.seconds))
        with Pool(a.workers) as pool:
            rows = pool.map(existing, jobs, chunksize=1)
        (a.out / f"existing_{a.split}.json").write_text(json.dumps(rows))
        summarize(rows)
