"""One search engine; arms differ only in the order in which candidates are executed.

A candidate = one executed extension of a partial program on all training cases.
"""
from __future__ import annotations

from collections import deque
from heapq import heappop, heappush
from time import perf_counter

from dsl import Invalid, same


def distance(state, goal):
    """Hand-written, unlearned: mean number of filesystem entries that differ from the goal."""
    total = 0
    for (cf, cd), (gf, gd) in zip(state.fss, goal):
        total += sum(cf.get(p) != t for p, t in gf.items()) + sum(p not in gf for p in cf) + len(cd ^ gd)
    return total / len(goal)


def search(train, accept, order, seconds, max_steps=10, policy=None, weight=None, candidates=None):
    """order: plain | dedup | distance | policy. Returns program, candidates, seconds, rejected, reason."""
    goal, start, begin = train.after, train.start(), perf_counter()
    seen = {start.key()}
    tried = rejected = serial = 0
    queue = deque() if order in ("plain", "dedup") else []

    def expand(state, cost):
        nonlocal serial
        if len(state.program) >= max_steps:
            return
        if order in ("plain", "dedup"):
            queue.append(state)
        elif order == "distance":
            heappush(queue, (cost, serial, state))
            serial += 1
        else:
            for lp, op, args in policy(state, goal):
                heappush(queue, (cost - lp, serial, state, op, args))
                serial += 1

    def done(program, reason):
        return {"program": program, "candidates": tried, "seconds": perf_counter() - begin,
                "rejected_by_validation": rejected, "reason": reason}

    expand(start, 0.0)
    while queue:
        if order == "policy":
            cost, _, state, op, args = heappop(queue)
            batch = ((op, args),)
        elif order == "distance":
            cost, _, state = heappop(queue)
            batch = state.actions()
        else:
            state, cost = queue.popleft(), 0.0
            batch = state.actions()
        for op, args in batch:
            if perf_counter() - begin > seconds:
                return done(None, "time")
            if candidates is not None and tried >= candidates:
                return done(None, "candidates")
            tried += 1
            try:
                new = state.apply(op, args)
            except Invalid:
                continue  # every arm prunes failing prefixes (learn_stateful does not)
            if same(new.fss, goal):
                if accept(new.program):
                    return done(new.program, "solved")
                rejected += 1
            if order != "plain":
                key = new.key()
                if key in seen:
                    continue
                seen.add(key)
            expand(new, cost if order == "policy" else
                   len(new.program) + weight * distance(new, goal) if order == "distance" else 0.0)
    return done(None, "exhausted")
