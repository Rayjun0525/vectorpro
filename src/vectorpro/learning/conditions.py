"""Infer a guard from examples: an OR of AND rules whose literals may be negated.

For one instruction sequence and one skippable region, every training case says whether the
region must run, must be skipped, or does not matter. The simplest rules consistent with those
labels are proposed; the caller still executes each proposal on training and validation cases.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations, product

from vectorpro.host import READ_ONLY
from vectorpro.machine import HALT, Instr

MAX_LITERALS, MAX_CLAUSES = 3, 3
MAX_RULES, MAX_TERMS, MAX_ATOMS = 64, 60, 200


def find_rules(atoms, run, skip, new_calls):
    """Yield rules, simplest first. ``atoms``: (truth bit mask over cases, calls it needs).

    ``run`` and ``skip`` are disjoint case masks. A rule is a tuple of clauses (OR); a clause is a
    tuple of (atom index, wanted truth) literals (AND).
    """
    everything = run | skip
    literals = []
    for i, (truth, _) in enumerate(atoms):
        for wanted in (True, False):
            mask = truth if wanted else everything & ~truth
            if mask & run and (skip & ~mask or not skip):
                literals.append((i, wanted, mask))

    def cost(rule):
        used = {i for clause in rule for i, _ in clause}
        return sum(map(len, rule)) + len(rule) + sum(atoms[i][1] for i in used), sum(atoms[i][1] for i in used)

    terms = []
    for size in range(1, MAX_LITERALS + 1):
        for chosen in combinations(literals, size):
            if len({i for i, _, _ in chosen}) < size:
                continue
            masks = [m for _, _, m in chosen]
            mask = everything
            for m in masks:
                mask &= m
            if mask & skip or not mask & run:
                continue
            # A literal that excludes nothing new only makes the rule narrower.
            if size > 1 and any(not _all(masks[:k] + masks[k + 1:], everything) & skip for k in range(size)):
                continue
            terms.append((tuple((i, w) for i, w, _ in chosen), mask & run))
    found = [(t,) for t, covered in terms if covered == run]
    partial = sorted((t for t in terms if t[1] != run), key=lambda t: cost((t[0],)))[:MAX_TERMS]
    for count in range(2, MAX_CLAUSES + 1):
        for chosen in combinations(partial, count):
            covers = [c for _, c in chosen]
            if _any(covers) == run and all(_any(covers[:k] + covers[k + 1:]) != run for k in range(count)):
                found.append(tuple(t for t, _ in chosen))
    ranked = sorted((cost(rule), n) for n, rule in enumerate(found))
    chosen = [found[n] for (_, calls), n in ranked if calls <= new_calls]
    yield from chosen[:MAX_RULES]


def _all(masks, everything):
    for m in masks:
        everything &= m
    return everything


def _any(masks):
    result = 0
    for m in masks:
        result |= m
    return result


def rule_candidates(registry, operations, instructions, types, output, cases, solved, new_calls, simulate, succeeded, cancelled):
    """Yield guarded variants of ``instructions`` whose rule explains every training case.

    ``types`` are the register types before the sequence; ``solved`` says which cases the whole
    sequence already satisfies. At most ``new_calls`` read-only checks are added before the guard.
    """
    if not any(solved):
        return
    size, available = len(instructions), dict(types)
    constants = {"zero", "one"}
    for start in range(size):
        for end in range(start, size):
            run = skip = 0
            rest = instructions[:start] + instructions[end + 1:]
            for c, case in enumerate(cases):
                if cancelled():
                    return
                state = simulate(rest, case)
                skippable = state is not None and succeeded(*state, output, case)
                if not skippable and not solved[c]:
                    break  # neither running nor skipping reaches this goal
                if not skippable:
                    run |= 1 << c
                elif not solved[c]:
                    skip |= 1 << c
            else:
                # Without a skipped case the examples show no condition; try only given values.
                simple = not skip
                if run:
                    atoms = _atoms(registry, operations, instructions[:start], available, constants, cases,
                                   0 if simple else new_calls, simulate, cancelled)
                    masks = [(mask, calls) for _, mask, calls in atoms]
                    for rule in find_rules(masks, run, skip, new_calls):
                        if not simple or sum(map(len, rule)) == 1:
                            yield _guarded(instructions, start, end, rule, atoms)
        available[instructions[start].dest] = _result_type(operations, instructions[start].op)


def _result_type(operations, name):
    return next(result for op, (_, result) in operations if op == name)


def _atoms(registry, operations, prefix, available, constants, cases, new_calls, simulate, cancelled):
    """Truth of each value register and, if allowed, of each read-only check. Cases are bits."""
    states = [simulate(prefix, case) for case in cases]
    if any(s is None for s in states):
        return []
    atoms = [(name, sum(bool(values[name]) << c for c, (_, values) in enumerate(states)), 0)
             for name, kind in available.items() if kind == "value" and name not in constants]
    if not new_calls or any(case.operations is not None for case in cases):
        return atoms  # a demonstrated trace fixes the calls
    done = {(ins.op, ins.args) for ins in prefix}
    for op, (arguments, result) in operations:
        if result != "value" or not read_only(registry, op):
            continue
        for args in product(*([r for r, t in available.items() if t == kind] for kind in arguments)):
            if set(args) <= constants or (op, args) in done:
                continue
            if cancelled() or len(atoms) >= MAX_ATOMS:
                return atoms
            mask = 0
            for c, (context, values) in enumerate(states):
                value = simulate.call(op, tuple(values[a] for a in args), context)
                if value is None:
                    break  # a check that fails on an example cannot run before the guard
                mask |= bool(value) << c
            else:
                atoms.append((Instr(op, args), mask, 1))
    return atoms


def read_only(registry, name):
    from vectorpro.contracts import _closure, _operations
    cap = registry.get(name)
    return not cap.executable.effects or set(_operations(_closure(registry, name))) <= READ_ONLY


def _guarded(instructions, start, end, rule, atoms):
    names, checks = {}, []
    for i in sorted({i for clause in rule for i, _ in clause}):
        atom = atoms[i][0]
        if isinstance(atom, str):
            names[i] = atom
        else:
            names[i] = f"p{len(checks)}"
            checks.append(replace(atom, dest=names[i]))
    body, after = f"s{start}", f"s{end + 1}" if end + 1 < len(instructions) else HALT
    if len(rule) == 1 and len(rule[0]) == 1:
        (i, wanted), = rule[0]
        guard, control = Instr(test=names[i], then=body if wanted else after, otherwise=after if wanted else body), "branch"
    else:
        rules = tuple(tuple((names[i], wanted) for i, wanted in clause) for clause in rule)
        guard, control = Instr(rules=rules, then=body, otherwise=after), "rule"
    labeled = [replace(ins, label=f"s{i}") for i, ins in enumerate(instructions)]
    text = {names[i]: names[i] if isinstance(atoms[i][0], str) else f"{atoms[i][0].op}({', '.join(atoms[i][0].args)})" for i in names}
    condition = [[("" if wanted else "not ") + text[names[i]] for i, wanted in clause] for clause in rule]
    return (*labeled[:start], *checks, guard, *labeled[start:]), control, condition
