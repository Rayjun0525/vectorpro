"""Fast immutable simulation of ten existing host operations, plus random A->B problems.

Semantics are checked against MemoryHostContext in tests. Search never runs native I/O.
A register is (kind, values), one value per case. A state holds one filesystem per case.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import random

from vectorpro.host import HOST_TYPES, MemoryHostContext

UNARY = ("file.read", "file.remove", "directory.create", "directory.remove", "directory.list")
BINARY = ("file.write", "file.move", "path.join", "text.concat", "list.append")
OPS = UNARY + BINARY
SIG = {op: HOST_TYPES[op] for op in OPS}


class Invalid(Exception):
    pass


@lru_cache(maxsize=200000)
def normal(name):
    try:
        return MemoryHostContext.normalize(name)
    except ValueError:
        return None


@lru_cache(maxsize=200000)
def parent(path):
    return path.rpartition("/")[0]


def step(op, args, fs):
    """One case. fs = (files dict, frozenset dirs); returns (result or None, fs)."""
    files, dirs = fs
    a = args[0]
    if op == "file.read":
        if a not in files:
            raise Invalid
        return files[a], fs
    if op == "file.write":
        if a in dirs or (parent(a) and parent(a) not in dirs):
            raise Invalid
        return None, ({**files, a: args[1]}, dirs)
    if op == "file.remove":
        if a not in files:
            raise Invalid
        new = dict(files)
        del new[a]
        return None, (new, dirs)
    if op == "file.move":
        b = args[1]
        if a not in files or b in dirs or (parent(b) and parent(b) not in dirs):
            raise Invalid
        new = dict(files)
        new[b] = new.pop(a)
        return None, (new, dirs)
    if op == "directory.create":
        if a in files or a in dirs or (parent(a) and parent(a) not in dirs):
            raise Invalid
        return None, (files, dirs | {a})
    if op == "directory.remove":
        if a not in dirs or any(p.startswith(a + "/") for p in (*files, *dirs)):
            raise Invalid
        return None, (files, dirs - {a})
    if op == "directory.list":
        if a not in dirs:
            raise Invalid
        names = sorted(p.rpartition("/")[2] for p in (*files, *dirs) if parent(p) == a)
        return "".join(n + "\0" for n in names), fs
    b = args[1]
    if op == "path.join":
        child = normal(b)
        if child is None:
            raise Invalid
        return normal(a + "/" + child), fs
    if op == "text.concat":
        return a + b, fs
    if op == "list.append":
        if (a and not a.endswith("\0")) or "\0" in b:
            raise Invalid
        return a + b + "\0", fs
    raise AssertionError(op)


@dataclass
class State:
    regs: tuple      # ((kind, (value per case)), ...)
    fss: tuple       # one filesystem per case
    refs: tuple      # program reference of each register: "x0" or "t2"
    program: tuple = ()  # ((op, (ref, ...)), ...)

    def key(self):
        return (tuple((frozenset(f.items()), d) for f, d in self.fss), frozenset(self.regs))

    def actions(self):
        by = {"path": [], "buffer": []}
        for i, (kind, _) in enumerate(self.regs):
            by[kind].append(i)
        for op in OPS:
            for args in product(*(by[k] for k in SIG[op][0])):
                yield op, args

    def apply(self, op, args):
        results, fss = [], []
        for c, fs in enumerate(self.fss):
            r, fs = step(op, [self.regs[i][1][c] for i in args], fs)
            results.append(r)
            fss.append(fs)
        program = self.program + ((op, tuple(self.refs[i] for i in args)),)
        regs, refs = self.regs, self.refs
        if results[0] is not None:
            regs = regs + ((SIG[op][1], tuple(results)),)
            refs = refs + (f"t{len(self.program)}",)
        return State(regs, tuple(fss), refs, program)


def execute(program, kinds, inputs, fss):
    """Run on columnar inputs. Registers are addressed by reference, so any subset of steps works."""
    state = State(tuple(zip(kinds, inputs)), tuple(fss), tuple(f"x{i}" for i in range(len(kinds))))
    for op, refs in program:
        where = {r: i for i, r in enumerate(state.refs)}
        if any(r not in where for r in refs):
            raise Invalid
        state = state.apply(op, tuple(where[r] for r in refs))
    return state


def drop(program, gone):
    """Remove step indices and renumber t-references; None if a removed result is used."""
    names, out = {}, []
    for i, (op, refs) in enumerate(program):
        if i in gone:
            continue
        new = []
        for r in refs:
            if r[0] == "t":
                if int(r[1:]) in gone:
                    return None
                r = names[r]
            new.append(r)
        names[f"t{i}"] = f"t{len(out)}"
        out.append((op, tuple(new)))
    return tuple(out)


def same(a, b):
    return all(x[0] == y[0] and x[1] == y[1] for x, y in zip(a, b))


def minimize(program, kinds, inputs, fss, goal):
    """Greedy removal of single steps and pairs while every case still reaches the goal."""
    changed = True
    while changed:
        changed = False
        n = len(program)
        sets = [{i} for i in reversed(range(n))] + [{i, j} for i in range(n) for j in range(i + 1, n)]
        for gone in sets:
            shorter = drop(program, gone)
            if shorter is None:
                continue
            try:
                if same(execute(shorter, kinds, inputs, fss).fss, goal):
                    program, changed = shorter, True
                    break
            except Invalid:
                pass
    return program


@dataclass
class Problem:
    kinds: tuple
    inputs: tuple    # per input: tuple over cases
    before: tuple
    after: tuple
    program: tuple   # hidden from every search arm
    name: str = ""

    @property
    def length(self):
        return len(self.program)

    def cases(self, lo, hi):
        return Problem(self.kinds, tuple(v[lo:hi] for v in self.inputs), self.before[lo:hi],
                       self.after[lo:hi], self.program, self.name)

    def start(self):
        return State(tuple(zip(self.kinds, self.inputs)), self.before,
                     tuple(f"x{i}" for i in range(len(self.kinds))))

    def solved_by(self, program):
        try:
            return same(execute(program, self.kinds, self.inputs, self.before).fss, self.after)
        except Invalid:
            return False


def word(rng, lo=3, hi=7):
    return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(lo, hi)))


def scene(rng, n_cases):
    """One structure (roles), different names and contents per case."""
    n_paths, n_bufs = rng.randint(2, 4), rng.randint(0, 2)
    roles = [rng.choice(("file", "file", "dir", "new", "new", "in_file", "in_new")) for _ in range(n_paths)]
    parents = [rng.randrange(n_paths) for _ in roles]
    named = [(rng.random() < .4, rng.randrange(n_paths)) for _ in range(n_bufs)]
    cols, fss = [], []
    for _ in range(n_cases):
        files, dirs, paths, bufs = {}, set(), [], []
        for role in roles:
            paths.append(word(rng))
            if role == "dir":
                dirs.add(paths[-1])
        for i, role in enumerate(roles):
            if role.startswith("in_"):
                p = parents[i]
                if roles[p] in ("dir", "new"):
                    paths[i] = paths[p] + "/" + paths[i]
                else:
                    dirs.add("d" + paths[i])
                    paths[i] = "d" + paths[i] + "/" + paths[i]
                if role == "in_file":
                    dirs.add(parent(paths[i]))
        for i, role in enumerate(roles):
            if role in ("file", "in_file"):
                files[paths[i]] = word(rng).upper()
        for is_name, p in named:
            b = word(rng)
            if is_name and paths[p] in dirs:
                files[paths[p] + "/" + b] = word(rng).upper()
            bufs.append(b)
        files["keep_" + word(rng)] = word(rng).upper()
        cols.append(paths + bufs)
        fss.append((files, frozenset(dirs)))
    kinds = ("path",) * n_paths + ("buffer",) * n_bufs
    return kinds, tuple(zip(*cols)), tuple(fss)


def sample(rng, n_cases):
    """Random walk -> remove unnecessary steps -> (A, B, path)."""
    kinds, inputs, before = scene(rng, n_cases)
    state = State(tuple(zip(kinds, inputs)), before, tuple(f"x{i}" for i in range(len(kinds))))
    for _ in range(rng.randint(2, 18)):
        choices = {}
        for op, args in state.actions():
            choices.setdefault(op, []).append(args)
        for _ in range(8):
            op = rng.choice(list(choices))
            try:
                new = state.apply(op, rng.choice(choices[op]))
            except Invalid:
                continue
            if op in ("file.read", "directory.list", "path.join", "text.concat", "list.append") \
                    and new.regs[-1] in state.regs:
                continue
            if len(new.regs) <= 14 and max(len(v) for _, vs in new.regs for v in vs) < 200:
                state = new
                break
    if same(before, state.fss):
        return None
    program = minimize(state.program, kinds, inputs, before, state.fss)
    return Problem(kinds, inputs, before, state.fss, program)


# Everyday tasks, fixed before training/evaluation. They are written as reference programs only
# to generate the final states; no search arm sees the program and none is in the training set.
def practical(n_cases=8, seed=77):
    rng = random.Random(seed)
    W = lambda: word(rng)
    T = lambda: word(rng).upper()

    def make(name, kinds, builder, program):
        cols, fss = [], []
        for _ in range(n_cases):
            args, files, dirs = builder()
            cols.append(args)
            fss.append(({**files, "keep_" + W(): T()}, frozenset(dirs)))
        inputs = tuple(zip(*cols))
        after = execute(program, kinds, inputs, fss).fss
        return Problem(kinds, inputs, tuple(fss), after, program, name)

    P, B = "path", "buffer"

    def two_files():
        a, b = W(), W()
        return [a, b], {a: T(), b: T()}, []

    def file_new(n=1):
        a = W()
        return [a] + [W() for _ in range(n)], {a: T()}, []

    def swap():
        (a, b), f, d = two_files()
        return [a, b, W()], f, d

    def merge():
        (a, b), f, d = two_files()
        return [a, b, W()], f, d

    def dir_file():
        a, d = W(), W()
        return [a, d, W()], {a: T()}, [d]

    def new_dir_file():
        a = W()
        return [a, W(), W()], {a: T()}, []

    def in_dir():
        d, n, m = W(), W(), W()
        return [d, n, m], {f"{d}/{n}": T()}, [d]

    def two_dirs():
        d, e, n = W(), W(), W()
        return [d, e, n], {f"{d}/{n}": T()}, [d, e]

    def rename_dir():
        d, n = W(), W()
        return [d, W(), n], {f"{d}/{n}": T()}, [d]

    def listing():
        d = W()
        return [d, W()], {f"{d}/{W()}": T(), f"{d}/{W()}": T()}, [d]

    def archive():
        a, b = W(), W()
        return [a, b, W(), W(), W()], {a: T(), b: T()}, []

    return [
        make("copy", (P, P), file_new, (("file.read", ("x0",)), ("file.write", ("x1", "t0")))),
        make("merge two files into new", (P, P, P), merge, (
            ("file.read", ("x0",)), ("file.read", ("x1",)), ("text.concat", ("t0", "t1")), ("file.write", ("x2", "t2")))),
        make("merge then delete sources", (P, P, P), merge, (
            ("file.read", ("x0",)), ("file.read", ("x1",)), ("text.concat", ("t0", "t1")), ("file.write", ("x2", "t2")),
            ("file.remove", ("x0",)), ("file.remove", ("x1",)))),
        make("swap via temporary path", (P, P, P), swap, (
            ("file.move", ("x0", "x2")), ("file.move", ("x1", "x0")), ("file.move", ("x2", "x1")))),
        make("move file into directory under name", (P, P, B), dir_file, (
            ("path.join", ("x1", "x2")), ("file.move", ("x0", "t0")))),
        make("copy file into new directory", (P, P, B), new_dir_file, (
            ("directory.create", ("x1",)), ("path.join", ("x1", "x2")), ("file.read", ("x0",)),
            ("file.write", ("t1", "t2")))),
        make("rename inside directory", (P, B, B), in_dir, (
            ("path.join", ("x0", "x1")), ("path.join", ("x0", "x2")), ("file.move", ("t0", "t1")))),
        make("copy between directories", (P, P, B), two_dirs, (
            ("path.join", ("x0", "x2")), ("path.join", ("x1", "x2")), ("file.read", ("t0",)),
            ("file.write", ("t1", "t2")))),
        make("rename directory holding one file", (P, P, B), rename_dir, (
            ("directory.create", ("x1",)), ("path.join", ("x0", "x2")), ("path.join", ("x1", "x2")),
            ("file.move", ("t1", "t2")), ("directory.remove", ("x0",)))),
        make("write directory index", (P, P), listing, (
            ("directory.list", ("x0",)), ("file.write", ("x1", "t0")))),
        make("append second file to first", (P, P), two_files, (
            ("file.read", ("x0",)), ("file.read", ("x1",)), ("text.concat", ("t0", "t1")), ("file.write", ("x0", "t2")))),
        make("archive two files in new directory", (P, P, P, B, B), archive, (
            ("directory.create", ("x2",)), ("path.join", ("x2", "x3")), ("path.join", ("x2", "x4")),
            ("file.move", ("x0", "t1")), ("file.move", ("x1", "t2")))),
        make("back up both files then merge into first", (P, P, P, B, B), archive, (
            ("directory.create", ("x2",)), ("path.join", ("x2", "x3")), ("path.join", ("x2", "x4")),
            ("file.read", ("x0",)), ("file.read", ("x1",)), ("text.concat", ("t3", "t4")),
            ("file.move", ("x0", "t1")), ("file.move", ("x1", "t2")), ("file.write", ("x0", "t5")))),
    ]
