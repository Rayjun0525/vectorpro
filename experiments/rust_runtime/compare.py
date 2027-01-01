"""Same stored programs on three executors: PyTorch kernel, pure-Python port, Rust port."""
import argparse
import json
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns as now

os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch

from vectorpro.host import HostContext
from vectorpro.learning import Registry
from vectorpro.runtime import VectorRuntime

HERE = Path(__file__).parent
RUST = HERE / "target/release/vectorpro-rs"


class Plain:
    """Index-based interpreter in pure Python: the Rust algorithm without Rust or tensors."""
    def __init__(self, registry):
        self.caps = {}
        for c in registry:
            p = c.provenance
            if p["kind"] == "unit":
                i, s, o = p["signature"]
                pack = lambda b: sum(int(v) << k for k, v in enumerate(b))
                schema = p["schema"]
                is_map = schema["kind"] == "map"
                self.caps[c.name] = ("unit", i, s, o, [(pack(r[:o]), pack(r[o:])) for r in p["table"]],
                                     is_map or schema["direction"] == "lsb_first",
                                     0 if is_map else pack(schema["initial_state"]), not is_map and schema["emit_final_state"])
            elif p["kind"] == "host":
                self.caps[c.name] = ("host", p["operation"])
            else:
                t, n = c.executable.program, c.executable.program.n_registers
                steps = []
                for s in range(t.n_steps):
                    op = registry.name_of(t.keys[s]) if t.calls[s] > .5 else None
                    dest, test = int(t.writes[s].argmax()), int(t.cond[s].argmax())
                    steps.append((op, [int(t.reads[s, k].argmax()) for k in range(registry.get(op).plan.arity)] if op else [],
                                  dest if dest < n else None, test if test < n else None,
                                  int(t.next_true[s].argmax()), int(t.next_false[s].argmax())))
                self.caps[c.name] = ("program", steps, t.inputs.argmax(1).tolist(), t.init.argmax(1).tolist(),
                                     int(t.output.argmax()), t.extra_bits, p.get("execution_budget"))

    def call(self, name, x, w, host=None):
        cap = self.caps[name]
        if cap[0] == "unit":
            _, n_in, _, n_out, table, lsb, state, emit = cap
            out = 0
            for i in range(w) if lsb else range(w - 1, -1, -1):
                index = state << n_in
                for a, v in enumerate(x):
                    index |= (v >> i & 1) << a
                y, state = table[index]
                out |= y << i * n_out
            return out | state << w * n_out if emit else out
        if cap[0] == "host":
            return host.invoke(cap[1], tuple(x), w)
        _, steps, inputs, init, output, extra, budget = cap
        rw = w + extra
        mask = (1 << rw) - 1
        regs = [(0, 1, 1 << rw - 1, mask)[c] for c in init]
        for r, v in zip(inputs, x):
            regs[r] = v
        pc, left = 0, budget or 16 * len(steps) * (rw + 2)
        while pc < len(steps):
            if not left:
                raise RuntimeError("did not halt")
            left -= 1
            op, args, dest, test, yes, no = steps[pc]
            if op:
                v = self.call(op, [regs[a] for a in args], rw, host) & mask
                if dest is not None:
                    regs[dest] = v
            pc = yes if test is None or regs[test] else no
        return regs[output] & (1 << w) - 1


def rust(registry_path, jobs, work):
    (work / "jobs.json").write_text(json.dumps(jobs))
    return json.loads(subprocess.run([RUST, "bench", registry_path, work / "jobs.json"],
                                     check=True, capture_output=True, text=True).stdout)["jobs"]


def timed(f, repeats):
    ns = []
    for _ in range(repeats):
        t = now()
        out = f()
        ns.append(now() - t)
    return out, statistics.median(ns)


def job(name, rows, w, repeats=1):
    return {"name": name, "width": w, "rows": [[str(v) for v in r] for r in rows], "repeats": repeats}


def truth(name, a, b, w):
    m = (1 << w) - 1
    return {"add": a + b, "mul": a * b & m, "div": a // b if b else m, "mod": a % b if b else a}[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/rust_runtime/comparison.json"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    work = Path(tempfile.mkdtemp())
    rng = random.Random(20270101)
    path = Path("results/four_ops_registry_20261004.json")
    registry = Registry.load(path)
    plain = Plain(registry)
    names = ("add", "mul", "div", "mod")
    report = {"environment": {"cpu": platform.processor() or platform.machine(), "python": platform.python_version(),
                              "torch": torch.__version__, "torch_threads": 1}, "equality": {}, "arithmetic": {}, "copy": {}}

    # 1. Equality: every stored function, exhaustive at 6 bits and random at 32/63 bits.
    checks = []
    for c in registry:
        n = c.plan.arity
        small = [(x,) for x in range(64)] if n == 1 else [(x, y) for x in range(64) for y in range(64)]
        checks.append((c.name, small, 6))
        for w in (32, 63):
            checks.append((c.name, [tuple(rng.getrandbits(rng.choice((w, w // 2, 3))) for _ in range(n)) for _ in range(200)], w))
    results = rust(path, [job(*c) for c in checks], work)
    compared = wrong = 0
    for (name, rows, w), r in zip(checks, results):
        expected, actual = registry.run(name, rows, w), [int(v) for v in r["out"]]
        port = [plain.call(name, list(x), w) for x in rows[:200]]
        compared += len(rows)
        wrong += sum(x != y for x, y in zip(expected, actual)) + sum(x != y for x, y in zip(expected, port))
        if name in names:
            wrong += sum(v != truth(name, *x, w) for v, x in zip(actual, rows))
    report["equality"] = {"functions": len(registry), "cases": compared, "mismatches": wrong}

    # 2. Arithmetic speed at 32 bits: one call at a time and a batch of 1024.
    rows = [(rng.getrandbits(32), rng.getrandbits(rng.choice((32, 16, 8))) | 1) for _ in range(1024)]
    for name in names:
        rust_one, rust_many = rust(path, [job(name, rows[:20], 32, 201), job(name, rows, 32, 21)], work)
        _, t1 = timed(lambda: [registry.run(name, [r], 32) for r in rows[:20]], 5)
        _, t2 = timed(lambda: registry.run(name, rows, 32), 5)
        _, p1 = timed(lambda: [plain.call(name, r, 32) for r in rows[:20]], 21)
        report["arithmetic"][name] = {
            "single_ns": {"torch": t1 / 20, "python": p1 / 20, "rust": statistics.median(rust_one["ns"]) / 20},
            "batch1024_ns_per_item": {"torch": t2 / 1024, "rust": statistics.median(rust_many["ns"]) / 1024}}

    # 3. Learned directory-create + read + write on real files.
    copy_program = Path("results/agent_cost_final/program.pt")
    runtime = VectorRuntime.load(copy_program)
    copy_json = work / "copy.json"
    runtime.registry.save(copy_json)
    plain = Plain(runtime.registry)
    paths = ["folder", "source", "folder/result"]

    def make(mode, size, i):
        root = work / f"{mode}-{size}-{i}"
        root.mkdir()
        (root / "source").write_bytes(random.Random(size).randbytes(size))
        return root

    def good(root, size):
        want = random.Random(size).randbytes(size)
        files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        return files == {"source": want, "folder/result": want}

    def with_host(root, f):
        host = HostContext(root)
        x = tuple(host.put(p.encode()) for p in paths)
        with host.activate():
            return f(x, host)

    def macro(root):
        (root / "folder").mkdir()
        (root / "folder/result").write_bytes((root / "source").read_bytes())

    runs = {"torch": lambda root: with_host(root, lambda x, h: runtime.registry.run("make_copy", [x], 16)),
            "python": lambda root: with_host(root, lambda x, h: plain.call("make_copy", x, 16, h)),
            "handwritten_python": macro}
    for size in (256, 4096, 65535):
        cell, ok = {}, True
        roots = {m: [make(m, size, i) for i in range(100)] for m in (*runs, "rust")}
        for mode, f in runs.items():
            ns = []
            for root in roots[mode]:
                t = now()
                f(root)
                ns.append(now() - t)
            cell[mode] = statistics.median(ns)
        r = rust(copy_json, [{"name": "make_copy", "roots": [str(x) for x in roots["rust"]], "paths": paths}], work)[0]
        cell["rust"] = statistics.median(r["ns"])
        ok = all(v == size for v in r["out"]) and all(good(root, size) for rs in roots.values() for root in rs)
        report["copy"][size] = {"median_ns": cell, "all_states_correct": ok}

    # Failure parity: existing directory, missing source, escape, symlink escape. No extra files.
    failures = {}
    for label in ("existing directory", "missing source", "parent escape", "symlink escape"):
        states = []
        for mode in ("torch", "rust"):
            root, p = make(label, mode == "rust", 0), list(paths)
            if label == "existing directory":
                (root / "folder").mkdir()
            elif label == "missing source":
                p[1] = "absent"
            elif label == "parent escape":
                p[1] = "../jobs.json"
            else:
                (root / "link").symlink_to(work)
                p[1] = "link/jobs.json"
            if mode == "torch":
                host = HostContext(root)
                x = tuple(host.put(v.encode()) for v in p)
                try:
                    with host.activate():
                        runtime.registry.run("make_copy", [x], 16)
                    failed = False
                except (OSError, ValueError):
                    failed = True
            else:
                failed = "error" in str(rust(copy_json, [{"name": "make_copy", "roots": [str(root)], "paths": p}], work)[0]["out"])
            states.append((failed, sorted(q.relative_to(root).as_posix() for q in root.rglob("*"))))
        failures[label] = states[0] == states[1] and states[0][0]
    report["copy_failure_parity"] = failures

    # 4. Whole process: start, load the program, copy one 4096-byte file, exit.
    script = ("import sys;from vectorpro.runtime import VectorRuntime;from vectorpro.host import HostContext;"
              "h=HostContext(sys.argv[2]);r=VectorRuntime.load(sys.argv[1],host=h);"
              "x=tuple(h.put(p.encode()) for p in sys.argv[3:]);r.request('make_copy',[x],16)")
    process = {"torch": [], "rust": []}
    for i in range(7):
        for mode in process:
            root = make("process_" + mode, 4096, i)
            command = ([sys.executable, "-c", script, copy_json.with_suffix(".pt"), root, *paths] if mode == "torch"
                       else [RUST, "paths", copy_json, "make_copy", root, *paths])
            if mode == "torch" and i == 0:
                shutil.copy(copy_program, copy_json.with_suffix(".pt"))
            t = now()
            subprocess.run(command, check=True, capture_output=True)
            process[mode].append(now() - t)
            assert good(root, 4096)
    report["whole_process_ns"] = {k: statistics.median(v) for k, v in process.items()}
    report["rust_binary_bytes"] = RUST.stat().st_size
    shutil.rmtree(work)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
