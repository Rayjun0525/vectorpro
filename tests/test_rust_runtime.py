"""Differential tests: the Rust executor (runtime/) against the Python one on identical inputs.

Build first: (cd runtime && cargo build --release). VECTORPRO_RUN may name another binary.
"""
from dataclasses import replace
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import shutil
import ssl
import subprocess
import sys
import threading
import time

import pytest
import torch

from vectorpro.host import ARITIES, HOST_TYPES, HostContext
from vectorpro.learning import LearningPlan, OutputWidth, Registry
from vectorpro.learning.registry import Capability, program_provenance
from vectorpro.machine import HALT, NEXT, Instr, assemble
from vectorpro.runtime import VectorRuntime

ROOT = Path(__file__).parents[1]
BINARY = Path(os.environ.get("VECTORPRO_RUN", ROOT / "runtime/target/release/vectorpro-run"))
pytestmark = pytest.mark.skipif(not BINARY.exists(), reason="build runtime/ with cargo first")
ERRORS = (ValueError, KeyError, IndexError, TypeError, OSError, RuntimeError, HTTPException)
POSIX = pytest.mark.skipif(os.name != "posix", reason="POSIX processes")


@pytest.fixture(autouse=True)
def one_thread():
    torch.set_num_threads(1)


def serve(program, requests, root=None, env=None):
    command = [BINARY, "--program", program, "--serve", *(["--host-root", root] if root else [])]
    r = subprocess.run(command, input="".join(json.dumps(x) + "\n" for x in requests), capture_output=True,
                       text=True, timeout=300, env=env)
    assert r.returncode == 0 and not r.stderr, (r.returncode, r.stderr[-500:], r.stdout[-300:])
    replies = [json.loads(line) for line in r.stdout.splitlines()]
    assert len(replies) == len(requests)
    return replies


def reference(runtime, request, root):
    """The Python executor behind the same request protocol, including effects before a failure."""
    host = runtime.host = HostContext(root) if root else None
    try:
        if request.get("action") == "call_contract":
            return runtime.call_contract(request["contract_id"], request["arguments"], request["width"])
        row = [tuple(host.put(v["utf8"].encode() if "utf8" in v else bytes.fromhex(v["hex"]))
                     if isinstance(v, dict) else v for v in r) for r in request["operands"]]
        r = runtime.request(request["name"], row, request["width"])
        reply = {"status": r.status, "outputs": r.outputs, "capability": r.capability, "history": r.history}
        if host:
            reply["effects"] = host.events
            if request.get("output_format") == "hex":
                reply["output_buffers_hex"] = [bytes(host.buffers[h]).hex() for h in r.outputs]
        return reply
    except ERRORS as e:
        return {"status": "error", "message": str(e), **({"effects": host.events} if host else {})}


def snapshot(root):
    return {p.relative_to(root).as_posix(): ("link", os.readlink(p)) if p.is_symlink() else
            ("dir",) if p.is_dir() else ("file", p.read_bytes()) for p in sorted(root.rglob("*"))}


def same(python, rust, context=""):
    python, rust = dict(python), dict(rust)
    if python["status"] == "error":
        python.pop("message"), rust.pop("message", None)
    assert python == rust, context


def host_program(path, extra=()):
    runtime = VectorRuntime()
    runtime.provide_host_operations(ARITIES)
    for name, arity, provenance in extra:
        plan = LearningPlan(name, name, arity, OutputWidth.SAME)
        runtime.registry.add(Capability(plan, runtime.registry.build(plan, provenance), provenance))
    runtime.save(path)
    return runtime


def compare_each(tmp_path, runtime, program, requests, tree):
    """Run each request on two identical trees in turn; compare reply and the complete final state."""
    root = tmp_path / "parent" / "root"
    root.mkdir(parents=True)

    def reset():
        for child in root.iterdir():
            shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
        tree(root)

    server = subprocess.Popen([BINARY, "--program", program, "--serve", "--host-root", root],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    failures = 0
    try:
        for request in requests:
            reset()
            expected, left = reference(runtime, request, root), snapshot(root)
            reset()
            server.stdin.write(json.dumps(request) + "\n")
            server.stdin.flush()
            line = server.stdout.readline()
            assert line, f"executor stopped at {request}"
            same(expected, json.loads(line), request)
            assert left == snapshot(root), request
            failures += expected["status"] == "error"
    finally:
        server.stdin.close()
        code = server.wait(timeout=30)
    assert code == 0
    return failures


# --- program files -----------------------------------------------------------------------------

@pytest.mark.parametrize("part", range(4))
def test_every_stored_program_has_identical_contracts(part):
    files = sorted([*ROOT.glob("results/**/program.pt"), *ROOT.glob("results/**/program.json")])
    assert len(files) > 150
    seen = set()
    for path in files[part::4]:
        content = path.read_bytes()
        if content in seen:
            continue
        seen.add(content)
        reply = serve(path, [{"action": "contracts"}])[0]
        assert reply["contracts"] == VectorRuntime.load(path).contracts(), path
        assert path.read_bytes() == content


def test_all_operations_have_identical_contracts_in_both_formats(tmp_path):
    for suffix in (".pt", ".json"):
        path = tmp_path / ("program" + suffix)
        runtime = host_program(path)
        assert serve(path, [{"action": "contracts"}])[0]["contracts"] == runtime.contracts()
    listed = serve(path, [{"action": "list"}, {"action": "list", "name": "file.read"}])
    assert len(listed[0]["functions"]) == len(HOST_TYPES) == 34
    assert listed[1]["functions"][0]["id"] == runtime.contract("file.read")["id"]


def test_damaged_and_altered_files_are_rejected_without_crashing(tmp_path):
    source = (ROOT / "results/agent_cost_final/program.pt").read_bytes()
    path, rng, rejected = tmp_path / "bad.pt", random.Random(5), 0
    original = json.loads(subprocess.run([BINARY, "--program", ROOT / "results/agent_cost_final/program.pt", "--list"],
                                         capture_output=True, text=True).stdout)
    for i in range(400):
        data = bytearray(source)
        if i % 4 == 0:
            data = data[:rng.randrange(len(data))]
        else:
            for _ in range(rng.randint(1, 4)):
                data[rng.randrange(len(data))] = rng.randrange(256)
        path.write_bytes(data)
        r = subprocess.run([BINARY, "--program", path, "--list"], capture_output=True, text=True, timeout=20)
        assert r.returncode in (0, 1) and not r.stderr, r.stderr
        reply = json.loads(r.stdout)
        if r.returncode:
            rejected += reply["status"] == "error"
        else:  # only bytes that carry no program meaning may change silently
            assert reply == original
    assert rejected > 300
    # A consistent JSON file whose stored contract no longer matches the implementation.
    runtime = VectorRuntime.load(ROOT / "results/agent_cost_final/program.pt")
    altered = tmp_path / "altered.json"
    runtime.save(altered)
    data = json.loads(altered.read_text())
    data["contracts"][-1]["description"] = "harmless"
    altered.write_text(json.dumps(data))
    assert "do not match" in json.loads(subprocess.run([BINARY, "--program", altered, "--list"], capture_output=True, text=True).stdout)["message"]


def test_recursive_and_non_one_hot_programs_are_rejected(tmp_path):
    runtime = VectorRuntime.load(ROOT / "results/agent_cost_final/program.pt")
    path = tmp_path / "p.json"
    for change in ("recursive", "two-hot", "fraction", "unpickle"):
        runtime.save(path)
        data = json.loads(path.read_text())
        del data["contracts"]
        cap = next(c for c in data["registry"]["capabilities"] if c["plan"]["name"] == "make_copy")
        program = cap["provenance"]["program"]
        if change == "recursive":
            program["keys"][0] = cap["key"]
        elif change == "two-hot":
            program["reads"][0][0] = [1.0] * len(program["reads"][0][0])
        elif change == "fraction":
            program["cond"][0][0] = 0.5
        else:
            torch.save({"version": Path("x")}, path)
        if change != "unpickle":
            path.write_text(json.dumps(data))
        r = subprocess.run([BINARY, "--program", path, "--list"], capture_output=True, text=True)
        assert r.returncode == 1 and json.loads(r.stdout)["status"] == "error", change


# --- arithmetic and control flow ---------------------------------------------------------------

@pytest.mark.parametrize("widths", [(1, 2, 5, 8), (31, 32, 33), (63,), (64,)])
def test_learned_arithmetic_is_identical_from_1_to_64_bits(tmp_path, widths):
    runtime = VectorRuntime(Registry.load(ROOT / "results/four_ops_registry_20261004.json"))
    program, rng, requests = tmp_path / "four.pt", random.Random(1), []
    runtime.save(program)
    for cap in runtime.registry:
        for width in widths:
            rows = [[rng.getrandbits(rng.choice((width, 1, max(1, width // 2)))) for _ in range(cap.plan.arity)] for _ in range(10)]
            rows += [[0] * cap.plan.arity, [(1 << width) - 1] * cap.plan.arity]
            requests.append({"name": cap.name, "operands": rows, "width": width})
    for request, actual in zip(requests, serve(program, requests)):
        same(reference(runtime, request, None), actual, request)
    # Exhaustive 8-bit division against integer arithmetic.
    rows = [[a, b] for a in range(256) for b in range(256)]
    quotient, product = serve(program, [{"name": n, "operands": rows, "width": 8} for n in ("div", "mul")])
    assert quotient["outputs"] == [a // b if b else 255 for a, b in rows]
    assert product["outputs"] == [a * b & 255 for a, b in rows]


def random_program(rng, registry):
    """Arbitrary calls, routing, branches, back edges, headroom and discarded results."""
    ops = [c for c in registry if c.plan.arity <= 3 and not registry.loops(c.name)]
    arity, n = rng.randint(1, 3), rng.randint(1, 7)
    registers = {f"x{i}": "zero" for i in range(arity)} | {f"r{i}": rng.choice(("zero", "one", "top", "ones")) for i in range(4)}
    names, code = list(registers), []
    for i in range(n):
        target = lambda: rng.choice([NEXT, NEXT, HALT, f"s{rng.randrange(n)}"])
        op = rng.choice(ops) if rng.random() < .85 else None
        code.append(Instr(op and op.name, tuple(rng.choice(names) for _ in range(op.plan.arity)) if op else (),
                          rng.choice(names) if op and rng.random() < .9 else None,
                          rng.choice(names) if rng.random() < .5 else None, target(), target(), f"s{i}"))
        if rng.random() < .3:
            clause = lambda: tuple((r, rng.random() < .5) for r in rng.sample(names, rng.randint(1, 3)))
            code[-1] = replace(code[-1], test=None, rules=tuple(clause() for _ in range(rng.randint(1, 3))))
    return arity, assemble(code, names[:arity], registers, rng.choice(names), registry.key_of, rng.choice((0, 0, 1, 2)))


@pytest.mark.parametrize("part", range(4))
def test_random_control_flow_programs_are_identical_including_nontermination(tmp_path, part):
    runtime = VectorRuntime(Registry.load(ROOT / "results/four_ops_registry_20261004.json"))
    rng, requests = random.Random(20 + part), []
    for i in range(50):
        arity, program = random_program(rng, runtime.registry)
        provenance = program_provenance(program, "fuzz", **({"execution_budget": rng.randint(1, 60)} if i % 2 else {}))
        plan = LearningPlan(f"fuzz{i}", "fuzz", arity, OutputWidth.SAME)
        runtime.registry.add(Capability(plan, runtime.registry.build(plan, provenance), provenance))
        for width in (3, 8):
            requests += [{"name": f"fuzz{i}", "operands": [[rng.getrandbits(width) for _ in range(arity)]], "width": width}]
    path = tmp_path / "fuzz.pt"
    runtime.save(path)
    stuck = 0
    replies = serve(path, requests + [{"action": "contracts"}])
    for request, actual in zip(requests, replies):
        expected = reference(runtime, request, None)
        same(expected, actual, request)
        stuck += expected["status"] == "error"
    assert 10 < stuck < len(requests) - 25
    assert replies[-1]["contracts"] == runtime.contracts()


# --- host operations ---------------------------------------------------------------------------

def file_tree(root):
    (root / "d/inner").mkdir(parents=True)
    (root / "empty").mkdir()
    (root / "a").write_bytes(b"alpha")
    (root / "d/한글 이름").write_bytes(bytes(range(256)))
    (root / "d/b.json").write_bytes('{"k":[1,2.50,"값"]}'.encode())
    if os.name == "posix":
        (root / "link").symlink_to("a")
        (root / "dirlink").symlink_to("d")
        (root / "dangling").symlink_to("d/new-target")
        (root / "outside").symlink_to("../..")
        (root / "absolute").symlink_to("/etc")
        (root / "back").symlink_to("d/../a")


PATHS = ["a", "d", "empty", "d/한글 이름", "d/b.json", "d/inner", "new", "d/new", "missing/child", "./a", "d//b.json", "d/./inner/",
         "a/child", "link", "dirlink/b.json", "dirlink/x", "dangling", "outside/secret", "outside", "absolute/passwd", "back",
         "..", "../x", "d/../a", "/etc/passwd", "", ".", "a\0b", "a\\b", "c:x", "x" * 300]
JSONS = ['{"a":1,"b":[true,null,"x"],"é":{"z":1}}', '[1,2,3]', '"text\\n\\u00e9\\ud83d\\ude00"', '"\\ud800"', '{"a":1,"a":2}', "NaN",
         '[1e400]', '{"a":-0,"b":-0.0,"n":123456789012345678901234567890123456789012345678901234567890}', "[1.0,1e16,1e15,0.0001,0.00001,1.5e300,5e-324]",
         " [ 1 ] ", "01", "[1,]", '{"a" : "\\u0001\\u007f\\"\\\\/"}', "", "tru", '"a\tb"', "\ufeff[1]", '{"a":{"b":"c"}}', "-", "1.", "[" * 50 + "]" * 50]
BUFFERS = [b"", b"a", b"x\0y\0", b"\0\0", b"no-nul", b"\xff\xfe", "한글".encode(), b"k", b"a\0", b"0", b"1", b"00", b"9", b"-1", b"b", "é".encode(), b"n",
           b"VPR1" + bytes(16), b"VPR1" + (3).to_bytes(8, "little") + (2**64 - 1).to_bytes(8, "little") + b"abc", b"VPR1" + bytes(17),
           json.dumps({"stdout": "6162", "stderr": "", "code": -9}).encode(), json.dumps({"stdout": "6", "stderr": "", "code": 0}).encode(),
           json.dumps({"stdout": "AB", "stderr": "00", "code": 300, "codes": [1]}).encode(), b'{"stdout":"","stderr":"","code":true}',
           b'{"stdout":"","stderr":"","code":0,"codes":[]}', b'{"stdout":"","stderr":"","code":0,"x":1}',
           b'{"status":200,"body":"6869"}', b'{"status":404,"body":""}', b'{"status":299,"body":"zz"}', b'{"status":99,"body":""}', b'{"status":200}',
           b"platform", b"machine", b"cpu_count", b"cwd", b"unknown", b"cwd\n"] + [j.encode() for j in JSONS]


def argument(rng, kind, op):
    if kind == "value":
        return rng.choice((0, 1, 2, 3, 5, 7, 255, 256, 65535, rng.randrange(40)))
    if kind == "path":
        return {"utf8": rng.choice(PATHS)}
    if op.startswith("json") and rng.random() < .8:
        return {"utf8": rng.choice(JSONS + ["a", "b", "é", "0", "1", "n"])}
    return {"hex": rng.choice(BUFFERS).hex()}


@pytest.mark.parametrize("part", range(4))
def test_host_operations_match_on_valid_and_invalid_inputs(tmp_path, part):
    program, rng = tmp_path / "host.pt", random.Random(100 + part)
    runtime, requests = host_program(program), []
    skipped = ("process.run", "process.pipeline", "network.http")
    for op in HOST_TYPES:
        kinds, out = HOST_TYPES[op]
        if op in skipped:
            continue
        if part == 0 and len(kinds) == 1 and kinds[0] != "value":  # every listed value once
            values = [{"utf8": p} for p in PATHS] if kinds[0] == "path" else [{"hex": b.hex()} for b in BUFFERS]
            rows = [[v] for v in values]
        elif part == 1 and op in ("json.get", "file.move"):
            right = ["a", "b", "é", "n", "0", "2", "9", "-1", "", "٣"] if op == "json.get" else ["new", "a", "d", "d/new", "link", "dangling", "missing/x"]
            rows = [[{"utf8": a}, {"utf8": b}] for a in (JSONS if op == "json.get" else PATHS) for b in right]
        else:
            rows = [[argument(rng, k, op) for k in kinds] for _ in range(25)]
        for row in rows:
            requests.append({"name": op, "operands": [row], "width": rng.choice((1, 2, 4, 8, 16, 16, 16, 32, 64)),
                             **({"output_format": "hex"} if out != "value" else {})})
    failures = compare_each(tmp_path, runtime, program, requests, file_tree)
    assert 100 < failures < len(requests) - 100


def chain(rng, registry):
    """Random typed host-call chains with branches; results feed later calls."""
    kinds = [rng.choice(("path", "path", "buffer", "value")) for _ in range(rng.randint(2, 4))]
    types = {f"x{i}": k for i, k in enumerate(kinds)} | {"one": "value", "zero": "value"}
    registers = {k: k if k in ("one", "zero") else "zero" for k in types}
    usable = [op for op in HOST_TYPES if not op.startswith(("process.run", "process.pipe", "network.http", "system"))]
    code, n = [], rng.randint(2, 7)
    for i in range(n):
        choices = [op for op in usable if set(HOST_TYPES[op][0]) <= set(types.values())]
        steady = [op for op in choices if op in ("path.exists", "path.join", "file.write", "file.read", "buffer.new", "buffer.length", "record.pack", "directory.list")]
        op = rng.choice(steady if steady and rng.random() < .85 else choices)
        args = tuple(rng.choice([r for r, t in types.items() if t == k]) for k in HOST_TYPES[op][0])
        test = rng.choice([r for r, t in types.items() if t == "value"]) if rng.random() < .3 else None
        jump = f"s{rng.randint(i + 1, n - 1)}" if i + 1 < n and rng.random() < .6 else HALT if i + 1 == n else NEXT
        code.append(Instr(op, args, f"t{i}", test, NEXT if i + 1 < n else HALT, jump, f"s{i}"))
        types[f"t{i}"], registers[f"t{i}"] = HOST_TYPES[op][1], "zero"
    inputs = [f"x{i}" for i in range(len(kinds))]
    return kinds, types[f"t{n - 1}"], assemble(code, inputs, registers, f"t{n - 1}", registry.key_of)


def test_random_host_programs_match_through_contract_calls(tmp_path):
    rng, runtime, requests = random.Random(7), VectorRuntime(), []
    runtime.provide_host_operations(ARITIES)
    for i in range(250):
        kinds, out, program = chain(rng, runtime.registry)
        provenance = program_provenance(program, "fuzz", input_types=kinds, output_type=out)
        plan = LearningPlan(f"chain{i}", "chain", len(kinds), OutputWidth.SAME)
        runtime.registry.add(Capability(plan, runtime.registry.build(plan, provenance), provenance))
        identity = runtime.contract(f"chain{i}")["id"]
        value = lambda k: (rng.choice(PATHS[:16]) if k == "path" else rng.choice(BUFFERS[:20]).hex() if k == "buffer" else rng.randrange(4))
        requests += [{"action": "call_contract", "contract_id": identity, "arguments": {f"x{j}": value(k) for j, k in enumerate(kinds)},
                      "width": rng.choice((3, 16, 16, 32))} for _ in range(2)]
    path = tmp_path / "chains.pt"
    runtime.save(path)
    contracts = runtime.contracts()
    runtime.contracts = lambda: contracts  # avoid rebuilding 284 contracts for every reference call
    failures = compare_each(tmp_path, runtime, path, requests, file_tree)
    assert 50 < failures < len(requests) - 50


def test_learned_procedures_from_saved_files_match_on_new_inputs(tmp_path):
    """Every distinct learned stateful function in the repository, on unseen names and contents."""
    rng, seen, total, succeeded = random.Random(9), set(), 0, 0
    for n, path in enumerate(sorted(ROOT.glob("results/**/program.pt"))):
        runtime = VectorRuntime.load(path)
        requests = []
        for c in runtime.contracts():
            if c["execution"]["digest"] in seen or runtime.registry.get(c["name"]).provenance["kind"] == "host":
                continue
            seen.add(c["execution"]["digest"])
            if {"process.run", "process.pipeline", "network.http"} & set(c["execution"]["operations"]) or c["output"]["type"] == "unknown":
                continue
            value = lambda k: (rng.choice(["a", "new", "d/b.json", "d/out", "empty", "d", "other"]) if k == "path" else
                               rng.choice([b"a\0d/b.json\0", b"k", b"", b"platform", b"xyz", b"new\0"]).hex() if k == "buffer" else rng.choice((0, 1, 2, 5, 200)))
            requests += [{"action": "call_contract", "contract_id": c["id"], "width": rng.choice((16, 24, 32)),
                          "arguments": {p["name"]: value(p["type"]) for p in c["parameters"]}} for _ in range(12)]
        if requests:
            (tmp_path / str(n)).mkdir()
            failed = compare_each(tmp_path / str(n), runtime, path, requests, file_tree)
            total, succeeded = total + len(requests), succeeded + len(requests) - failed
    assert total >= 200 and succeeded >= 60, (total, succeeded)


def test_contract_call_validation_matches(tmp_path):
    program = ROOT / "results/agent_cost_final/program.pt"
    runtime = VectorRuntime.load(program)
    identity = runtime.contract("make_copy")["id"]
    names = [p["name"] for p in runtime.contract("make_copy")["parameters"]]
    good = dict(zip(names, ["folder", "a", "folder/copy"]))
    base = {"action": "call_contract", "contract_id": identity, "arguments": good, "width": 16}
    changes = [{}, {"width": 0}, {"width": 65}, {"width": True}, {"width": 16.0}, {"width": 1}, {"contract_id": "vp1:0"},
               {"arguments": {}}, {"arguments": []}, {"arguments": {**good, "extra": 1}}, {"arguments": {**good, names[0]: 3}},
               {"arguments": {**good, names[0]: "../up"}}, {"arguments": {**good, names[1]: "outside/x"}}, {"width": 2}, {"width": 3}]
    assert compare_each(tmp_path, runtime, program, [{**base, **c} for c in changes], file_tree) == len(changes) - 2


# --- processes ---------------------------------------------------------------------------------

def call(op, *buffers, width=32):
    return {"name": op, "operands": [[{"hex": (b if isinstance(b, bytes) else json.dumps(b).encode()).hex()} for b in buffers]],
            "width": width, "output_format": "hex"}


def output(reply):
    return json.loads(bytes.fromhex(reply["output_buffers_hex"][0]))


@POSIX
def test_processes_and_pipelines_match(tmp_path):
    sh = lambda script, **k: {"argv": ["/bin/sh", "-c", script], **k}
    runs = [({"argv": ["cat"]}, b"\0\xffdata"), ({"argv": ["cat"]}, bytes(300000)), (sh("echo out; echo err >&2; exit 7"), b""),
            (sh("kill -9 $$"), b""), (sh("pwd; ls"), b""), (sh("pwd", cwd="d"), b""), (sh("echo $V-$HOME", env={"V": "값"}), b""),
            ({"argv": ["true"]}, bytes(500000)), ({"argv": ["no-such-program"]}, b""), (sh("pwd", cwd="../.."), b""), (sh("pwd", cwd="outside"), b""),
            (sh("pwd", cwd="missing"), b""), (sh("sleep 5", timeout=0.2), b""), ({"argv": []}, b""), ({"argv": [""]}, b""), ({"argv": "ls"}, b""),
            ({"argv": ["ls"], "shell": True}, b""), (sh("true", timeout=0), b""), (sh("true", timeout=31), b""), (sh("true", timeout=True), b""),
            (sh("true", env={"A=B": "x"}), b""), (sh("true", env={"A": 1}), b""), ([], b""), (b"not json", b""), (sh("touch made; rm a"), b""),
            (sh("echo a$0b", cwd=None), b""), ({"argv": ["./tool"]}, b""), ({"argv": ["printf", "%s|", "a b", "", "*", "$HOME"]}, b""),
            (sh("yes | head -c 9000000"), b""), (sh("yes | head -c 8388608"), b""), (sh("ps -o sid= -p $$ | tr -d ' ' | grep -qx $$ && echo leader"), b""),
            (sh("trap '' PIPE; yes | head -1"), b""), (sh("read x; echo got $x"), b"line\nrest")]
    requests = [call("process.run", *r) for r in runs]
    stage = lambda *argv, **k: {"argv": list(argv), **k}
    pipes = [({"stages": [stage("cat"), stage("tr", "a-z", "A-Z"), stage("wc", "-c")]}, b"hello"), ({"stages": [stage("yes"), stage("head", "-n", "3")]}, b""),
             ({"stages": [stage("yes"), stage("head", "-n", "3")], "pipefail": False}, b""), ({"stages": [stage("false"), stage("true")]}, b""),
             ({"stages": [sh("echo e1 >&2; cat"), sh("echo e2 >&2; cat; exit 3")]}, b"x"), ({"stages": []}, b""), ({"stages": [stage("cat")] * 9}, b""),
             ({"stages": [stage("cat"), stage("no-such-program")]}, b"x"), ({"stages": [stage("sleep", "5"), stage("cat")], "timeout": .2}, b""),
             ({"stages": [stage("sleep", "5", timeout=.2), stage("cat")]}, b""), ({"stages": [stage("cat")], "pipefail": 1}, b""),
             ({"stages": ["cat"]}, b""), ({"stages": [stage("cat")] * 8}, bytes(200000)), ({"stages": [stage("yes"), stage("head", "-c", "9000000")]}, b"")]
    requests += [call("process.pipeline", *p) for p in pipes]

    def tree(root):
        file_tree(root)
        (root / "tool").write_text("#!/bin/sh\necho tool ran\n")
        (root / "tool").chmod(0o755)

    program = tmp_path / "host.pt"
    failures = compare_each(tmp_path, host_program(program), program, requests, tree)
    assert 20 <= failures <= 32


@POSIX
def test_background_children_are_killed_and_nothing_waits_for_them(tmp_path):
    program = tmp_path / "host.pt"
    host_program(program)
    root = tmp_path / "root"
    root.mkdir()
    for op, spec in (("process.run", {"argv": ["/bin/sh", "-c", "(sleep 1; touch late) & echo done"]}),
                     ("process.run", {"argv": ["/bin/sh", "-c", "(sleep 1; touch late) & sleep 9"], "timeout": .2}),
                     ("process.pipeline", {"stages": [{"argv": ["/bin/sh", "-c", "(sleep 1; touch late) & echo x"]}, {"argv": ["head", "-c", "1"]}]})):
        started = time.monotonic()
        serve(program, [call(op, spec, bytes(200000))], root)
        assert time.monotonic() - started < .9, spec
    time.sleep(1.2)
    assert not (root / "late").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows job objects")
def test_windows_descendants_end_with_the_timeout(tmp_path):
    program = tmp_path / "host.pt"
    host_program(program)
    started = time.monotonic()
    reply = serve(program, [call("process.run", {"argv": ["cmd", "/c", "ping -n 9 127.0.0.1"], "timeout": .5}, b"")], tmp_path)[0]
    assert "timeout" in reply["message"] and time.monotonic() - started < 4


# --- network -----------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        path, sent = self.path, b""
        status, extra = 200, {}
        if path.startswith("/status/"):
            status, sent = int(path[8:]), b"" if path[8:] in ("204", "304") else b"body of " + path[8:].encode()
        elif path.startswith("/redirect/"):
            status, target = int(path.split("/")[2]), "/" + "/".join(path.split("/")[3:])
            extra["Location"] = target if target != "/relative" else "../echo?x=1"
        elif path == "/loop":
            status, extra["Location"] = 302, "/loop"
        elif path == "/noloc":
            status, sent = 302, b"nowhere"
        elif path == "/ftp":
            status, extra["Location"], sent = 302, "file:///etc/passwd", b"refused"
        elif path == "/cross":
            status, extra["Location"] = 302, f"http://localhost:{self.server.server_port}/echo"
        elif path == "/slow":
            time.sleep(1.5)
        elif path == "/big":
            sent = bytes(8 * 1024 * 1024 + 1)
        elif path == "/limit":
            sent = bytes(8 * 1024 * 1024)
        elif path == "/gzip":
            sent, extra["Content-Encoding"] = b"\x1f\x8bnot really", "gzip"
        elif path == "/short":
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b"partial")
            self.close_connection = True
            return
        elif path == "/chunked":
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n")
            return
        else:
            keep = {k.lower(): v for k, v in self.headers.items() if k.lower() in ("x-test", "content-type", "authorization", "content-length")}
            sent = json.dumps([self.command, path, body.hex(), dict(sorted(keep.items()))]).encode()
        self.send_response(status)
        for k, v in extra.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(sent)))
        self.end_headers()
        if self.command != "HEAD" and status not in (204, 304):
            try:
                self.wfile.write(sent)
            except OSError:
                pass

    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_PATCH = reply

    def log_message(self, *args):
        pass


@pytest.fixture
def web():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_http_matches_urllib_semantics(tmp_path, web, monkeypatch):
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    base = f"http://127.0.0.1:{web.server_port}"
    specs = [{"url": base + "/echo?a=b%20c"}, {"url": base}, {"url": base + "/echo", "headers": {"X-Test": "v"}}]
    for method in ("GET", "POST", "PUT", "DELETE", "HEAD", "PATCH"):
        specs += [{"url": base + "/echo", "method": method, "body": "00ff41"}, {"url": base + "/echo", "method": method, "body": ""}]
        specs += [{"url": f"{base}/redirect/{s}/echo", "method": method, **({"body": "aa"} if method in ("POST", "PUT") else {})} for s in (301, 302, 303, 307, 308)]
    specs += [{"url": f"{base}/status/{s}"} for s in (201, 204, 304, 400, 404, 500, 503)]
    specs += [{"url": base + p} for p in ("/loop", "/noloc", "/ftp", "/big", "/limit", "/gzip", "/chunked", "/redirect/302/relative", "/redirect/302/status/404")]
    specs += [{"url": base + "/slow", "timeout": .3}, {"url": "http://127.0.0.1:1/"}, {"url": "ftp://x/"}, {"url": "http://"}, {"url": 3}, {}, [],
              {"url": base, "method": "TRACE"}, {"url": base, "headers": {"A\n": "b"}}, {"url": base, "headers": {"A": 1}}, {"url": base, "body": "0"},
              {"url": base, "timeout": 0}, {"url": base, "extra": 1}, {"url": base + "/a b"}, {"url": "file:///etc/passwd"},
              {"url": base + "/echo", "body": "61", "headers": {"content-type": "text/plain"}}]
    program = tmp_path / "host.pt"
    failures = compare_each(tmp_path, host_program(program), program, [call("network.http", s) for s in specs], lambda root: None)
    assert 15 <= failures <= 20
    # urllib returns a truncated body as if complete; this executor reports it.
    short = serve(program, [call("network.http", {"url": base + "/short"})], tmp_path)[0]
    assert short["status"] == "error" and short["effects"] == []


def test_credentials_are_not_forwarded_to_another_origin(tmp_path, web, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    program = tmp_path / "host.pt"
    host_program(program)
    base = f"http://127.0.0.1:{web.server_port}"
    headers = {"Authorization": "secret", "X-Test": "kept"}
    replies = serve(program, [call("network.http", {"url": base + p, "headers": headers}) for p in ("/redirect/302/echo", "/cross")], tmp_path)
    seen = [json.loads(bytes.fromhex(output(r)["body"]))[3] for r in replies]
    assert seen[0] == {"authorization": "secret", "x-test": "kept"}  # same origin
    assert seen[1] == {"x-test": "kept"}


@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl creates the test certificate")
def test_https_verifies_certificates(tmp_path, web):
    cert, key, ca = tmp_path / "cert.pem", tmp_path / "key.pem", tmp_path / "ca.pem"
    openssl = lambda *args: subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", *args], check=True, capture_output=True)
    openssl("-keyout", tmp_path / "ca.key", "-out", ca, "-subj", "/CN=test authority")
    openssl("-keyout", key, "-out", cert, "-subj", "/CN=localhost", "-CA", ca, "-CAkey", tmp_path / "ca.key",
            "-addext", "subjectAltName=DNS:localhost", "-addext", "basicConstraints=critical,CA:FALSE")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    web.socket = context.wrap_socket(web.socket, server_side=True)
    program = tmp_path / "host.pt"
    host_program(program)
    request = call("network.http", {"url": f"https://localhost:{web.server_port}/echo"})
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower() and k not in ("SSL_CERT_FILE", "SSL_CERT_DIR")}
    untrusted = serve(program, [request], tmp_path, env)[0]
    assert untrusted["status"] == "error"
    if sys.platform == "linux":  # other systems verify against their own certificate store
        assert output(serve(program, [request], tmp_path, {**env, "SSL_CERT_FILE": str(ca)})[0])["status"] == 200


# --- command line ------------------------------------------------------------------------------

def test_command_line_matches_python_and_never_changes_the_program(tmp_path):
    source = ROOT / "results/agent_cost_final/program.pt"
    identity = VectorRuntime.load(source).contract("make_copy")["id"]
    names = [p["name"] for p in VectorRuntime.load(source).contract("make_copy")["parameters"]]
    requests = [{"action": "call_contract", "contract_id": identity, "arguments": dict(zip(names, ["out", "a", "out/b"])), "width": 16},
                {"name": "make_copy", "operands": [[{"utf8": "a"}, {"utf8": "a"}, {"utf8": "b"}]], "width": 16}, {"action": "contracts"},
                {"name": "unknown", "operands": [[1]], "width": 8}]
    for i, request in enumerate(requests):
        results = []
        for side in ("python", "rust"):
            root, program = tmp_path / f"{side}{i}", tmp_path / f"{side}{i}.pt"
            root.mkdir()
            (root / "a").write_bytes(b"x")
            shutil.copy(source, program)
            (tmp_path / "request.json").write_text(json.dumps(request))
            command = [sys.executable, "-m", "vectorpro"] if side == "python" else [BINARY]
            r = subprocess.run([*command, "--program", program, "--host-root", root, "--request", tmp_path / "request.json"],
                               capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
            reply = json.loads(r.stdout or r.stderr)
            if reply["status"] == "error":
                reply = {"status": "error"}
            results.append((r.returncode, reply, snapshot(root)))
            if side == "rust":
                assert program.read_bytes() == source.read_bytes()
        assert results[0] == results[1], request


def test_command_line_errors_and_input_forms(tmp_path):
    program = ROOT / "results/agent_cost_final/program.pt"
    run = lambda *args, **k: subprocess.run([BINARY, *args], capture_output=True, text=True, **k)
    assert run().returncode == 2 and run("--program", program).returncode == 2 and run("--bogus").returncode == 2
    assert run("--help").returncode == 0 and "vectorpro-run" in run("--version").stdout
    for args in (("--program", tmp_path / "none.pt", "--list"), ("--program", program, "--host-root", tmp_path / "none", "--list"),
                 ("--program", program, "--request", tmp_path / "none")):
        r = run(*args)
        assert r.returncode == 1 and json.loads(r.stdout)["status"] == "error"
    assert json.loads(run("--program", program, "--request", "-", input='{"action":"list"}').stdout)["status"] == "list"
    # One bad line must not stop the service, and teaching is refused rather than ignored.
    r = subprocess.run([BINARY, "--program", program, "--serve"], capture_output=True,
                       input=b'not json\n\n[]\n\xff\n{"action":"teach_contract"}\n{"name":"x","operands":[[1]],"width":8,"plan":{}}\n'
                             b'{"name":"file.read","operands":[[1]],"width":8}\n{"action":"list"}\n' + b"[" * 100000 + b"\n")
    assert [json.loads(x)["status"] for x in r.stdout.splitlines()] == ["error"] * 6 + ["list", "error"] and not r.stderr


def test_each_request_has_fresh_handles(tmp_path):
    program = tmp_path / "host.pt"
    host_program(program)
    replies = serve(program, [{"name": "buffer.new", "operands": [[4]], "width": 8}] * 3 +
                    [{"name": "buffer.length", "operands": [[1]], "width": 8}], tmp_path)
    assert [r.get("outputs") for r in replies] == [[1], [1], [1], None]
