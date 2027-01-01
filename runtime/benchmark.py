"""Python executor versus vectorpro-run on the same saved program and requests (about 30 s)."""
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import torch

from vectorpro.host import HostContext
from vectorpro.learning import Registry
from vectorpro.runtime import VectorRuntime

ROOT = Path(__file__).parents[1]
BINARY = ROOT / "runtime/target/release/vectorpro-run"


def median(run, seconds=2.0, minimum=5):
    run()
    times, end = [], time.perf_counter() + seconds
    while len(times) < minimum or time.perf_counter() < end:
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def main():
    torch.set_num_threads(1)
    work = Path(tempfile.mkdtemp())
    (work / "root").mkdir()
    (work / "root/a").write_bytes(b"x" * 1000)
    copy = ROOT / "results/agent_cost_final/program.pt"
    runtime = VectorRuntime.load(copy)
    runtime.host = HostContext(work / "root")
    contract = runtime.contract("make_copy")
    counter = iter(range(10**9))

    def request():
        d = f"d{next(counter)}"
        return {"action": "call_contract", "contract_id": contract["id"], "width": 16,
                "arguments": dict(zip([p["name"] for p in contract["parameters"]], [d, "a", d + "/copy"]))}

    four = VectorRuntime(Registry.load(ROOT / "results/four_ops_registry_20261004.json"))
    four.save(work / "four.pt")
    rows = [[(i * 7919) & 0xFFFFFFFF, (i * 31 + 7) & 0xFFFF] for i in range(1000)]
    servers = {p: subprocess.Popen([BINARY, "--program", p, "--host-root", work / "root", "--serve"], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, text=True) for p in (copy, work / "four.pt")}

    def ask(path, body):
        servers[path].stdin.write(json.dumps(body) + "\n")
        servers[path].stdin.flush()
        reply = json.loads(servers[path].stdout.readline())
        assert reply["status"] == "executed", reply
        return reply

    def python_copy():
        r = request()
        assert runtime.call_contract(r["contract_id"], r["arguments"], 16)["status"] == "executed"

    def whole(command):
        (work / "request.json").write_text(json.dumps(request()))
        subprocess.run([*command, "--program", copy, "--host-root", work / "root", "--request", work / "request.json"],
                       check=True, capture_output=True)

    result = {"machine": f"{platform.system()} {platform.machine()}", "unit": "seconds, median", "cases": {}}
    for name, py, rs in (
        ("copy_contract_call", python_copy, lambda: ask(copy, request())),
        *((f"{op}_32bit_{n}_rows", lambda op=op, n=n: four.request(op, rows[:n], 32),
           lambda op=op, n=n: ask(work / "four.pt", {"name": op, "operands": rows[:n], "width": 32})) for op in ("add", "mul", "div") for n in (1, 1000)),
        ("whole_process_copy", lambda: whole([sys.executable, "-m", "vectorpro"]), lambda: whole([BINARY])),
    ):
        a, b = median(py), median(rs, 1.0)
        result["cases"][name] = {"python": a, "rust": b, "ratio": a / b}
        print(f"{name:24} python {a * 1e3:10.3f} ms   rust {b * 1e3:8.3f} ms   {a / b:8.0f}x", flush=True)
    for s in servers.values():
        s.stdin.close()
        s.wait()
    (ROOT / "results/rust_runtime/executor.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
